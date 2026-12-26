"""Hidden-state capture and teacher-forced logprob diagnostics for ExLlamaV3 models.

All passes run through the resident loaded model with `attn_mode="flash_attn_nc"` so
no duplicate model weights or additional KV cache allocations are required. When an
attached quantized KV cache is present, `sim_kvq` mirrors its exact K/V quantization.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .cache import CacheLayer_quant
from .control_vector import ControlVector, resolve_two_stage_gate_pos

SUPPORTED_CAPTURE_SITES = (
    "residual_stream_post_layer",
    "attn_out_pre_residual",
    "ffn_out_pre_residual",
    "router_logits",
)


class CaptureContext:
    """Collects per-layer float32 hidden states on CPU during a single forward pass."""

    def __init__(
        self,
        *,
        layers: Sequence[int] | None = None,
        sites: Sequence[str] = SUPPORTED_CAPTURE_SITES,
        position: str | int = "last_prompt_token",
        stream_mode: str = "mean",
    ) -> None:
        self.layers: set[int] | None = set(layers) if layers is not None else None
        self.sites: set[str] = set(sites)
        for s in self.sites:
            if s not in SUPPORTED_CAPTURE_SITES:
                raise ValueError(
                    f"Unsupported capture site {s!r}; supported: {list(SUPPORTED_CAPTURE_SITES)}"
                )
        if stream_mode not in ("mean", "per_stream", "concat", "single"):
            raise ValueError(
                f"Unsupported stream_mode {stream_mode!r}; expected 'mean', 'per_stream', 'concat', or 'single'"
            )
        self.position = position
        self.stream_mode = stream_mode
        self.results: dict[tuple[int, str], np.ndarray] = {}

    def should_capture(self, layer_idx: int | None) -> bool:
        if layer_idx is None or layer_idx < 0:
            return False
        return self.layers is None or layer_idx in self.layers

    def wants_site(self, layer_idx: int | None, site: str) -> bool:
        return site in self.sites and self.should_capture(layer_idx)

    def record(self, layer_idx: int, site: str, x: torch.Tensor) -> None:
        if site not in self.sites:
            return
        seq_len = int(x.shape[1])
        if seq_len <= 0:
            return
        if self.position == "all" or (
            isinstance(self.position, str) and self.position.startswith("sample_")
        ):
            if self.position == "all":
                idx_list = list(range(seq_len))
            else:
                try:
                    max_samples = max(1, int(self.position.split("_", 1)[1]))
                except ValueError as exc:
                    raise ValueError(f"Invalid sample position spec {self.position!r}") from exc
                if seq_len <= max_samples:
                    idx_list = list(range(seq_len))
                else:
                    idx_list = sorted({int(i) for i in np.linspace(0, seq_len - 1, num=max_samples)})
            rows = x[0, idx_list].float()  # (K, hidden) or (K, streams, hidden)
            if rows.ndim == 3:
                if self.stream_mode == "mean":
                    rows = rows.mean(dim=1)
                elif self.stream_mode == "single":
                    rows = rows[:, 0]
                elif self.stream_mode == "concat":
                    rows = rows.reshape(rows.shape[0], -1)
            self.results[(layer_idx, site)] = rows.detach().cpu().contiguous().numpy()
            return

        if self.position in ("last_prompt_token", "last"):
            pos = seq_len - 1
        elif isinstance(self.position, int):
            pos = self.position
            if pos < 0:
                pos = max(0, seq_len + pos)
            else:
                pos = min(seq_len - 1, pos)
        else:
            pos = seq_len - 1

        row = x[0, pos].float()
        if row.ndim == 2:
            if self.stream_mode == "mean":
                row = row.mean(dim=0)
            elif self.stream_mode == "single":
                row = row[0]
            elif self.stream_mode == "concat":
                row = row.reshape(-1)
        self.results[(layer_idx, site)] = row.detach().cpu().contiguous().numpy()


def sim_kvq_from_cache(cache: Any) -> tuple[int, int, float] | None:
    """Extract `(k_bits, v_bits, compand_a)` from an attached quantized Cache, if any."""
    if cache is None:
        return None
    layers = getattr(cache, "layers", None)
    if not layers:
        return None
    for layer in layers.values():
        if isinstance(layer, CacheLayer_quant):
            return (
                int(layer.k_bits),
                int(layer.v_bits),
                float(getattr(layer, "compand_a", 0.0)),
            )
    return None


def _encode_text_ids(
    tokenizer: Any,
    text: str,
    *,
    add_bos: bool,
    encode_special_tokens: bool = True,
) -> torch.Tensor:
    if add_bos:
        bos_str = getattr(tokenizer, "bos_token", None)
        if isinstance(bos_str, str) and bos_str and text.startswith(bos_str):
            add_bos = False
    ids = tokenizer.encode(
        text,
        add_bos=add_bos,
        encode_special_tokens=encode_special_tokens,
        embeddings=[],
    )
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    return ids.to(dtype=torch.long)


@torch.inference_mode()
def capture_hidden_states(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    sites: Sequence[str] = SUPPORTED_CAPTURE_SITES,
    layers: Sequence[int] | None = None,
    position: str | int = "last_prompt_token",
    stream_mode: str = "mean",
    control_vector: ControlVector | None = None,
    sim_kvq: tuple[int, int, float] | None = None,
    add_bos: bool = False,
    max_seq_len: int | None = None,
) -> tuple[dict[str, np.ndarray], list[int], float]:
    """Run prompt-only forward passes and capture per-layer float32 hidden states.

    Returns `(tensors_dict, token_counts, elapsed_ms)` where `tensors_dict` maps
    `p{i}.layer.{L}.{site}` to contiguous `float32` numpy arrays.
    """
    t0 = time.perf_counter()
    tensors: dict[str, np.ndarray] = {}
    token_counts: list[int] = []
    cvecs = [control_vector] if control_vector is not None else None
    n_prev = int(model.caps.get("prev_ids", 0))

    for p_idx, prompt in enumerate(prompts):
        ids = _encode_text_ids(tokenizer, prompt, add_bos=add_bos)
        if ids.shape[1] == 0:
            eos_id = getattr(tokenizer, "eos_token_id", 0) or 0
            ids = torch.tensor([[int(eos_id)]], dtype=torch.long)
        if max_seq_len is not None and ids.shape[1] > max_seq_len:
            ids = ids[:, -max_seq_len:].contiguous()

        token_counts.append(int(ids.shape[1]))
        ctx = CaptureContext(
            layers=layers,
            sites=sites,
            position=position,
            stream_mode=stream_mode,
        )
        params: dict[str, Any] = {
            "attn_mode": "flash_attn_nc",
            "last_tokens_only": 1,
            "capture_ctx": ctx,
        }
        if sim_kvq is not None:
            params["sim_kvq"] = sim_kvq
        if cvecs is not None:
            params["control_vectors"] = cvecs
            if (
                any(getattr(cv, "apply_scope", "all") == "decode_only" for cv in cvecs)
                and ids.shape[1] > 1
            ):
                params["control_vector_from_pos"] = int(ids.shape[1]) - 1
            if any(getattr(cv, "has_gate", False) for cv in cvecs):
                gpos = resolve_two_stage_gate_pos(
                    prompt, tokenizer, int(ids.shape[1]), add_bos=add_bos
                )
                params["control_vector_gate_scales"] = [0.0]
                params["control_vector_gate_positions"] = [gpos]
        if n_prev:
            params["prev_ids"] = torch.full((1, n_prev), -1, dtype=torch.long)

        _ = model.forward(ids, params)
        for (layer_idx, site), arr in ctx.results.items():
            tensors[f"p{p_idx}.layer.{layer_idx}.{site}"] = arr

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return tensors, token_counts, elapsed_ms


@torch.inference_mode()
def teacher_forced_logprobs(
    model: Any,
    tokenizer: Any,
    prompt: str,
    continuation: str | None = None,
    *,
    top_k: int = 64,
    max_positions: int = 50,
    include_prompt_nll: bool = False,
    control_vector: ControlVector | None = None,
    sim_kvq: tuple[int, int, float] | None = None,
    add_bos: bool = False,
    max_seq_len: int | None = None,
    target_token_ids: list[list[int]] | None = None,
) -> dict[str, Any]:
    """Compute exact teacher-forced top-k next-token log-probabilities.

    Only projects the tail positions required for scoring through `lm_head` via
    `params["last_tokens_only"]`, bounding transient logit VRAM on large vocabularies.
    """
    t0 = time.perf_counter()
    max_pos = max(1, int(max_positions))
    k_val = max(1, int(top_k))

    prompt_ids = _encode_text_ids(tokenizer, prompt, add_bos=add_bos)
    if prompt_ids.shape[1] == 0:
        eos_id = getattr(tokenizer, "eos_token_id", 0) or 0
        prompt_ids = torch.tensor([[int(eos_id)]], dtype=torch.long)

    cont_ids: torch.Tensor | None = None
    if continuation:
        c = _encode_text_ids(tokenizer, continuation, add_bos=False)
        if c.shape[1] > 0:
            cont_ids = c[:, :max_pos].contiguous()

    if cont_ids is not None:
        if max_seq_len is not None and prompt_ids.shape[1] + cont_ids.shape[1] > max_seq_len:
            keep_prompt = max(1, max_seq_len - cont_ids.shape[1])
            prompt_ids = prompt_ids[:, -keep_prompt:].contiguous()
        full_ids = torch.cat([prompt_ids, cont_ids], dim=1)
        num_scored = int(cont_ids.shape[1])
        # Predict cont_ids[0..num_scored-1] from logits at [P-1 .. P+num_scored-2]
        last_tokens_only = num_scored + 1
        target_ids = cont_ids[0].tolist()
        logit_offset = 0
    else:
        if max_seq_len is not None and prompt_ids.shape[1] > max_seq_len:
            prompt_ids = prompt_ids[:, -max_seq_len:].contiguous()
        full_ids = prompt_ids
        seq_len = int(full_ids.shape[1])
        if include_prompt_nll and seq_len >= 2:
            num_scored = min(seq_len - 1, max_pos)
            last_tokens_only = num_scored + 1
            target_ids = full_ids[0, seq_len - num_scored :].tolist()
            logit_offset = 0
        else:
            num_scored = 1
            last_tokens_only = 1
            target_ids = None
            logit_offset = 0

    params: dict[str, Any] = {
        "attn_mode": "flash_attn_nc",
        "last_tokens_only": last_tokens_only,
    }
    if sim_kvq is not None:
        params["sim_kvq"] = sim_kvq
    if control_vector is not None:
        params["control_vectors"] = [control_vector]
        if (
            getattr(control_vector, "apply_scope", "all") == "decode_only"
            and (cont_ids is not None or not include_prompt_nll)
            and prompt_ids.shape[1] > 1
        ):
            params["control_vector_from_pos"] = int(prompt_ids.shape[1]) - 1
        if getattr(control_vector, "has_gate", False):
            gpos = resolve_two_stage_gate_pos(
                prompt, tokenizer, int(prompt_ids.shape[1]), add_bos=add_bos
            )
            params["control_vector_gate_scales"] = [0.0]
            params["control_vector_gate_positions"] = [gpos]
    n_prev = int(model.caps.get("prev_ids", 0))
    if n_prev:
        params["prev_ids"] = torch.full((1, n_prev), -1, dtype=torch.long)

    logits = model.forward(full_ids, params)
    unpadded_vocab = int(getattr(model.config, "unpadded_vocab_size", model.config.vocab_size))
    logits = logits[0, logit_offset : logit_offset + num_scored, :unpadded_vocab].double()
    log_probs = F.log_softmax(logits, dim=-1)

    vocab_size = int(log_probs.shape[-1])
    k_eff = min(k_val, vocab_size)
    if target_token_ids:
        top_idxs_cpu = []
        top_vals_cpu = []
        for i in range(num_scored):
            req = target_token_ids[i] if i < len(target_token_ids) else target_token_ids[-1]
            valid_ids = [int(t) for t in dict.fromkeys(req) if 0 <= int(t) < vocab_size]
            if valid_ids:
                idx_t = torch.tensor(valid_ids, dtype=torch.long, device=log_probs.device)
                vals_t = log_probs[i, idx_t].detach().cpu().tolist()
                top_idxs_cpu.append(valid_ids)
                top_vals_cpu.append([float(v) for v in vals_t])
            else:
                tv, ti = torch.topk(log_probs[i], k=k_eff, dim=-1)
                top_idxs_cpu.append([int(x) for x in ti.detach().cpu().tolist()])
                top_vals_cpu.append([float(x) for x in tv.detach().cpu().tolist()])
    else:
        top_vals, top_idxs = torch.topk(log_probs, k=k_eff, dim=-1)
        top_vals_cpu = top_vals.detach().cpu().tolist()
        top_idxs_cpu = top_idxs.detach().cpu().tolist()

    positions: list[dict[str, Any]] = []
    nll_sum = 0.0
    if target_ids is not None:
        t_tensor = torch.tensor(target_ids, dtype=torch.long, device=log_probs.device)
        tok_lps = log_probs[torch.arange(num_scored, device=log_probs.device), t_tensor].detach().cpu().tolist()
        for i, tid in enumerate(target_ids):
            lp = float(tok_lps[i])
            nll_sum += -lp
            positions.append(
                {
                    "token_id": int(tid),
                    "token_logprob": lp,
                    "top_k_ids": [int(x) for x in top_idxs_cpu[i]],
                    "top_k_logprobs": [float(x) for x in top_vals_cpu[i]],
                }
            )
    else:
        best_idx = int(np.argmax(top_vals_cpu[0])) if top_vals_cpu[0] else 0
        tid = int(top_idxs_cpu[0][best_idx])
        lp = float(top_vals_cpu[0][best_idx])
        nll_sum = -lp
        positions.append(
            {
                "token_id": tid,
                "token_logprob": lp,
                "top_k_ids": [int(x) for x in top_idxs_cpu[0]],
                "top_k_logprobs": [float(x) for x in top_vals_cpu[0]],
            }
        )

    mean_nll = nll_sum / max(1, len(positions))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "num_tokens": len(positions),
        "mean_nll": float(mean_nll),
        "positions": positions,
        "elapsed_ms": float(elapsed_ms),
    }
