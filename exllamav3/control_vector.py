"""Runtime control vectors (GLP v1–v6 projective and llama.cpp additive GGUF v3).

Supports fail-closed loading of GGUF v3 control-vector containers (`.glp`, `.gglp`, `.gguf`)
using only the Python standard library, NumPy, and PyTorch. Applies per-layer residual-stream
projections (`h <- h - g * sum_j alpha_{L,j} * phi(w_{L,j} . h - b_{L,j}) * v_{L,j}`) or
additive offsets (`h <- h + g * sum_j alpha_{L,j} v_{L,j}`) strictly in float32, including
multi-stream hyper-connection architectures, GLP v5 `decode_only` / `preserve_norm`, and
GLP v6 smooth rational knees (`response_knee`), prompt-latched early gates (`gate.<L>`),
and per-token multiplicative modulators (`mod.<L>`).
"""

from __future__ import annotations

import hashlib
import itertools
import re
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

_GGUF_SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_SCALAR_FMT = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<B",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_DIRECTION_RE = re.compile(r"direction\.(\d+)(?:\.(\d+))?")
_PROBE_RE = re.compile(r"probe\.(\d+)(?:\.(\d+))?")
_GATE_RE = re.compile(r"gate\.(\d+)")
_MOD_RE = re.compile(r"mod\.(\d+)")
_VALID_HOOK_POINTS = frozenset(
    {
        "residual_stream_post_layer",
        "ffn_out_pre_residual",
        "attn_out_pre_residual",
        "hc_fold_pre_engram",
    }
)
_SUPPORTED_APPLY_HOOKS = frozenset(
    {
        "residual_stream_post_layer",
        "attn_out_pre_residual",
        "ffn_out_pre_residual",
    }
)


class ControlVectorError(ValueError):
    """Raised when a control-vector file fails fail-closed specification validation."""


def _read_gguf_v3_bytes(data: bytes, source_label: str) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Minimal dependency-free GGUF v3 reader for float32 1-D control-vector tensors."""
    if len(data) < 24 or data[:4] != b"GGUF":
        raise ControlVectorError(f"{source_label}: invalid magic header (expected GGUF)")
    try:
        ver, n_tensors, n_kv = struct.unpack_from("<IQQ", data, 4)
        if ver != 3:
            raise ControlVectorError(f"{source_label}: GGUF version {ver}, expected 3")
        off = 24

        def rd_string(pos: int) -> tuple[str, int]:
            (n,) = struct.unpack_from("<Q", data, pos)
            pos += 8
            if pos + n > len(data):
                raise ControlVectorError(f"{source_label}: truncated GGUF string")
            return data[pos : pos + n].decode("utf-8"), pos + n

        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key, off = rd_string(off)
            (vtype,) = struct.unpack_from("<I", data, off)
            off += 4
            if vtype == 8:
                val, off = rd_string(off)
            elif vtype == 9:
                etype, cnt = struct.unpack_from("<IQ", data, off)
                off += 12
                if etype == 8:
                    arr_s: list[str] = []
                    for _ in range(cnt):
                        s, off = rd_string(off)
                        arr_s.append(s)
                    val = arr_s
                else:
                    if etype not in _GGUF_SCALAR_FMT:
                        raise ControlVectorError(
                            f"{source_label}: unsupported GGUF array element type={etype}"
                        )
                    val = struct.unpack_from(f"<{cnt}{_GGUF_SCALAR_FMT[etype][1]}", data, off)
                    off += _GGUF_SCALAR_SIZE[etype] * cnt
            elif vtype == 7:
                (bval,) = struct.unpack_from("<B", data, off)
                off += 1
                val = bool(bval)
            else:
                if vtype not in _GGUF_SCALAR_FMT:
                    raise ControlVectorError(
                        f"{source_label}: unsupported GGUF scalar type={vtype}"
                    )
                (val,) = struct.unpack_from(_GGUF_SCALAR_FMT[vtype], data, off)
                off += _GGUF_SCALAR_SIZE[vtype]
            meta[key] = val

        infos: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name, off = rd_string(off)
            (nd,) = struct.unpack_from("<I", data, off)
            off += 4
            dims = struct.unpack_from(f"<{nd}Q", data, off)
            off += 8 * nd
            (ttype,) = struct.unpack_from("<I", data, off)
            off += 4
            (toff,) = struct.unpack_from("<Q", data, off)
            off += 8
            infos.append((name, dims, ttype, toff))

        align = max(1, int(meta.get("general.alignment", 32)))
        base = (off + align - 1) // align * align
        tensors: dict[str, np.ndarray] = {}
        for name, dims, ttype, toff in infos:
            if ttype != 0:
                raise ControlVectorError(f"{source_label}: tensor {name!r} is not F32 (type={ttype})")
            numel = 1
            for d in dims:
                numel *= d
            byte_start = base + toff
            byte_end = byte_start + numel * 4
            if byte_start < 0 or byte_end > len(data):
                raise ControlVectorError(f"{source_label}: tensor {name!r} out of bounds")
            tensors[name] = np.frombuffer(
                data, dtype="<f4", count=numel, offset=byte_start
            ).copy()
        return meta, tensors
    except ControlVectorError:
        raise
    except (struct.error, UnicodeDecodeError, KeyError, IndexError, ValueError) as exc:
        raise ControlVectorError(f"{source_label}: malformed GGUF v3 payload ({exc})") from exc


def _as_int(val: Any, default: int) -> int:
    if val is None or val == "":
        return default
    return int(float(str(val)))


def _parse_dir_scales(raw: Any, rank: int) -> list[float]:
    if raw is None or raw == "":
        return [1.0] * rank
    parts = [float(x.strip()) for x in str(raw).split(",") if x.strip()]
    if len(parts) != rank or not all(np.isfinite(p) for p in parts):
        raise ControlVectorError(f"Invalid glp.dir_scales={raw!r} for rank={rank}")
    return parts


def _parse_layer_scales(raw: Any) -> dict[int, float]:
    if raw is None or raw == "":
        return {}
    out: dict[int, float] = {}
    for tok in str(raw).split(","):
        s = tok.strip()
        if not s:
            continue
        if ":" not in s:
            raise ControlVectorError(f"Malformed glp.layer_scales entry {s!r}")
        k_s, v_s = s.split(":", 1)
        val = float(v_s.strip())
        if not np.isfinite(val):
            raise ControlVectorError(f"Non-finite glp.layer_scales value {s!r}")
        out[int(k_s.strip())] = val
    return out


def _parse_layer_biases(raw: Any, rank: int) -> dict[int, np.ndarray]:
    """Parse `glp.layer_biases` (`L:b` for rank 1 or `L.j:b` for rank k)."""
    if raw is None or raw == "":
        return {}
    grouped: dict[int, dict[int, float]] = {}
    for tok in str(raw).split(","):
        s = tok.strip()
        if not s:
            continue
        if ":" not in s:
            raise ControlVectorError(f"Malformed glp.layer_biases entry {s!r}")
        k_s, v_s = s.split(":", 1)
        k_s = k_s.strip()
        if "." in k_s:
            l_part, j_part = k_s.split(".", 1)
            layer_idx, dir_idx = int(l_part.strip()), int(j_part.strip())
        else:
            layer_idx, dir_idx = int(k_s), 0
        if dir_idx < 0 or dir_idx >= rank:
            raise ControlVectorError(
                f"glp.layer_biases index {dir_idx} out of range for rank={rank}"
            )
        val = float(v_s.strip())
        if not np.isfinite(val):
            raise ControlVectorError(f"Non-finite glp.layer_biases value {s!r}")
        grouped.setdefault(layer_idx, {})[dir_idx] = val
    out: dict[int, np.ndarray] = {}
    for layer_idx, dmap in sorted(grouped.items()):
        if sorted(dmap) != list(range(rank)):
            raise ControlVectorError(
                f"glp.layer_biases layer {layer_idx} missing indices (got {sorted(dmap)}, expected 0..{rank - 1})"
            )
        out[layer_idx] = np.asarray([dmap[j] for j in range(rank)], dtype=np.float32)
    return out


class ControlVector:
    """Validated runtime control vector supporting GLP v1–v6 and llama.cpp additive GGUF."""

    def __init__(
        self,
        *,
        name: str,
        layout: str,
        mode: str,
        spec_version: int,
        rank: int,
        hook_point: str,
        alpha_default: float,
        layers: dict[int, np.ndarray],
        layer_alphas: dict[int, np.ndarray],
        hidden_size: int,
        content_sha256: str,
        stream_mode: str = "mean",
        projection_clamp: str = "none",
        projection_tau: float = 0.0,
        layer_taus: dict[int, float] | None = None,
        apply_scope: str = "all",
        preserve_norm: bool = False,
        probes: dict[int, np.ndarray] | None = None,
        layer_biases: dict[int, np.ndarray] | None = None,
        response_knee: float = 0.0,
        layer_knees: dict[int, float] | None = None,
        gate_layer: int | None = None,
        gate_vec: np.ndarray | None = None,
        gate_bias: float = 0.0,
        gate_beta: float = 4.0,
        gate_floor: float = 0.05,
        gate_ceil: float = 0.95,
        mod_vecs: dict[int, np.ndarray] | None = None,
        mod_biases: dict[int, float] | None = None,
        mod_beta: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.name = name
        self.layout = layout
        self.mode = mode
        self.spec_version = spec_version
        self.rank = rank
        self.hook_point = hook_point
        self.alpha_default = alpha_default
        self.layers = layers  # layer_idx -> float32 ndarray shape (rank, hidden_size)
        self.layer_alphas = layer_alphas  # layer_idx -> float32 ndarray shape (rank,)
        self.probes = probes  # optional oblique read vectors: layer_idx -> (rank, hidden_size)
        self.layer_biases = layer_biases or {}  # optional affine biases: layer_idx -> (rank,)
        self.hidden_size = hidden_size
        self.content_sha256 = content_sha256
        self.stream_mode = stream_mode
        self.projection_clamp = projection_clamp
        self.projection_tau = projection_tau
        self.layer_taus = layer_taus or {}
        self.apply_scope = apply_scope
        self.preserve_norm = preserve_norm
        self.response_knee = float(response_knee)
        self.layer_knees = layer_knees or {}
        self.gate_layer = gate_layer
        self.gate_vec = gate_vec  # optional float32 ndarray shape (hidden_size,)
        self.gate_bias = float(gate_bias)
        self.gate_beta = float(gate_beta)
        self.gate_floor = float(gate_floor)
        self.gate_ceil = float(gate_ceil)
        self.mod_vecs = mod_vecs or {}  # optional layer_idx -> float32 ndarray shape (hidden_size,)
        self.mod_biases = mod_biases or {}
        self.mod_beta = float(mod_beta)
        self.metadata = metadata or {}
        self.runtime_digest = self._compute_runtime_digest()
        self._device_cache: dict[
            tuple[int, torch.device],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None],
        ] = {}
        self._gate_device_cache: dict[torch.device, torch.Tensor] = {}

    @property
    def has_gate(self) -> bool:
        return self.gate_layer is not None and self.gate_vec is not None

    def _compute_runtime_digest(self) -> str:
        """Canonical SHA-256 of full runtime operator (tensors + scales + clamp + tau + v5/v6)."""
        h = hashlib.sha256()
        h.update(b"cvec-runtime-v1\0")
        h.update(self.content_sha256.encode("utf-8"))
        h.update(b"\0")
        payload: dict[str, Any] = {
            "layout": self.layout,
            "mode": self.mode,
            "hook_point": self.hook_point,
            "stream_mode": self.stream_mode,
            "rank": self.rank,
            "hidden_size": self.hidden_size,
            "alpha_default": round(float(self.alpha_default), 8),
            "projection_clamp": self.projection_clamp,
            "projection_tau": round(float(self.projection_tau), 8),
            "apply_scope": self.apply_scope,
            "preserve_norm": bool(self.preserve_norm),
            "layers": self.sorted_layers,
            "layer_alphas": {
                str(L): [round(float(a), 8) for a in self.layer_alphas[L].tolist()]
                for L in self.sorted_layers
            },
            "layer_taus": {
                str(L): round(float(t), 8) for L, t in sorted(self.layer_taus.items())
            },
        }
        if self.probes is not None:
            ph = hashlib.sha256()
            for L in self.sorted_layers:
                ph.update(np.ascontiguousarray(self.probes[L], dtype="<f4").tobytes())
            payload["probes_sha256"] = ph.hexdigest()
        if self.layer_biases:
            payload["layer_biases"] = {
                str(L): [round(float(b), 8) for b in self.layer_biases[L].tolist()]
                for L in sorted(self.layer_biases)
            }
        if self.response_knee > 0.0:
            payload["response_knee"] = round(float(np.float32(self.response_knee)), 6)
        if self.layer_knees:
            payload["layer_knees"] = {
                str(L): round(float(np.float32(k)), 6) for L, k in sorted(self.layer_knees.items())
            }
        if self.gate_layer is not None and self.gate_vec is not None:
            gh = hashlib.sha256(
                np.ascontiguousarray(self.gate_vec, dtype="<f4").tobytes()
            ).hexdigest()
            payload["gate"] = {
                "layer": int(self.gate_layer),
                "vec_sha256": gh,
                "bias": round(float(np.float32(self.gate_bias)), 6),
                "beta": round(float(np.float32(self.gate_beta)), 6),
                "floor": round(float(np.float32(self.gate_floor)), 6),
                "ceil": round(float(np.float32(self.gate_ceil)), 6),
            }
        if self.mod_vecs:
            mh = hashlib.sha256()
            for L in sorted(self.mod_vecs):
                mh.update(str(L).encode("utf-8"))
                mh.update(b":")
                mh.update(np.ascontiguousarray(self.mod_vecs[L], dtype="<f4").tobytes())
            payload["mod_vecs_sha256"] = mh.hexdigest()
            payload["mod_beta"] = round(float(np.float32(self.mod_beta)), 6)
        if self.mod_biases:
            payload["mod_biases"] = {
                str(L): round(float(np.float32(b)), 6) for L, b in sorted(self.mod_biases.items())
            }
        import json as _json

        h.update(_json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        return h.hexdigest()

    def __getstate__(self) -> dict[str, Any]:
        """Exclude per-device CUDA tensor cache when pickling across TP workers."""
        state = self.__dict__.copy()
        state["_device_cache"] = {}
        state["_gate_device_cache"] = {}
        return state

    @property
    def sorted_layers(self) -> list[int]:
        return sorted(self.layers)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        name: str | None = None,
        expected_hidden_size: int | None = None,
        expected_num_streams: int = 1,
        num_layers: int | None = None,
    ) -> ControlVector:
        p = Path(path)
        return cls.from_bytes(
            p.read_bytes(),
            name=name or p.stem,
            source_label=str(p),
            expected_hidden_size=expected_hidden_size,
            expected_num_streams=expected_num_streams,
            num_layers=num_layers,
        )

    @classmethod
    def from_bytes(
        cls,
        raw_bytes: bytes,
        *,
        name: str = "control_vector",
        source_label: str = "<bytes>",
        expected_hidden_size: int | None = None,
        expected_num_streams: int = 1,
        num_layers: int | None = None,
    ) -> ControlVector:
        meta, tensors = _read_gguf_v3_bytes(raw_bytes, source_label)
        has_glp = any(k.startswith("glp.") for k in meta)
        layout = "glp" if has_glp else "llama_cpp"

        if has_glp:
            raw_mode = meta.get("glp.mode")
            if raw_mode in ("project", "add"):
                mode = str(raw_mode)
            else:
                raise ControlVectorError(
                    f"{source_label}: missing or unrecognized glp.mode={raw_mode!r}; refusing to load."
                )

            spec_ver = _as_int(meta.get("glp.spec_version"), 1)
            if spec_ver not in (1, 2, 3, 4, 5, 6):
                raise ControlVectorError(
                    f"{source_label}: unsupported glp.spec_version={spec_ver!r}"
                )

            hook_point = str(meta.get("glp.hook_point") or "residual_stream_post_layer")
            if hook_point not in _VALID_HOOK_POINTS:
                raise ControlVectorError(f"{source_label}: unknown glp.hook_point={hook_point!r}")
            if mode == "project" and hook_point not in _SUPPORTED_APPLY_HOOKS:
                raise ControlVectorError(
                    f"{source_label}: glp.hook_point={hook_point!r} is not supported by "
                    "TransformerBlock post-layer apply."
                )

            rank = _as_int(meta.get("glp.rank"), 1)
            if rank < 1:
                raise ControlVectorError(f"{source_label}: invalid glp.rank={rank}")
            if spec_ver == 1 and (
                rank > 1 or "glp.dir_scales" in meta or "glp.layer_scales" in meta
            ):
                raise ControlVectorError(
                    f"{source_label}: rank > 1 / alpha-scaling keys require glp.spec_version >= 2"
                )
            alpha_default = float(meta.get("glp.alpha_default", 1.0))
            dir_scales = _parse_dir_scales(meta.get("glp.dir_scales"), rank)
            layer_scales = _parse_layer_scales(meta.get("glp.layer_scales"))
        else:
            mode = "add"
            spec_ver = 1
            hook_point = "residual_stream_post_layer"
            rank = 1
            alpha_default = 1.0
            dir_scales = [1.0]
            layer_scales = {}

        grouped: dict[int, dict[int, np.ndarray]] = {}
        grouped_probes: dict[int, dict[int, np.ndarray]] = {}
        grouped_gates: dict[int, np.ndarray] = {}
        grouped_mods: dict[int, np.ndarray] = {}
        widths: set[int] = set()
        raw_ordered: list[tuple[tuple[int, int], bytes]] = []

        for tname, arr in tensors.items():
            gm = _GATE_RE.fullmatch(tname)
            if gm is not None:
                if spec_ver < 6:
                    raise ControlVectorError(
                        f"{source_label}: gate tensor {tname!r} requires glp.spec_version >= 6"
                    )
                g_layer = int(gm.group(1))
                if num_layers is not None and g_layer >= num_layers:
                    raise ControlVectorError(
                        f"{source_label}: {tname} exceeds model num_layers={num_layers}"
                    )
                g_vec = np.asarray(arr, dtype=np.float32).reshape(-1)
                if not np.isfinite(g_vec).all() or not np.any(g_vec):
                    raise ControlVectorError(f"{source_label}: {tname} must be finite and non-zero")
                grouped_gates[g_layer] = np.ascontiguousarray(g_vec, dtype="<f4")
                continue
            if tname.startswith("gate."):
                raise ControlVectorError(f"{source_label}: malformed tensor name {tname!r}")

            mm = _MOD_RE.fullmatch(tname)
            if mm is not None:
                if spec_ver < 6:
                    raise ControlVectorError(
                        f"{source_label}: mod tensor {tname!r} requires glp.spec_version >= 6"
                    )
                if mode != "project":
                    raise ControlVectorError(
                        f"{source_label}: mod tensor {tname!r} requires glp.mode='project'"
                    )
                m_layer = int(mm.group(1))
                m_vec = np.asarray(arr, dtype=np.float32).reshape(-1)
                if not np.isfinite(m_vec).all() or not np.any(m_vec):
                    raise ControlVectorError(f"{source_label}: {tname} must be finite and non-zero")
                grouped_mods[m_layer] = np.ascontiguousarray(m_vec, dtype="<f4")
                continue
            if tname.startswith("mod."):
                raise ControlVectorError(f"{source_label}: malformed tensor name {tname!r}")

            pm = _PROBE_RE.fullmatch(tname)
            if pm is not None:
                if spec_ver < 4:
                    raise ControlVectorError(
                        f"{source_label}: oblique tensor {tname!r} requires glp.spec_version >= 4"
                    )
                if mode != "project":
                    raise ControlVectorError(
                        f"{source_label}: oblique tensor {tname!r} requires glp.mode='project'"
                    )
                p_layer = int(pm.group(1))
                p_dir = int(pm.group(2)) if pm.group(2) is not None else 0
                p_vec = np.asarray(arr, dtype=np.float32).reshape(-1)
                if not np.isfinite(p_vec).all() or not np.any(p_vec):
                    raise ControlVectorError(f"{source_label}: {tname} must be finite and non-zero")
                grouped_probes.setdefault(p_layer, {})[p_dir] = p_vec
                continue
            if tname.startswith("probe."):
                raise ControlVectorError(f"{source_label}: malformed tensor name {tname!r}")

            m = _DIRECTION_RE.fullmatch(tname)
            if m is None:
                if tname.startswith("direction."):
                    raise ControlVectorError(f"{source_label}: malformed tensor name {tname!r}")
                continue
            layer_idx = int(m.group(1))
            dir_idx = int(m.group(2)) if m.group(2) is not None else 0
            if layer_idx < 1:
                raise ControlVectorError(
                    f"{source_label}: direction.0 is invalid; layer 0 cannot be steered."
                )
            if num_layers is not None and layer_idx >= num_layers:
                raise ControlVectorError(
                    f"{source_label}: direction.{layer_idx} exceeds model num_layers={num_layers}"
                )
            vec = np.asarray(arr, dtype=np.float32).reshape(-1)
            if not np.isfinite(vec).all() or not np.any(vec):
                raise ControlVectorError(f"{source_label}: {tname} must be finite and non-zero")
            widths.add(int(vec.size))
            grouped.setdefault(layer_idx, {})[dir_idx] = vec
            raw_ordered.append(((layer_idx, dir_idx), np.ascontiguousarray(vec, dtype="<f4").tobytes()))

        if not grouped:
            raise ControlVectorError(f"{source_label}: no direction.<N> tensors found")
        if len(widths) != 1:
            raise ControlVectorError(f"{source_label}: non-uniform tensor widths {sorted(widths)}")
        hidden_size = next(iter(widths))
        if expected_hidden_size is not None:
            valid_widths = {expected_hidden_size}
            if expected_num_streams > 1:
                valid_widths.add(expected_hidden_size * expected_num_streams)
            if hidden_size not in valid_widths:
                raise ControlVectorError(
                    f"{source_label}: hidden_size={hidden_size} not in expected "
                    f"{sorted(valid_widths)} (model hidden={expected_hidden_size}, "
                    f"streams={expected_num_streams})"
                )

        # Verify contiguous 0..k-1 and uniform rank across all layers
        for layer_idx, dmap in sorted(grouped.items()):
            js = sorted(dmap)
            if js != list(range(len(js))):
                raise ControlVectorError(
                    f"{source_label}: layer {layer_idx} indices {js} are not contiguous 0..k-1"
                )
            if len(js) != rank:
                raise ControlVectorError(
                    f"{source_label}: layer {layer_idx} has {len(js)} directions != rank {rank}"
                )

        # Verify glp.layer_ids_zero_based cross-check
        declared_ids = meta.get("glp.layer_ids_zero_based")
        if declared_ids:
            want = [int(x.strip()) for x in str(declared_ids).split(",") if x.strip()]
            if want != sorted(grouped):
                raise ControlVectorError(
                    f"{source_label}: glp.layer_ids_zero_based does not match tensor layer indices"
                )

        # Canonical grouped glp.content_sha256 = sha256(directions || probes || gate || mod)
        h = hashlib.sha256()
        for _, raw in sorted(raw_ordered, key=lambda item: item[0]):
            h.update(raw)
        for p_layer in sorted(grouped_probes):
            pmap = grouped_probes[p_layer]
            for j in sorted(pmap):
                h.update(np.ascontiguousarray(pmap[j], dtype="<f4").tobytes())
        for g_layer in sorted(grouped_gates):
            h.update(np.ascontiguousarray(grouped_gates[g_layer], dtype="<f4").tobytes())
        for m_layer in sorted(grouped_mods):
            h.update(np.ascontiguousarray(grouped_mods[m_layer], dtype="<f4").tobytes())
        computed_sha = h.hexdigest()
        declared_sha = meta.get("glp.content_sha256")
        if declared_sha is not None and str(declared_sha) != computed_sha:
            raise ControlVectorError(
                f"{source_label}: glp.content_sha256 mismatch "
                f"(declared {str(declared_sha)[:16]} != computed {computed_sha[:16]})"
            )

        # Verify rank > 1 orthonormality and normalize unit directions for project mode
        layers_out: dict[int, np.ndarray] = {}
        layer_alphas: dict[int, np.ndarray] = {}
        for layer_idx, dmap in sorted(grouped.items()):
            rows = [dmap[j].astype(np.float64) for j in range(rank)]
            if mode == "project":
                if rank > 1:
                    if meta.get("glp.orthonormal") is not True:
                        raise ControlVectorError(
                            f"{source_label}: glp.rank={rank} requires glp.orthonormal=true"
                        )
                    for a, b in itertools.combinations(range(rank), 2):
                        na = float(np.linalg.norm(rows[a]))
                        nb = float(np.linalg.norm(rows[b]))
                        cos = abs(float(np.dot(rows[a], rows[b])) / max(na * nb, 1e-12))
                        if cos > 1e-3:
                            raise ControlVectorError(
                                f"{source_label}: layer {layer_idx} basis not orthonormal (|cos|={cos:.2e})"
                            )
                unit_rows = [(r / max(float(np.linalg.norm(r)), 1e-12)).astype(np.float32) for r in rows]
                layers_out[layer_idx] = np.ascontiguousarray(np.stack(unit_rows, axis=0), dtype=np.float32)
            else:
                layers_out[layer_idx] = np.ascontiguousarray(
                    np.stack([r.astype(np.float32) for r in rows], axis=0), dtype=np.float32
                )

            l_scale = layer_scales.get(layer_idx, 1.0)
            eff = np.asarray([alpha_default * dir_scales[j] * l_scale for j in range(rank)], dtype=np.float32)
            layer_alphas[layer_idx] = eff

        # Conformance item 12: glp.stream_convention (with legacy fallback)
        valid_streams = ("single", "mean", "per_stream", "concat")
        has_native_stream = "glp.stream_convention" in meta
        if has_native_stream:
            if spec_ver < 4:
                raise ControlVectorError(
                    f"{source_label}: glp.stream_convention requires glp.spec_version >= 4"
                )
            raw_stream = str(meta["glp.stream_convention"]).strip().lower()
            if raw_stream not in valid_streams:
                raise ControlVectorError(
                    f"{source_label}: unsupported glp.stream_convention={meta['glp.stream_convention']!r}"
                )
            stream_mode = raw_stream
        else:
            raw_stream = str(
                meta.get("controlvector.env.stream_convention")
                or meta.get("cvec.env.stream_convention")
                or "mean"
            ).strip().lower()
            if (
                expected_hidden_size is not None
                and expected_num_streams > 1
                and hidden_size == expected_hidden_size * expected_num_streams
            ):
                stream_mode = "concat"
            else:
                stream_mode = raw_stream if raw_stream in valid_streams else "mean"

        if (
            expected_hidden_size is not None
            and expected_num_streams > 1
            and hidden_size == expected_hidden_size * expected_num_streams
            and stream_mode != "concat"
        ):
            raise ControlVectorError(
                f"{source_label}: direction width {hidden_size} equals S*H "
                f"but glp.stream_convention={stream_mode!r} (expected 'concat')"
            )

        # Conformance item 11: glp.clamp (with legacy controlvector.projection_clamp fallback)
        has_native_clamp = "glp.clamp" in meta
        if has_native_clamp and spec_ver < 4:
            raise ControlVectorError(
                f"{source_label}: glp.clamp requires glp.spec_version >= 4"
            )
        raw_clamp_val = (
            meta.get("glp.clamp")
            if has_native_clamp
            else meta.get("controlvector.projection_clamp")
        )
        raw_clamp = "none" if raw_clamp_val is None else str(raw_clamp_val).strip().lower()
        if raw_clamp not in ("none", "relu"):
            raise ControlVectorError(
                f"{source_label}: unsupported glp.clamp={raw_clamp_val!r}"
            )
        if raw_clamp != "none" and mode != "project":
            raise ControlVectorError(
                f"{source_label}: glp.clamp={raw_clamp!r} requires mode='project'"
            )

        # Conformance item 13: glp.orientation_margin (fail if present and <= 0)
        raw_margins = meta.get("glp.orientation_margin")
        if raw_margins is not None and str(raw_margins).strip():
            for tok in str(raw_margins).split(","):
                s = tok.strip()
                if not s:
                    continue
                if ":" not in s:
                    raise ControlVectorError(
                        f"{source_label}: malformed glp.orientation_margin entry {s!r}"
                    )
                k_s, v_s = s.split(":", 1)
                m_val = float(v_s.strip())
                if not np.isfinite(m_val) or m_val <= 0.0:
                    raise ControlVectorError(
                        f"{source_label}: non-positive glp.orientation_margin[{k_s}]={m_val!r}"
                    )

        # Experimental tau keys (`glp.clamp_tau`/`glp.layer_taus`, plus legacy fallback)
        raw_tau_val = (
            meta.get("glp.clamp_tau")
            if "glp.clamp_tau" in meta
            else meta.get("controlvector.projection_tau", 0.0)
        )
        projection_tau = float(raw_tau_val)
        if not np.isfinite(projection_tau) or projection_tau < 0.0:
            raise ControlVectorError(
                f"{source_label}: invalid glp.clamp_tau={projection_tau!r} (must be finite >= 0)"
            )
        raw_ltaus = (
            meta.get("glp.layer_taus")
            if "glp.layer_taus" in meta
            else meta.get("controlvector.layer_taus")
        )
        layer_taus = _parse_layer_scales(raw_ltaus)
        for l_idx, l_tau in layer_taus.items():
            if l_idx not in layers_out:
                raise ControlVectorError(
                    f"{source_label}: glp.layer_taus layer {l_idx} not in tensor layers"
                )
            if l_tau < 0.0:
                raise ControlVectorError(
                    f"{source_label}: negative glp.layer_taus[{l_idx}]={l_tau!r}"
                )

        probes_out: dict[int, np.ndarray] | None = None
        if grouped_probes:
            if sorted(grouped_probes) != sorted(grouped):
                raise ControlVectorError(
                    f"{source_label}: probe.* layer set {sorted(grouped_probes)} != direction.* layers {sorted(grouped)}"
                )
            probes_out = {}
            for layer_idx, pmap in sorted(grouped_probes.items()):
                if sorted(pmap) != list(range(rank)):
                    raise ControlVectorError(
                        f"{source_label}: probe layer {layer_idx} indices {sorted(pmap)} != 0..{rank - 1}"
                    )
                p_rows = [pmap[j] for j in range(rank)]
                if any(int(r.size) != hidden_size for r in p_rows):
                    raise ControlVectorError(
                        f"{source_label}: probe layer {layer_idx} width mismatch (expected {hidden_size})"
                    )
                probes_out[layer_idx] = np.ascontiguousarray(np.stack(p_rows, axis=0), dtype=np.float32)

            ph = hashlib.sha256()
            for layer_idx in sorted(probes_out):
                for j in range(rank):
                    ph.update(np.ascontiguousarray(probes_out[layer_idx][j], dtype="<f4").tobytes())
            computed_probe_sha = ph.hexdigest()
            declared_probe_sha = meta.get("glp.probe_sha256")
            if declared_probe_sha is not None and str(declared_probe_sha) != computed_probe_sha:
                raise ControlVectorError(
                    f"{source_label}: glp.probe_sha256 mismatch "
                    f"(declared {str(declared_probe_sha)[:16]} != computed {computed_probe_sha[:16]})"
                )

            # GLP v4 biorthogonality check: max |W V^T - I_k| <= 1e-3 in float64
            eye_k = np.eye(rank, dtype=np.float64)
            for layer_idx in sorted(probes_out):
                w_mat = probes_out[layer_idx].astype(np.float64)
                v_mat = layers_out[layer_idx].astype(np.float64)
                biorth_err = float(np.max(np.abs(w_mat @ v_mat.T - eye_k)))
                if not np.isfinite(biorth_err) or biorth_err > 1e-3:
                    raise ControlVectorError(
                        f"{source_label}: layer {layer_idx} probe/direction biorthogonality "
                        f"violation (max |W V^T - I|={biorth_err:.2e} > 1e-3)"
                    )
        elif "glp.probe_sha256" in meta:
            raise ControlVectorError(
                f"{source_label}: glp.probe_sha256 declared without any probe.* tensors"
            )

        raw_biases = meta.get("glp.layer_biases")
        layer_biases: dict[int, np.ndarray] = {}
        if raw_biases is not None and str(raw_biases).strip():
            if spec_ver < 4:
                raise ControlVectorError(
                    f"{source_label}: glp.layer_biases requires glp.spec_version >= 4"
                )
            if mode != "project":
                raise ControlVectorError(
                    f"{source_label}: glp.layer_biases requires glp.mode='project'"
                )
            layer_biases = _parse_layer_biases(raw_biases, rank)
            for l_idx in layer_biases:
                if l_idx not in layers_out:
                    raise ControlVectorError(
                        f"{source_label}: glp.layer_biases layer {l_idx} not in tensor layers"
                    )

        raw_scope = "all"
        if "glp.apply_scope" in meta:
            if spec_ver < 5:
                raise ControlVectorError(
                    f"{source_label}: glp.apply_scope requires glp.spec_version >= 5 (got {spec_ver})"
                )
            raw_ns = meta.get("glp.apply_scope")
            if not isinstance(raw_ns, str):
                raise ControlVectorError(
                    f"{source_label}: glp.apply_scope must be a string, got {type(raw_ns).__name__}"
                )
            raw_scope = raw_ns.strip().lower()
            if raw_scope not in ("all", "decode_only"):
                raise ControlVectorError(
                    f"{source_label}: unsupported glp.apply_scope={raw_ns!r}"
                )

        preserve_norm = False
        if "glp.preserve_norm" in meta:
            if spec_ver < 5:
                raise ControlVectorError(
                    f"{source_label}: glp.preserve_norm requires glp.spec_version >= 5 (got {spec_ver})"
                )
            raw_npn = meta.get("glp.preserve_norm")
            if not isinstance(raw_npn, bool):
                raise ControlVectorError(
                    f"{source_label}: glp.preserve_norm must be bool, got {type(raw_npn).__name__}"
                )
            preserve_norm = raw_npn
        if preserve_norm and mode != "project":
            raise ControlVectorError(
                f"{source_label}: glp.preserve_norm=true requires glp.mode='project', got {mode!r}"
            )

        # GLP v6 optional keys & tensors: response_knee, layer_knees, gate.*, mod.*
        response_knee = 0.0
        if "glp.response_knee" in meta:
            if spec_ver < 6:
                raise ControlVectorError(
                    f"{source_label}: glp.response_knee requires glp.spec_version >= 6 (got {spec_ver})"
                )
            if mode != "project":
                raise ControlVectorError(
                    f"{source_label}: glp.response_knee requires glp.mode='project', got {mode!r}"
                )
            raw_rk = meta["glp.response_knee"]
            if isinstance(raw_rk, bool):
                raise ControlVectorError(f"{source_label}: glp.response_knee must be numeric")
            response_knee = float(raw_rk)
            if not np.isfinite(response_knee) or response_knee < 0.0:
                raise ControlVectorError(
                    f"{source_label}: invalid glp.response_knee={raw_rk!r} (must be finite >= 0)"
                )
            if response_knee > 0.0 and raw_clamp != "relu":
                raise ControlVectorError(
                    f"{source_label}: glp.response_knee > 0 requires glp.clamp='relu'"
                )

        layer_knees: dict[int, float] = {}
        if "glp.layer_knees" in meta and str(meta["glp.layer_knees"]).strip():
            if spec_ver < 6:
                raise ControlVectorError(
                    f"{source_label}: glp.layer_knees requires glp.spec_version >= 6 (got {spec_ver})"
                )
            if mode != "project":
                raise ControlVectorError(
                    f"{source_label}: glp.layer_knees requires glp.mode='project', got {mode!r}"
                )
            layer_knees = _parse_layer_scales(meta["glp.layer_knees"])
            for l_idx, l_knee in layer_knees.items():
                if l_idx not in layers_out:
                    raise ControlVectorError(
                        f"{source_label}: glp.layer_knees layer {l_idx} not in tensor layers"
                    )
                if l_knee < 0.0:
                    raise ControlVectorError(
                        f"{source_label}: negative glp.layer_knees[{l_idx}]={l_knee!r}"
                    )
                if l_knee > 0.0 and raw_clamp != "relu":
                    raise ControlVectorError(
                        f"{source_label}: glp.layer_knees > 0 requires glp.clamp='relu'"
                    )

        declared_gate_layer: int | None = None
        has_any_gate_meta = False
        if "glp.gate_layer" in meta:
            if spec_ver < 6:
                raise ControlVectorError(
                    f"{source_label}: glp.gate_layer requires glp.spec_version >= 6 (got {spec_ver})"
                )
            raw_gl = meta["glp.gate_layer"]
            if isinstance(raw_gl, bool) or not isinstance(raw_gl, int) or raw_gl < 0:
                raise ControlVectorError(
                    f"{source_label}: glp.gate_layer must be a non-negative integer, got {raw_gl!r}"
                )
            declared_gate_layer = int(raw_gl)
            has_any_gate_meta = True

        gate_bias = 0.0
        gate_beta = 4.0
        gate_floor = 0.05
        gate_ceil = 0.95
        for gkey in ("glp.gate_bias", "glp.gate_beta", "glp.gate_floor", "glp.gate_ceil"):
            if gkey in meta:
                if spec_ver < 6:
                    raise ControlVectorError(
                        f"{source_label}: {gkey} requires glp.spec_version >= 6 (got {spec_ver})"
                    )
                has_any_gate_meta = True
                raw_gv = meta[gkey]
                if isinstance(raw_gv, bool):
                    raise ControlVectorError(f"{source_label}: {gkey} must be numeric")
                gv_f = float(raw_gv)
                if not np.isfinite(gv_f):
                    raise ControlVectorError(f"{source_label}: {gkey} must be finite, got {raw_gv!r}")
                if gkey == "glp.gate_bias":
                    gate_bias = gv_f
                elif gkey == "glp.gate_beta":
                    if gv_f < 0.0:
                        raise ControlVectorError(
                            f"{source_label}: glp.gate_beta must be >= 0, got {raw_gv!r}"
                        )
                    gate_beta = gv_f
                elif gkey == "glp.gate_floor":
                    if not (0.0 <= gv_f <= 1.0):
                        raise ControlVectorError(
                            f"{source_label}: glp.gate_floor must be in [0, 1], got {raw_gv!r}"
                        )
                    gate_floor = gv_f
                elif gkey == "glp.gate_ceil":
                    if not (0.0 <= gv_f <= 1.0):
                        raise ControlVectorError(
                            f"{source_label}: glp.gate_ceil must be in [0, 1], got {raw_gv!r}"
                        )
                    gate_ceil = gv_f
        if gate_ceil < gate_floor:
            raise ControlVectorError(
                f"{source_label}: glp.gate_ceil ({gate_ceil}) < glp.gate_floor ({gate_floor})"
            )

        if len(grouped_gates) > 1:
            raise ControlVectorError(
                f"{source_label}: at most one gate.<L> tensor is supported (got {sorted(grouped_gates)})"
            )
        if not grouped_gates and has_any_gate_meta:
            raise ControlVectorError(
                f"{source_label}: orphan glp.gate_* metadata declared without gate.<L> tensor"
            )
        gate_layer_out: int | None = None
        gate_vec_out: np.ndarray | None = None
        if len(grouped_gates) == 1:
            if raw_scope != "decode_only":
                raise ControlVectorError(
                    f"{source_label}: gate.<L> requires glp.apply_scope='decode_only'"
                )
            actual_gl, garr = next(iter(grouped_gates.items()))
            if declared_gate_layer is not None and actual_gl != declared_gate_layer:
                raise ControlVectorError(
                    f"{source_label}: gate.{actual_gl} does not match glp.gate_layer={declared_gate_layer}"
                )
            min_steered = min(layers_out)
            if actual_gl > min_steered:
                raise ControlVectorError(
                    f"{source_label}: gate.{actual_gl} must be <= min(direction.* layers) ({min_steered})"
                )
            if int(garr.size) != hidden_size:
                raise ControlVectorError(
                    f"{source_label}: gate.{actual_gl} width ({garr.size}) != direction width ({hidden_size})"
                )
            gate_layer_out = actual_gl
            gate_vec_out = garr

        mod_beta = 1.0
        has_any_mod_meta = False
        if "glp.mod_beta" in meta:
            if spec_ver < 6:
                raise ControlVectorError(
                    f"{source_label}: glp.mod_beta requires glp.spec_version >= 6 (got {spec_ver})"
                )
            if mode != "project":
                raise ControlVectorError(
                    f"{source_label}: glp.mod_beta requires glp.mode='project', got {mode!r}"
                )
            raw_mb = meta["glp.mod_beta"]
            if isinstance(raw_mb, bool):
                raise ControlVectorError(f"{source_label}: glp.mod_beta must be numeric")
            mod_beta = float(raw_mb)
            if not np.isfinite(mod_beta) or mod_beta < 0.0:
                raise ControlVectorError(f"{source_label}: glp.mod_beta must be finite and >= 0")
            has_any_mod_meta = True

        mod_biases: dict[int, float] = {}
        if "glp.mod_biases" in meta and str(meta["glp.mod_biases"]).strip():
            if spec_ver < 6:
                raise ControlVectorError(
                    f"{source_label}: glp.mod_biases requires glp.spec_version >= 6 (got {spec_ver})"
                )
            if mode != "project":
                raise ControlVectorError(
                    f"{source_label}: glp.mod_biases requires glp.mode='project', got {mode!r}"
                )
            mod_biases = _parse_layer_scales(meta["glp.mod_biases"])
            if mod_biases:
                has_any_mod_meta = True

        if not grouped_mods and has_any_mod_meta:
            raise ControlVectorError(
                f"{source_label}: orphan glp.mod_* metadata declared without mod.<L> tensors"
            )
        for ml, marr in sorted(grouped_mods.items()):
            if ml not in layers_out:
                raise ControlVectorError(
                    f"{source_label}: mod.{ml} references layer not in direction.*"
                )
            if int(marr.size) != hidden_size:
                raise ControlVectorError(
                    f"{source_label}: mod.{ml} width ({marr.size}) != direction width ({hidden_size})"
                )
        for l_idx in mod_biases:
            if l_idx not in grouped_mods:
                raise ControlVectorError(
                    f"{source_label}: glp.mod_biases layer {l_idx} has no matching mod.{l_idx} tensor"
                )

        return cls(
            name=name,
            layout=layout,
            mode=mode,
            spec_version=spec_ver,
            rank=rank,
            hook_point=hook_point,
            alpha_default=alpha_default,
            layers=layers_out,
            layer_alphas=layer_alphas,
            hidden_size=hidden_size,
            content_sha256=computed_sha,
            stream_mode=stream_mode,
            projection_clamp=raw_clamp,
            projection_tau=projection_tau,
            layer_taus=layer_taus,
            apply_scope=raw_scope,
            preserve_norm=preserve_norm,
            probes=probes_out,
            layer_biases=layer_biases,
            response_knee=response_knee,
            layer_knees=layer_knees,
            gate_layer=gate_layer_out,
            gate_vec=gate_vec_out,
            gate_bias=gate_bias,
            gate_beta=gate_beta,
            gate_floor=gate_floor,
            gate_ceil=gate_ceil,
            mod_vecs=grouped_mods,
            mod_biases=mod_biases,
            mod_beta=mod_beta,
            metadata=meta,
        )

    def check_environment_warnings(
        self,
        *,
        quant_sha256: str | None = None,
        kv_cache_quant: str | None = None,
    ) -> list[str]:
        """Return non-fatal warnings when loaded onto an untested quant or KV cache setting."""
        warnings: list[str] = []
        meta = self.metadata
        derived_at = meta.get("glp.derived_at")
        if derived_at and derived_at != self.hook_point:
            warnings.append(
                f"Transferred vector: glp.derived_at={derived_at!r} != hook_point={self.hook_point!r}"
            )
        file_q = meta.get("controlvector.env.quant_sha256") or meta.get("cvec.env.quant_sha256")
        file_qspec = meta.get("controlvector.env.quant_spec") or meta.get("cvec.env.quant_spec")
        if quant_sha256 and file_q and str(file_q) != quant_sha256:
            warnings.append(
                f"Quantization mismatch: vector provenance quant_sha256={str(file_q)[:12]} "
                f"({file_qspec or 'unknown'}), active model={quant_sha256[:12]}."
            )
        file_kv = meta.get("controlvector.env.kv_cache_quant") or meta.get("cvec.env.kv_cache_quant")
        if kv_cache_quant and file_kv and str(file_kv) != kv_cache_quant:
            warnings.append(
                f"KV cache quant mismatch: vector provenance kv_cache_quant={file_kv!r}, "
                f"active server={kv_cache_quant!r}."
            )
        if self.projection_clamp == "relu" and not meta.get("glp.orientation_margin"):
            warnings.append(
                "glp.clamp='relu' without glp.orientation_margin: row orientation is unattested."
            )
        if self.probes is not None:
            high_layers: list[int] = []
            max_probe_norm = 0.0
            for l_idx in sorted(self.probes):
                norms = np.linalg.norm(self.probes[l_idx].astype(np.float64), axis=-1)
                l_max = float(np.max(norms)) if norms.size else 0.0
                if l_max > max_probe_norm:
                    max_probe_norm = l_max
                if l_max > 4.0:
                    high_layers.append(l_idx)
            if high_layers:
                warnings.append(
                    f"Oblique probe norm exceeds 4.0 (max ||w||_2={max_probe_norm:.2f} "
                    f"at {len(high_layers)} layer(s): {high_layers[:6]}); high gain may amplify noise."
                )
        return warnings

    def to_info_dict(self, provenance_warnings: list[str] | None = None) -> dict[str, Any]:
        return {
            "name": self.name,
            "layout": self.layout,
            "mode": self.mode,
            "spec_version": self.spec_version,
            "rank": self.rank,
            "hook_point": self.hook_point,
            "alpha_default": self.alpha_default,
            "hidden_size": self.hidden_size,
            "stream_mode": self.stream_mode,
            "projection_clamp": self.projection_clamp,
            "projection_tau": self.projection_tau,
            "apply_scope": self.apply_scope,
            "preserve_norm": self.preserve_norm,
            "oblique": self.probes is not None or bool(self.layer_biases),
            "response_knee": self.response_knee,
            "has_gate": self.has_gate,
            "gate_layer": self.gate_layer,
            "has_mod": bool(self.mod_vecs),
            "layers": self.sorted_layers,
            "content_sha256": self.content_sha256,
            "runtime_digest": self.runtime_digest,
            "provenance_warnings": list(provenance_warnings or []),
        }

    def _get_gate_tensor(self, device: torch.device) -> torch.Tensor:
        cached = self._gate_device_cache.get(device)
        if cached is not None:
            return cached
        assert self.gate_vec is not None
        gvec = torch.from_numpy(self.gate_vec).to(device=device, dtype=torch.float32)
        self._gate_device_cache[device] = gvec
        return gvec

    def eval_gate(self, x: torch.Tensor, gate_pos: int) -> float:
        """Evaluate the GLP v6 prompt-latched gate scalar at `gate_pos` BEFORE steering."""
        if self.gate_vec is None:
            return 1.0
        seq_len = int(x.shape[1])
        if seq_len <= 0 or gate_pos < 0 or gate_pos >= seq_len:
            return 0.0
        gvec = self._get_gate_tensor(x.device)
        h_pos = x[0, gate_pos].float()
        if h_pos.ndim == 2:
            if gvec.numel() == h_pos.shape[0] * h_pos.shape[1]:
                flat = h_pos.reshape(-1)
            elif self.stream_mode == "single":
                flat = h_pos[0]
            else:
                flat = h_pos.mean(dim=0)
        else:
            flat = h_pos.reshape(-1)
        score = float(torch.dot(flat, gvec).item()) - self.gate_bias
        if self.gate_beta == 0.0:
            g = 1.0 if score > 0.0 else 0.0
        else:
            z = max(-60.0, min(60.0, self.gate_beta * score))
            g = 1.0 / (1.0 + float(np.exp(-z)))
        if g < self.gate_floor:
            return 0.0
        if g > self.gate_ceil:
            return 1.0
        return float(g)

    def _get_device_tensors(
        self, layer_idx: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        key = (layer_idx, device)
        cached = self._device_cache.get(key)
        if cached is not None:
            return cached
        dirs = torch.from_numpy(self.layers[layer_idx]).to(device=device, dtype=torch.float32)
        read_dirs = (
            torch.from_numpy(self.probes[layer_idx]).to(device=device, dtype=torch.float32)
            if self.probes is not None
            else dirs
        )
        alphas = torch.from_numpy(self.layer_alphas[layer_idx]).to(device=device, dtype=torch.float32)
        bias_np = self.layer_biases.get(layer_idx)
        biases = (
            torch.from_numpy(bias_np).to(device=device, dtype=torch.float32)
            if bias_np is not None
            else None
        )
        mod_np = self.mod_vecs.get(layer_idx)
        mod_vec = (
            torch.from_numpy(mod_np).to(device=device, dtype=torch.float32)
            if mod_np is not None
            else None
        )
        self._device_cache[key] = (dirs, read_dirs, alphas, biases, mod_vec)
        return dirs, read_dirs, alphas, biases, mod_vec

    def apply_layer_(
        self,
        x: torch.Tensor,
        layer_idx: int,
        steer_from_pos: int = 0,
        gate_scale: float = 1.0,
    ) -> torch.Tensor:
        """Apply this control vector in-place to residual tensor `x` in float32."""
        if layer_idx not in self.layers or gate_scale == 0.0:
            return x
        if steer_from_pos > 0:
            if steer_from_pos >= x.shape[1]:
                return x
            target = x[:, steer_from_pos:]
        else:
            target = x

        dirs, read_dirs, alphas, biases, mod_vec = self._get_device_tensors(layer_idx, target.device)
        if gate_scale != 1.0:
            alphas = alphas * float(gate_scale)
        orig_dtype = target.dtype
        h = target.float()

        tau = self.layer_taus.get(layer_idx, self.projection_tau)
        knee = self.layer_knees.get(layer_idx, self.response_knee)
        mod_bias = self.mod_biases.get(layer_idx, 0.0)
        mod_beta = self.mod_beta

        def _shape_coeffs(mat: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
            if biases is not None:
                coeffs = coeffs - biases
            if self.projection_clamp == "relu":
                coeffs = torch.clamp(coeffs - tau, min=0.0)
                if knee > 0.0:
                    coeffs = coeffs * (coeffs / (coeffs + knee))
            if mod_vec is not None:
                m_src = mat.mean(dim=2) if (mat.ndim == 4 and self.stream_mode == "per_stream") else mat
                mdot = torch.matmul(m_src, mod_vec) - mod_bias
                if mod_beta == 0.0:
                    m_scale = (mdot > 0.0).to(dtype=coeffs.dtype)
                else:
                    z = torch.clamp(mod_beta * mdot, min=-60.0, max=60.0)
                    m_scale = torch.sigmoid(z)
                if mat.ndim == 4 and self.stream_mode == "per_stream":
                    m_scale = m_scale.unsqueeze(-2)
                coeffs = coeffs * m_scale.unsqueeze(-1)
            return coeffs

        def _restore_norm(
            h_orig: torch.Tensor, h_new: torch.Tensor, eff_coeffs: torch.Tensor
        ) -> torch.Tensor:
            orig_norm = torch.linalg.vector_norm(h_orig, dim=-1, keepdim=True)
            new_norm = torch.linalg.vector_norm(h_new, dim=-1, keepdim=True)
            fired = (eff_coeffs != 0).any(dim=-1, keepdim=True)
            if fired.ndim < orig_norm.ndim:
                fired = fired.unsqueeze(-2)
            safe_new = torch.where(new_norm > 1e-6, new_norm, torch.ones_like(new_norm))
            scale = orig_norm / safe_new
            apply_mask = fired & (orig_norm > 1e-6) & (new_norm > 1e-6) & torch.isfinite(scale) & (scale > 0)
            return torch.where(apply_mask, h_new * scale, h_new)

        if self.mode == "project":
            if h.ndim == 4 and dirs.shape[-1] == h.shape[2] * h.shape[3]:
                # Stream-major concatenated multi-stream residual space (bsz, seq, S*H)
                h_flat = h.reshape(h.shape[0], h.shape[1], -1)
                coeffs = _shape_coeffs(h_flat, torch.matmul(h_flat, read_dirs.T))
                eff_coeffs = coeffs * alphas
                delta = torch.matmul(eff_coeffs, dirs)
                h_new_flat = h_flat - delta
                if self.preserve_norm:
                    h_new_flat = _restore_norm(h_flat, h_new_flat, eff_coeffs)
                h = h_new_flat.reshape_as(h)
            elif h.ndim == 4 and self.stream_mode == "single":
                # Stream 0 only on multi-stream hyper-connection residuals
                h0 = h[:, :, 0, :]
                coeffs = _shape_coeffs(h0, torch.matmul(h0, read_dirs.T))
                eff_coeffs = coeffs * alphas
                delta = torch.matmul(eff_coeffs, dirs)  # (bsz, seq, hidden)
                h0_new = h0 - delta
                if self.preserve_norm:
                    h0_new = _restore_norm(h0, h0_new, eff_coeffs)
                h = h.clone()
                h[:, :, 0, :] = h0_new
            elif h.ndim == 4 and self.stream_mode != "per_stream":
                # Canonical hyper-connection reduction: project mean over copies, broadcast to all
                h_mean = h.mean(dim=2)
                coeffs = _shape_coeffs(h_mean, torch.matmul(h_mean, read_dirs.T))
                eff_coeffs = coeffs * alphas
                delta = torch.matmul(eff_coeffs, dirs)  # (bsz, seq, hidden)
                h_new = h - delta.unsqueeze(2)
                if self.preserve_norm:
                    h_new = _restore_norm(h, h_new, eff_coeffs)
                h = h_new
            else:
                coeffs = _shape_coeffs(h, torch.matmul(h, read_dirs.T))
                eff_coeffs = coeffs * alphas
                delta = torch.matmul(eff_coeffs, dirs)
                h_new = h - delta
                if self.preserve_norm:
                    h_new = _restore_norm(h, h_new, eff_coeffs)
                h = h_new
        else:
            offset = (alphas[:, None] * dirs).sum(dim=0)
            if h.ndim == 4 and dirs.shape[-1] == h.shape[2] * h.shape[3]:
                h = (h.reshape(h.shape[0], h.shape[1], -1) + offset).reshape_as(h)
            elif h.ndim == 4 and self.stream_mode == "single":
                h = h.clone()
                h[:, :, 0, :] = h[:, :, 0, :] + offset
            else:
                h = h + offset

        if orig_dtype == torch.float32:
            target.copy_(h)
        else:
            target.copy_(h.to(orig_dtype))
        return x


def resolve_two_stage_gate_pos(
    prompt_text: str | None,
    tokenizer: Any | None,
    prompt_len: int,
    *,
    add_bos: bool = False,
) -> int:
    """Resolve GLP v6 `gate_pos`, anchoring non-empty two-stage `<think>...</think>` turns back to `<think>\\n`."""
    default_pos = max(0, prompt_len - 1)
    if not prompt_text or tokenizer is None or prompt_len <= 1:
        return default_pos
    close_idx = prompt_text.rfind("</think>")
    if close_idx < 0:
        return default_pos
    open_idx = prompt_text.rfind("<think>", 0, close_idx)
    if open_idx < 0:
        return default_pos
    # Only anchor if `<think>...</think>` belongs to the final assistant turn (nothing substantial after `</think>`)
    tail = prompt_text[close_idx + len("</think>") :]
    if tail.strip():
        return default_pos
    inner = prompt_text[open_idx + len("<think>") : close_idx]
    if not inner.strip():
        # Empty `no_think` block (`<think>\n\n</think>\n\n`): keep at `T - 1`
        return default_pos
    prefix = prompt_text[: open_idx + len("<think>")]
    if prompt_text[len(prefix) : len(prefix) + 1] == "\n":
        prefix = prefix + "\n"
    try:
        ids = tokenizer.encode(prefix, add_bos=add_bos, encode_special_tokens=True, embeddings=[])
        n_tok = int(ids.shape[-1]) if hasattr(ids, "shape") else len(ids)
        if 1 <= n_tok < prompt_len:
            return n_tok - 1
    except Exception:
        pass
    return default_pos


def has_active_control_vector(
    control_vectors: list[ControlVector | None] | None,
    layer_idx: int | None,
    *,
    hook_point: str | None = None,
) -> bool:
    """Fast check whether any sequence in the current batch steers or gates at `layer_idx`."""
    if not control_vectors or layer_idx is None:
        return False
    for cv in control_vectors:
        if cv is None:
            continue
        if hook_point is None:
            if layer_idx in cv.layers or (cv.has_gate and cv.gate_layer == layer_idx):
                return True
        else:
            if hook_point == "residual_stream_post_layer" and cv.has_gate and cv.gate_layer == layer_idx:
                return True
            if cv.hook_point == hook_point and layer_idx in cv.layers:
                return True
    return False


def apply_control_vectors_(
    x: torch.Tensor,
    layer_idx: int | None,
    control_vectors: list[ControlVector | None] | None,
    steer_from_pos: int = 0,
    gate_scales: list[float] | None = None,
    gate_positions: list[int | None] | None = None,
    *,
    hook_point: str = "residual_stream_post_layer",
) -> torch.Tensor:
    """Apply per-sequence control vectors to tensor `x` across a batch at `hook_point`.

    Enforces GLP v6 gate-before-steer ordering: whenever `hook_point == 'residual_stream_post_layer'`,
    `cv.gate_layer == layer_idx`, and `gate_positions[b]` is in-range, evaluates `cv.eval_gate`
    BEFORE steering `layer_idx` and writes the latched scalar into `gate_scales[b]`.
    """
    if not control_vectors or layer_idx is None:
        return x
    bsz = x.shape[0]
    n_seq = min(bsz, len(control_vectors))

    # 1. GLP v6 gate-before-steer evaluation (mutates gate_scales in place on post-layer residual)
    if hook_point == "residual_stream_post_layer" and gate_positions is not None and gate_scales is not None:
        for b in range(n_seq):
            cv = control_vectors[b]
            if cv is None or not cv.has_gate or cv.gate_layer != layer_idx:
                continue
            gpos = gate_positions[b] if b < len(gate_positions) else None
            if gpos is not None and 0 <= gpos < int(x.shape[1]):
                gate_scales[b] = cv.eval_gate(x[b : b + 1], gpos)

    # 2. Fast batched path when all sequences share one vector & identical gate_scale
    first = control_vectors[0]
    first_g = gate_scales[0] if (gate_scales is not None and len(gate_scales) > 0) else 1.0
    same_cv = len(control_vectors) == 1 or all(cv is first for cv in control_vectors[:n_seq])
    same_g = gate_scales is None or all(
        (gate_scales[b] if b < len(gate_scales) else 1.0) == first_g for b in range(n_seq)
    )
    if same_cv and same_g:
        if (
            first is not None
            and first.hook_point == hook_point
            and layer_idx in first.layers
            and first_g != 0.0
        ):
            first.apply_layer_(x, layer_idx, steer_from_pos=steer_from_pos, gate_scale=first_g)
        return x

    # 3. Per-sequence path for mixed vectors or heterogeneous latched gate scales
    for b in range(n_seq):
        cv = control_vectors[b]
        if cv is None or cv.hook_point != hook_point or layer_idx not in cv.layers:
            continue
        g = gate_scales[b] if (gate_scales is not None and b < len(gate_scales)) else 1.0
        if g != 0.0:
            cv.apply_layer_(x[b : b + 1], layer_idx, steer_from_pos=steer_from_pos, gate_scale=g)
    return x
