"""Minimal 2-function top-level API for MEB-E8-KV: `compress()` and `attention_decode()`.

Designed for direct integration into custom PyTorch, vLLM, SGLang, or NumPy inference loops:

    cache = compress(k, v, bits=2.0, symmetric=True)
    out, stats = attention_decode(q, cache, eps_l1=1e-4)

- Accepts NumPy arrays or PyTorch CPU/CUDA tensors (`[H_kv, S, D]` or `[B, H_kv, S, D]`).
- Preserves caller tensor type, dtype, device, and batch layout.
- Automatically dispatches to compiled Tensor-Core CUDA kernels (`MEBE8CudaRunner`) when
  inputs are PyTorch CUDA tensors matching the compiled kernel geometry (`H_kv=2, H_q=16,
  D=256, S%128==0`) and `nvcc` is available; falls back cleanly to the exact CPU codec
  for all other geometries, non-multiples of 128 (via sliding tail), or CPU tensors.
"""

from __future__ import annotations

import math
import shutil
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .codec import DEFAULT_BLOCK_SIZE, MEBE8Config, MEBE8KVCache
from .cuda_backend import (
    D_HEAD,
    H_KV,
    H_Q,
    LB,
    MEBE8CudaRunner,
    SM_SCALE,
    detect_cuda_arch,
    pack_meb_e8_cuda_layout,
    upload_packed_meb_layer_gpu,
)

# Lazy per-(device, arch) cache of MEBE8CudaRunner instances to avoid re-allocating scratchpads.
_CUDA_RUNNER_CACHE: Dict[Tuple[str, str], MEBE8CudaRunner] = {}


def _resolve_cuda_tier_key(bits: float, symmetric: bool) -> Optional[str]:
    b = round(float(bits), 2)
    if b == 1.5:
        return "meb_e8_1p5b"
    if b == 2.0:
        return "meb_e8_2p0b_sym" if symmetric else "meb_e8_2p0b"
    if b == 2.5:
        return "meb_e8_2p5b"
    if b == 3.0:
        return "meb_e8_3p0b"
    return None


@dataclass
class _InputMeta:
    kind: str  # "numpy" or "torch"
    dtype: Any
    device: Any = None
    batched: bool = False


def _is_torch_tensor(x: Any) -> bool:
    if isinstance(x, np.ndarray):
        return False
    try:
        import torch

        return isinstance(x, torch.Tensor)
    except Exception:
        return False


def _to_numpy_4d(x: Any, *, name: str) -> Tuple[np.ndarray, _InputMeta]:
    """Convert `[H, S, D]` or `[B, H, S, D]` tensor/array to `[B, H, S, D]` float32 NumPy."""
    if _is_torch_tensor(x):  # pragma: no cover
        import torch

        arr = x.detach().to(device="cpu", dtype=torch.float32).numpy()
        meta = _InputMeta(kind="torch", dtype=x.dtype, device=x.device, batched=(arr.ndim == 4))
    else:
        arr = np.asarray(x, dtype=np.float32)
        orig_dtype = x.dtype if isinstance(x, np.ndarray) else arr.dtype
        meta = _InputMeta(kind="numpy", dtype=orig_dtype, device=None, batched=(arr.ndim == 4))

    if arr.ndim == 3:
        arr = arr[None, :, :, :]
    elif arr.ndim != 4:
        raise ValueError(f"Expected {name} with shape [H_kv, S, D] or [B, H_kv, S, D], got {arr.shape}")
    return np.ascontiguousarray(arr), meta


def _restore_like(arr: np.ndarray, meta: _InputMeta) -> Any:
    if meta.kind == "torch":  # pragma: no cover
        import torch

        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=meta.device, dtype=meta.dtype)
    return arr.astype(meta.dtype, copy=False)


def _get_cuda_runner(device: Any, *, max_b: int, max_blocks: int) -> MEBE8CudaRunner:  # pragma: no cover
    import torch

    dev = torch.device(device)
    arch = detect_cuda_arch(dev)
    key = (str(dev), arch)
    runner = _CUDA_RUNNER_CACHE.get(key)
    if runner is None or runner.max_b < max_b or runner.max_blocks < max_blocks:
        runner = MEBE8CudaRunner(
            arch=arch,
            max_b=max(max_b, 8),
            max_blocks=max(max_blocks, 2048),
            device=str(dev),
        )
        _CUDA_RUNNER_CACHE[key] = runner
    return runner


@dataclass
class CompressedKVCache:
    """Handle returned by `compress(k, v, ...)` and consumed by `attention_decode(q, cache, ...)`."""

    bits: float
    symmetric: bool
    block_size: int
    h_kv: int
    head_dim: int
    batch_size: int
    batched: bool
    backend: str  # "cpu" or "cuda"
    _meta: _InputMeta
    _cpu_caches: List[MEBE8KVCache] = field(default_factory=list)
    _cuda_state: Optional[Dict[str, Any]] = None

    @property
    def seq_len(self) -> int:
        if self._cuda_state is not None:
            return int(self._cuda_state["seq_len"])
        return self._cpu_caches[0].seq_len if self._cpu_caches else 0

    @property
    def num_compressed_blocks(self) -> int:
        if self._cuda_state is not None:
            return int(self._cuda_state["n_blocks"])
        return self._cpu_caches[0].num_compressed_blocks if self._cpu_caches else 0

    def memory_bytes(self) -> int:
        """Exact wire byte footprint of the compressed KV cache."""
        if self._cuda_state is not None:
            bufs = self._cuda_state["layer_bufs"]
            return sum(
                int(bufs[k].numel() * bufs[k].element_size())
                for k in ("meb_k_meta", "mu_v_i8", "sc_mu_v", "k_codes", "k_scales", "v_codes", "v_scales")
            )
        return sum(c.memory_bytes() for c in self._cpu_caches)

    def compression_ratio(self) -> float:
        """Compression ratio relative to uncompressed BF16/FP16 KV cache."""
        if self.seq_len == 0:
            return 1.0
        bf16_bytes = self.batch_size * self.h_kv * self.seq_len * self.head_dim * 4
        return float(bf16_bytes) / float(max(self.memory_bytes(), 1))

    def append(self, k_new: Any, v_new: Any) -> int:
        """Append new tokens (`[H_kv, S_new, D]` or `[B, H_kv, S_new, D]`) to the cache."""
        k_np, _ = _to_numpy_4d(k_new, name="k_new")
        v_np, _ = _to_numpy_4d(v_new, name="v_new")
        if k_np.shape != v_np.shape:
            raise ValueError(f"k_new and v_new shape mismatch: {k_np.shape} vs {v_np.shape}")
        if k_np.shape[0] != self.batch_size or k_np.shape[1] != self.h_kv or k_np.shape[3] != self.head_dim:
            raise ValueError(
                f"Expected shape ({self.batch_size}, {self.h_kv}, S_new, {self.head_dim}), got {k_np.shape}"
            )
        if self._cuda_state is not None:
            # Transition cleanly to streaming CPU cache when dynamically appending arbitrary tail sizes.
            k_prev, v_prev = self.decode()
            prev_k_np, _ = _to_numpy_4d(k_prev, name="k_prev")
            prev_v_np, _ = _to_numpy_4d(v_prev, name="v_prev")
            self._cpu_caches = []
            for b in range(self.batch_size):
                c = MEBE8KVCache(
                    bits=self.bits,
                    symmetric=self.symmetric,
                    head_dim=self.head_dim,
                    block_size=self.block_size,
                )
                c.append(prev_k_np[b], prev_v_np[b])
                self._cpu_caches.append(c)
            self._cuda_state = None
            self.backend = "cpu"

        for b in range(self.batch_size):
            self._cpu_caches[b].append(k_np[b], v_np[b])
        return self.seq_len

    def decode(self) -> Tuple[Any, Any]:
        """Materialize decompressed `(k_hat, v_hat)` matching the input tensor type and layout."""
        if self._cuda_state is not None:
            from .cuda_backend import unpack_meb_e8_cuda_layout

            pk = self._cuda_state["packed"]
            unp = unpack_meb_e8_cuda_layout(pk)
            codec = pk["codec"]
            k_hat = codec.irotate_k(unp["k_hat_rot"])[None, ...]
            v_hat = codec.irotate_v(unp["v_hat_rot"])[None, ...]
        else:
            ks, vs = [], []
            for c in self._cpu_caches:
                kb, vb = c.decode()
                ks.append(kb)
                vs.append(vb)
            k_hat = np.stack(ks, axis=0)
            v_hat = np.stack(vs, axis=0)

        if not self.batched:
            k_hat = k_hat[0]
            v_hat = v_hat[0]
        return _restore_like(k_hat, self._meta), _restore_like(v_hat, self._meta)


def compress(
    k: Any,
    v: Any,
    *,
    bits: float = 2.0,
    symmetric: bool = True,
    block_size: int = DEFAULT_BLOCK_SIZE,
    seed: int = 155,
    backend: str = "auto",
) -> CompressedKVCache:
    """Compress KV tensors into an E8 lattice + Badoiu-Clarkson MEB cache.

    Args:
        k: Key tensor/array of shape `[H_kv, S, D]` or `[B, H_kv, S, D]`.
        v: Value tensor/array with the same shape as `k`.
        bits: Target payload bitrate (`1.5`, `2.0`, `2.5`, or `3.0`).
        symmetric: Use symmetric K/V allocation when `bits=2.0` (`K2.0/V2.0`, recommended).
        block_size: Tokens per MEB compression block (default `128`).
        seed: Deterministic Rademacher-FWHT rotation seed.
        backend: `"auto"` (use CUDA kernel when inputs are eligible CUDA tensors), `"cpu"`, or `"cuda"`.

    Returns:
        `CompressedKVCache` handle for `attention_decode()`.
    """
    if backend not in ("auto", "cpu", "cuda"):
        raise ValueError(f"backend must be 'auto', 'cpu', or 'cuda', got {backend!r}")

    k_np, meta = _to_numpy_4d(k, name="k")
    v_np, _ = _to_numpy_4d(v, name="v")
    if k_np.shape != v_np.shape:
        raise ValueError(f"k and v must have identical shapes, got {k_np.shape} vs {v_np.shape}")
    B, h_kv, seq_len, head_dim = k_np.shape

    want_cuda = backend == "cuda" or (
        backend == "auto"
        and meta.kind == "torch"
        and meta.device is not None
        and getattr(meta.device, "type", None) == "cuda"
    )
    tier_key = _resolve_cuda_tier_key(bits, symmetric)
    cuda_geometry_ok = (
        B == 1
        and h_kv == H_KV
        and head_dim == D_HEAD
        and block_size == LB
        and seq_len >= LB
        and (seq_len % LB == 0)
        and tier_key is not None
    )

    if want_cuda and cuda_geometry_ok and shutil.which("nvcc") is not None:  # pragma: no cover
        import torch

        dev = meta.device if (meta.device is not None and getattr(meta.device, "type", None) == "cuda") else torch.device("cuda:0")
        packed = pack_meb_e8_cuda_layout(k_np[0], v_np[0], tier_key=tier_key, seed=seed)
        layer_bufs = upload_packed_meb_layer_gpu(packed, device=dev)
        v_s1_g = torch.from_numpy(packed["v_s1"]).to(dev)
        v_s2_g = torch.from_numpy(packed["v_s2"]).to(dev)
        return CompressedKVCache(
            bits=float(bits),
            symmetric=bool(symmetric),
            block_size=int(block_size),
            h_kv=h_kv,
            head_dim=head_dim,
            batch_size=B,
            batched=meta.batched,
            backend="cuda",
            _meta=meta,
            _cuda_state={
                "tier_key": tier_key,
                "seq_len": seq_len,
                "n_blocks": seq_len // LB,
                "packed": packed,
                "layer_bufs": layer_bufs,
                "v_s1_g": v_s1_g,
                "v_s2_g": v_s2_g,
                "device": dev,
            },
        )

    if backend == "cuda":
        raise RuntimeError(
            f"Requested backend='cuda', but requires nvcc + B=1, H_kv={H_KV}, D={D_HEAD}, "
            f"S%128==0, bits in {{1.5,2.0,2.5,3.0}}; got shape={k_np.shape}, bits={bits}"
        )

    cpu_caches: List[MEBE8KVCache] = []
    for b in range(B):
        cfg = MEBE8Config(
            bits=float(bits),
            symmetric=bool(symmetric),
            head_dim=head_dim,
            block_size=int(block_size),
            seed=int(seed),
        )
        c = MEBE8KVCache(config=cfg)
        c.append(k_np[b], v_np[b])
        cpu_caches.append(c)

    return CompressedKVCache(
        bits=float(bits),
        symmetric=bool(symmetric),
        block_size=int(block_size),
        h_kv=h_kv,
        head_dim=head_dim,
        batch_size=B,
        batched=meta.batched,
        backend="cpu",
        _meta=meta,
        _cpu_caches=cpu_caches,
    )


def attention_decode(
    q: Any,
    cache: CompressedKVCache,
    *,
    eps_l1: float = 1e-4,
    gate: Optional[Any] = None,
    use_meb_gate: bool = True,
    gate_mode: str = "certified",
    topk_keep_frac: float = 0.20,
    topk_blocks: Optional[int] = None,
    gqa_aligned: bool = True,
    sm_scale: Optional[float] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Run Dual-Mode MEB-sparse attention decode against a `CompressedKVCache`.

    Args:
        q: Query tensor/array of shape `[H_q, D]`, `[B, H_q, D]`, or `[B, H_q, 1, D]`.
        cache: Cache handle returned by `compress(k, v, ...)`.
        eps_l1: Mode-A certified softmax L1 upper bound (`||p_meb - p_dense||_1 <= eps_l1`).
            Pass `<= 0` or `use_meb_gate=False` to force exact dense E8 decoding.
        gate: Optional post-attention sigmoid gate matching `q` shape.
        use_meb_gate: Enable MEB block skipping (default `True`).
        gate_mode: `"certified"` (Mode A, Theorem 1) or `"meb_mean_topk"` (Mode B,
            zero-extra-byte budgeted Top-K scoring `q . mu_K` with sink and tail pinned).
        topk_keep_frac: Fraction of compressed blocks kept in Mode B (default `0.20` -> `80%` skip).
        topk_blocks: Optional explicit block count kept in Mode B (overrides `topk_keep_frac`).
        gqa_aligned: Share one active block subset per KV head across its GQA group in Mode B.
        sm_scale: Attention logit scale (default `1 / sqrt(head_dim)`).

    Returns:
        `(out, stats)` where `out` matches `q`'s shape, dtype, and device, and `stats`
        reports `backend`, `gate_mode`, `blocks_skipped_pct`, `dense_fallback_heads_pct`,
        `eps_l1`, `seq_len`, and `compression_ratio`.
    """
    if gate_mode not in ("certified", "meb_mean_topk"):
        raise ValueError(f"Unsupported gate_mode={gate_mode!r}; expected 'certified' or 'meb_mean_topk'")
    is_torch = _is_torch_tensor(q)
    if is_torch:  # pragma: no cover
        import torch

        q_np = q.detach().to(device="cpu", dtype=torch.float32).numpy()
        q_meta = _InputMeta(kind="torch", dtype=q.dtype, device=q.device, batched=(q_np.ndim >= 3))
    else:
        q_np = np.asarray(q, dtype=np.float32)
        orig_dt = q.dtype if isinstance(q, np.ndarray) else q_np.dtype
        q_meta = _InputMeta(kind="numpy", dtype=orig_dt, device=None, batched=(q_np.ndim >= 3))

    orig_ndim = q_np.ndim
    has_q_seq1 = False
    if orig_ndim == 2:
        q_3d = q_np[None, :, :]
    elif orig_ndim == 3:
        q_3d = q_np
    elif orig_ndim == 4 and q_np.shape[2] == 1:
        q_3d = q_np[:, :, 0, :]
        has_q_seq1 = True
    else:
        raise ValueError(f"Expected q with shape [H_q, D], [B, H_q, D], or [B, H_q, 1, D], got {q_np.shape}")

    B, h_q, d_q = q_3d.shape
    if B != cache.batch_size:
        raise ValueError(f"Batch size mismatch: q has B={B}, cache has B={cache.batch_size}")
    if d_q != cache.head_dim:
        raise ValueError(f"head_dim mismatch: q has D={d_q}, cache has D={cache.head_dim}")
    if h_q % cache.h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by cache.h_kv={cache.h_kv}")

    g_3d: Optional[np.ndarray] = None
    if gate is not None:
        if _is_torch_tensor(gate):  # pragma: no cover
            import torch

            g_raw = gate.detach().to(device="cpu", dtype=torch.float32).numpy()
        else:
            g_raw = np.asarray(gate, dtype=np.float32)
        if g_raw.ndim == 2:
            g_3d = g_raw[None, :, :]
        elif g_raw.ndim == 3:
            g_3d = g_raw
        elif g_raw.ndim == 4 and g_raw.shape[2] == 1:
            g_3d = g_raw[:, :, 0, :]
        else:
            raise ValueError(f"Unexpected gate shape {g_raw.shape}")

    eff_eps = float(eps_l1) if use_meb_gate else -1.0
    eff_scale = (1.0 / math.sqrt(float(cache.head_dim))) if sm_scale is None else float(sm_scale)

    # Fast compiled CUDA dispatch path (Mode-A certified or dense)
    if (
        cache._cuda_state is not None
        and gate_mode == "certified"
        and B == 1
        and h_q == H_Q
        and d_q == D_HEAD
    ):  # pragma: no cover
        import torch

        st = cache._cuda_state
        dev = st["device"]
        packed = st["packed"]
        codec = packed["codec"]
        seq_len = int(st["seq_len"])
        n_blocks = int(st["n_blocks"])

        runner = _get_cuda_runner(dev, max_b=B, max_blocks=n_blocks)
        q_rot_np = (codec.rotate_k(q_3d[0]) * eff_scale).astype(np.float32)
        q_rot_t = torch.from_numpy(q_rot_np).to(dev).unsqueeze(0)
        g_t = None if g_3d is None else torch.from_numpy(np.ascontiguousarray(g_3d)).to(dev)

        o_cuda = runner.run_meb_e8_layer(
            q_rot_t,
            st["layer_bufs"],
            seq_len=seq_len,
            k_bits=int(packed["k_bits"]),
            v_bits=int(packed["v_bits"]),
            eps_l1_target=eff_eps,
            v_s1=st["v_s1_g"],
            v_s2=st["v_s2_g"],
            gate=g_t,
        )
        bypassed = (eff_eps <= 0.0) or (n_blocks <= 16)
        if bypassed:
            skip_pct = 0.0
            fb_pct = 0.0
        else:
            cnts = runner.active_blk_cnt[0].cpu().numpy()
            dflags = runner.direct_dense_flag[0].cpu().numpy()
            skips = [0.0 if int(dflags[h]) != 0 else 100.0 * (1.0 - float(cnts[h]) / float(n_blocks)) for h in range(H_Q)]
            skip_pct = float(np.mean(skips))
            fb_pct = 100.0 * float(np.mean(dflags != 0))

        out_t = o_cuda.clone()
        if orig_ndim == 2:
            out_t = out_t[0]
        elif has_q_seq1:
            out_t = out_t.unsqueeze(2)
        out_final = out_t.to(device=q_meta.device, dtype=q_meta.dtype) if is_torch else out_t.cpu().numpy().astype(q_meta.dtype, copy=False)
        stats: Dict[str, Any] = {
            "backend": "cuda",
            "gate_mode": gate_mode,
            "blocks_skipped_pct": round(skip_pct, 2),
            "dense_fallback_heads_pct": round(fb_pct, 2),
            "eps_l1": float(eps_l1) if use_meb_gate else 0.0,
            "seq_len": seq_len,
            "compression_ratio": round(cache.compression_ratio(), 3),
        }
        return out_final, stats

    # Exact CPU / general-geometry path (arbitrary B, H_q, H_kv, D, S, Mode A or Mode B)
    cpu_use_gate = bool(use_meb_gate and (gate_mode == "meb_mean_topk" or eps_l1 > 0.0))
    if cache._cuda_state is not None:
        # Handle CUDA cache queried with non-16 H_q or Mode-B via exact CPU codec fallback
        pk = cache._cuda_state["packed"]
        codec = pk["codec"]
        _, _, o_b, m_b = codec.attend(
            q_3d[0],
            pk["codec_state"],
            gate=None if g_3d is None else g_3d[0],
            use_meb_gate=cpu_use_gate,
            gate_mode=gate_mode,
            eps_l1_target=max(float(eps_l1), 0.0),
            topk_keep_frac=float(topk_keep_frac),
            topk_blocks=topk_blocks,
            gqa_aligned=bool(gqa_aligned),
            sm_scale=eff_scale,
        )
        outs = [o_b]
        skip_vals = [float(m_b["blocks_skipped_pct"])]
        fb_vals = [float(m_b["dense_fallback_heads_pct"])]
    else:
        outs = []
        skip_vals = []
        fb_vals = []
        for b, c in enumerate(cache._cpu_caches):
            _, _, o_b, m_b = c.attend(
                q_3d[b],
                gate=None if g_3d is None else g_3d[b],
                use_meb_gate=cpu_use_gate,
                gate_mode=gate_mode,
                eps_l1_target=max(float(eps_l1), 0.0),
                topk_keep_frac=float(topk_keep_frac),
                topk_blocks=topk_blocks,
                gqa_aligned=bool(gqa_aligned),
                sm_scale=eff_scale,
            )
            outs.append(o_b)
            skip_vals.append(float(m_b["blocks_skipped_pct"]))
            fb_vals.append(float(m_b["dense_fallback_heads_pct"]))

    out_np = np.stack(outs, axis=0)
    if orig_ndim == 2:
        out_np = out_np[0]
    elif has_q_seq1:
        out_np = out_np[:, :, None, :]

    stats = {
        "backend": "cpu",
        "gate_mode": gate_mode,
        "blocks_skipped_pct": round(float(np.mean(skip_vals)) if skip_vals else 0.0, 2),
        "dense_fallback_heads_pct": round(float(np.mean(fb_vals)) if fb_vals else 0.0, 2),
        "eps_l1": float(eps_l1) if (use_meb_gate and gate_mode == "certified") else 0.0,
        "seq_len": cache.seq_len,
        "compression_ratio": round(cache.compression_ratio(), 3),
    }
    return _restore_like(out_np, q_meta), stats
