"""Drop-in HuggingFace `transformers`-compatible DynamicCache backed by MEB-E8-KV.

Works with or without `transformers` / `torch` installed via lazy imports:
- When `transformers` is installed, inherits from `transformers.cache_utils.Cache` so it can be
  passed directly to `model.generate(..., past_key_values=MEBE8DynamicCache(bits=2.0))`.
- Accepts `[B, H_kv, S_new, D]` PyTorch tensors OR NumPy arrays, preserving caller type/dtype/device.
- Compresses appended K/V states every `block_size` (128) tokens while retaining a sliding
  uncompressed tail `< 128` tokens, supporting arbitrary `H_kv`, `D=256`, or padded `D`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .codec import DEFAULT_BLOCK_SIZE, MEBE8Codec, MEBE8Config, MEBE8KVCache

try:  # pragma: no cover
    from transformers.cache_utils import Cache as _HFCacheBase  # type: ignore
except Exception:  # pragma: no cover
    _HFCacheBase = object

VALID_CACHE_BITS: Tuple[float, ...] = (1.5, 2.0, 2.5, 3.0)


@dataclass
class _TensorMeta:
    kind: str  # "torch", "numpy", or "duck"
    dtype: Any
    device: Any = None
    wrapper_cls: Any = None


def _extract_numpy(x: Any) -> Tuple[np.ndarray, _TensorMeta]:
    """Convert PyTorch tensor, NumPy array, or duck-typed tensor to float32 NumPy + restore metadata."""
    if isinstance(x, np.ndarray):
        return np.asarray(x, dtype=np.float32), _TensorMeta(kind="numpy", dtype=x.dtype)

    if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
        try:  # pragma: no cover
            import torch

            if isinstance(x, torch.Tensor):
                arr = x.detach().to(device="cpu", dtype=torch.float32).numpy()
                return arr, _TensorMeta(kind="torch", dtype=x.dtype, device=x.device)
        except Exception:
            pass
        arr = np.asarray(x.detach().cpu().numpy(), dtype=np.float32)
        return arr, _TensorMeta(
            kind="duck",
            dtype=getattr(x, "dtype", np.float32),
            device=getattr(x, "device", None),
            wrapper_cls=type(x),
        )

    arr = np.asarray(x, dtype=np.float32)
    return arr, _TensorMeta(kind="numpy", dtype=arr.dtype)


def _restore_tensor(arr: np.ndarray, meta: _TensorMeta) -> Any:
    """Convert float32 NumPy array back to the caller's tensor/array type, dtype, and device."""
    if meta.kind == "torch":  # pragma: no cover
        import torch

        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=meta.device, dtype=meta.dtype)
    if meta.kind == "duck" and meta.wrapper_cls is not None:
        return meta.wrapper_cls(arr.astype(meta.dtype, copy=False), device=meta.device)
    return arr.astype(meta.dtype, copy=False)


@dataclass
class _LayerCacheSlot:
    batch_caches: List[MEBE8KVCache] = field(default_factory=list)
    meta: Optional[_TensorMeta] = None
    h_kv: int = 0
    head_dim: int = 0


class MEBE8DynamicCache(_HFCacheBase):
    """Drop-in HuggingFace `Cache` implementation using data-free full-rank MEB-E8-KV.

    Every `block_size` (default 128) tokens per layer and batch element are compressed into
    block-mean-centered E8 lattice blocks with Badoiu-Clarkson MEB bounding spheres. The
    trailing `< block_size` tokens stay uncompressed in an exact sliding tail buffer.
    """

    is_compileable: bool = False

    def __init__(
        self,
        bits: float = 2.0,
        *,
        symmetric: bool = False,
        block_size: int = DEFAULT_BLOCK_SIZE,
        eps_l1_target: float = 1e-4,
        gate_mode: str = "certified",
        topk_keep_frac: float = 0.20,
        topk_blocks: Optional[int] = None,
        gqa_aligned: bool = True,
        k_scale_mode: str = "unbiased",
        use_block_mean: bool = True,
        seed: int = 155,
    ) -> None:
        if _HFCacheBase is not object:  # pragma: no cover
            try:
                super().__init__()
            except TypeError:
                pass
        b_val = round(float(bits), 2)
        if b_val not in VALID_CACHE_BITS:
            raise ValueError(f"bits must be one of {VALID_CACHE_BITS}, got {bits}")
        self.bits = b_val
        self.symmetric = bool(symmetric)
        self.block_size = int(block_size)
        self.eps_l1_target = float(eps_l1_target)
        self.gate_mode = str(gate_mode)
        self.topk_keep_frac = float(topk_keep_frac)
        self.topk_blocks = None if topk_blocks is None else int(topk_blocks)
        self.gqa_aligned = bool(gqa_aligned)
        self.k_scale_mode = str(k_scale_mode)
        self.use_block_mean = bool(use_block_mean)
        self.seed = int(seed)
        self._layers: Dict[int, _LayerCacheSlot] = {}
        self._seen_tokens: int = 0

    def _make_seq_cache(self, layer_idx: int, head_dim: int) -> MEBE8KVCache:
        cfg = MEBE8Config(
            bits=self.bits,
            symmetric=self.symmetric,
            head_dim=head_dim,
            block_size=self.block_size,
            k_scale_mode=self.k_scale_mode,
            use_block_mean=self.use_block_mean,
            eps_l1_target=self.eps_l1_target,
            gate_mode=self.gate_mode,
            topk_keep_frac=self.topk_keep_frac,
            topk_blocks=self.topk_blocks,
            gqa_aligned=self.gqa_aligned,
            seed=self.seed + int(layer_idx) * 97,
        )
        return MEBE8KVCache(config=cfg)

    def _get_or_init_layer(
        self, layer_idx: int, batch_size: int, h_kv: int, head_dim: int, meta: _TensorMeta
    ) -> _LayerCacheSlot:
        slot = self._layers.get(layer_idx)
        if slot is None:
            slot = _LayerCacheSlot(
                batch_caches=[self._make_seq_cache(layer_idx, head_dim) for _ in range(batch_size)],
                meta=meta,
                h_kv=h_kv,
                head_dim=head_dim,
            )
            self._layers[layer_idx] = slot
            return slot
        if len(slot.batch_caches) != batch_size:
            raise ValueError(
                f"Layer {layer_idx} batch size mismatch: expected {len(slot.batch_caches)}, got {batch_size}"
            )
        if slot.h_kv != h_kv or slot.head_dim != head_dim:
            raise ValueError(
                f"Layer {layer_idx} shape mismatch: expected (H_kv={slot.h_kv}, D={slot.head_dim}), "
                f"got (H_kv={h_kv}, D={head_dim})"
            )
        slot.meta = meta
        return slot

    def update(
        self,
        key_states: Any,
        value_states: Any,
        layer_idx: int,
        cache_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, Any]:
        """Append `[B, H_kv, S_new, D]` K/V states, commit full 128-token E8 blocks, and return full (K, V)."""
        del cache_kwargs
        k_np, meta = _extract_numpy(key_states)
        v_np, _ = _extract_numpy(value_states)
        if k_np.ndim != 4 or v_np.ndim != 4 or k_np.shape != v_np.shape:
            raise ValueError(
                f"Expected key_states and value_states of shape [B, H_kv, S, D], got {k_np.shape}, {v_np.shape}"
            )
        batch_size, h_kv, s_new, head_dim = k_np.shape
        slot = self._get_or_init_layer(int(layer_idx), batch_size, h_kv, head_dim, meta)

        if int(layer_idx) == 0:
            self._seen_tokens += int(s_new)

        for b in range(batch_size):
            slot.batch_caches[b].append(k_np[b], v_np[b])

        return self._decode_layer(slot)

    def _decode_layer(self, slot: _LayerCacheSlot) -> Tuple[Any, Any]:
        ks: List[np.ndarray] = []
        vs: List[np.ndarray] = []
        for cache_b in slot.batch_caches:
            kb, vb = cache_b.decode()
            ks.append(kb)
            vs.append(vb)
        k_full = np.stack(ks, axis=0)
        v_full = np.stack(vs, axis=0)
        assert slot.meta is not None
        return _restore_tensor(k_full, slot.meta), _restore_tensor(v_full, slot.meta)

    def attend(
        self,
        query_states: Any,
        layer_idx: int,
        *,
        gate: Optional[Any] = None,
        use_meb_gate: bool = True,
        gate_mode: Optional[str] = None,
        eps_l1_target: Optional[float] = None,
        topk_keep_frac: Optional[float] = None,
        topk_blocks: Optional[int] = None,
        gqa_aligned: Optional[bool] = None,
        sm_scale: Optional[float] = None,
    ) -> Tuple[Any, Dict[str, float]]:
        """Run Dual-Mode MEB-sparse attention directly over compressed blocks + tail without full materialization.

        Accepts `query_states` of shape `[B, H_q, 1, D]` or `[B, H_q, D]` and returns
        `(attn_out, meta)` matching the caller's shape, type, dtype, and device.
        """
        slot = self._layers.get(int(layer_idx))
        if slot is None:
            raise KeyError(f"Layer {layer_idx} not present in cache")
        q_np, q_meta = _extract_numpy(query_states)
        squeezed = False
        if q_np.ndim == 4 and q_np.shape[2] == 1:
            q_3d = q_np[:, :, 0, :]
            squeezed = True
        elif q_np.ndim == 3:
            q_3d = q_np
        else:
            raise ValueError(f"Expected query_states [B, H_q, 1, D] or [B, H_q, D], got {q_np.shape}")

        g_3d: Optional[np.ndarray] = None
        if gate is not None:
            g_np, _ = _extract_numpy(gate)
            g_3d = g_np[:, :, 0, :] if (g_np.ndim == 4 and g_np.shape[2] == 1) else g_np

        outs: List[np.ndarray] = []
        skip_vals: List[float] = []
        fb_vals: List[float] = []
        for b, cache_b in enumerate(slot.batch_caches):
            _, _, o_b, m_b = cache_b.attend(
                q_3d[b],
                gate=None if g_3d is None else g_3d[b],
                use_meb_gate=use_meb_gate,
                gate_mode=gate_mode,
                eps_l1_target=eps_l1_target,
                topk_keep_frac=topk_keep_frac,
                topk_blocks=topk_blocks,
                gqa_aligned=gqa_aligned,
                sm_scale=sm_scale,
            )
            outs.append(o_b)
            skip_vals.append(float(m_b["blocks_skipped_pct"]))
            fb_vals.append(float(m_b["dense_fallback_heads_pct"]))

        out_arr = np.stack(outs, axis=0)
        if squeezed:
            out_arr = out_arr[:, :, None, :]
        summary = {
            "blocks_skipped_pct": float(np.mean(skip_vals)) if skip_vals else 0.0,
            "dense_fallback_heads_pct": float(np.mean(fb_vals)) if fb_vals else 0.0,
        }
        return _restore_tensor(out_arr, q_meta), summary

    def get_seq_length(self, layer_idx: int = 0) -> int:
        slot = self._layers.get(int(layer_idx))
        if slot is None or not slot.batch_caches:
            return 0
        return slot.batch_caches[0].seq_len

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def get_max_length(self) -> Optional[int]:
        return None

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        del new_seq_length
        return self.get_seq_length(layer_idx)

    def num_compressed_blocks(self, layer_idx: int = 0) -> int:
        slot = self._layers.get(int(layer_idx))
        if slot is None or not slot.batch_caches:
            return 0
        return slot.batch_caches[0].num_compressed_blocks

    def tail_length(self, layer_idx: int = 0) -> int:
        slot = self._layers.get(int(layer_idx))
        if slot is None or not slot.batch_caches:
            return 0
        return slot.batch_caches[0].tail_len

    def memory_bytes(self) -> int:
        """Total wire byte footprint across all layers and batch items."""
        return sum(
            cache_b.memory_bytes()
            for slot in self._layers.values()
            for cache_b in slot.batch_caches
        )

    def compression_ratio(self) -> float:
        """Aggregate compression ratio versus BF16/FP16 across all populated layers."""
        bf16_bytes = 0
        for slot in self._layers.values():
            for cache_b in slot.batch_caches:
                bf16_bytes += slot.h_kv * cache_b.seq_len * slot.head_dim * 4
        if bf16_bytes == 0:
            return 1.0
        return float(bf16_bytes) / float(max(self.memory_bytes(), 1))

    def crop(self, max_length: int) -> None:
        """Truncate all layers to at most `max_length` tokens."""
        target = max(0, int(max_length))
        for layer_idx, slot in self._layers.items():
            for b, cache_b in enumerate(slot.batch_caches):
                if cache_b.seq_len <= target:
                    continue
                if target == 0:
                    cache_b.reset()
                    continue
                k_full, v_full = cache_b.decode()
                new_cache = self._make_seq_cache(layer_idx, slot.head_dim)
                new_cache.append(k_full[:, :target, :], v_full[:, :target, :])
                slot.batch_caches[b] = new_cache
        self._seen_tokens = min(self._seen_tokens, target)

    def reorder_cache(self, beam_idx: Sequence[int] | Any) -> None:
        """Reorder batch dimension for beam search."""
        idx_arr, _ = _extract_numpy(beam_idx)
        indices = [int(i) for i in idx_arr.reshape(-1)]
        self.batch_select_indices(indices)

    def batch_select_indices(self, indices: Sequence[int] | Any) -> None:
        idx_arr, _ = _extract_numpy(indices)
        idx_list = [int(i) for i in idx_arr.reshape(-1)]
        for slot in self._layers.values():
            slot.batch_caches = [slot.batch_caches[i] for i in idx_list]

    def batch_repeat_interleave(self, repeats: int) -> None:
        rep = int(repeats)
        for layer_idx, slot in self._layers.items():
            expanded: List[MEBE8KVCache] = []
            for cache_b in slot.batch_caches:
                k_full, v_full = cache_b.decode() if cache_b.seq_len > 0 else (None, None)
                for _ in range(rep):
                    dup = self._make_seq_cache(layer_idx, slot.head_dim)
                    if k_full is not None and v_full is not None:
                        dup.append(k_full, v_full)
                    expanded.append(dup)
            slot.batch_caches = expanded

    def __len__(self) -> int:
        return len(self._layers)

    def __getitem__(self, layer_idx: int) -> Tuple[Any, Any]:
        slot = self._layers.get(int(layer_idx))
        if slot is None:
            raise KeyError(f"Layer {layer_idx} not found in MEBE8DynamicCache")
        return self._decode_layer(slot)
