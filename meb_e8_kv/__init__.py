"""MEB-E8-KV: Data-free full-rank 8D E8 lattice KV-cache compression with certified MEB block skipping."""

from __future__ import annotations

from .api import CompressedKVCache, attention_decode, compress
from .codec import (
    MEBE8Codec,
    MEBE8Config,
    MEBE8KVCache,
    certified_meb_attention,
    decode_kv_block,
    encode_kv_block,
    meb_mean_topk_attention,
    select_meb_mean_topk_blocks,
)
from .cuda_backend import MEBE8CudaRunner, detect_cuda_arch
from .hf_cache import MEBE8DynamicCache

__version__ = "1.1.0"

__all__ = [
    "__version__",
    "compress",
    "attention_decode",
    "CompressedKVCache",
    "MEBE8Config",
    "MEBE8Codec",
    "MEBE8KVCache",
    "MEBE8DynamicCache",
    "MEBE8CudaRunner",
    "detect_cuda_arch",
    "encode_kv_block",
    "decode_kv_block",
    "certified_meb_attention",
    "meb_mean_topk_attention",
    "select_meb_mean_topk_blocks",
]
