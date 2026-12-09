"""MEB-E8-KV core codec: orthogonal FWHT, O(8) Conway-Sloane E8 lattice, unbiased radial key scaling, and certified Badoiu-Clarkson MEB attention.

Pure Python + NumPy with optional PyTorch acceleration. Completely standalone and data-free.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:  # pragma: no cover
    import torch as _torch  # type: ignore
except Exception:  # pragma: no cover
    _torch = None


# =============================================================================
# 1. CONSTANTS, E8 LATTICE GEOMETRY & UNIVERSAL ZERO-CALIBRATION SCALES
# =============================================================================

DEFAULT_BLOCK_SIZE: int = 128
DEFAULT_HEAD_DIM: int = 256

# Exact Conway-Sloane normalized second moments G(Lambda)
G_Z1: float = 1.0 / 12.0
G_E8: float = 0.0716821
G_SPHERE_INF: float = 1.0 / (2.0 * math.pi * math.e)

# Universal zero-calibration Gaussian N(0, I_8) E8-WarpShell scales s*(R)
# calibrated so empirical packed (Huffman_shell + ceil(log2(N_m))) / 8 == R.
UNIVERSAL_E8_SCALE_BY_RATE: Dict[float, float] = {
    1.00: 0.36500,
    1.25: 0.48200,
    1.50: 0.59448,
    1.75: 0.72240,
    2.00: 0.88040,
    2.25: 1.06406,
    2.50: 1.27547,
    2.75: 1.52500,
    3.00: 1.81658,
    3.50: 2.59441,
}

# Exact Gaussian N(0, 1) Lloyd-Max centroids (Max 1960 / TurboQuant reference)
LLOYD_MAX_LEVELS: Dict[int, np.ndarray] = {
    1: np.array([-0.79788456, 0.79788456], dtype=np.float32),
    2: np.array([-1.5104176, -0.45278004, 0.45278004, 1.5104176], dtype=np.float32),
    3: np.array(
        [
            -2.1519456,
            -1.3439093,
            -0.7560053,
            -0.2450942,
            0.2450942,
            0.7560053,
            1.3439093,
            2.1519456,
        ],
        dtype=np.float32,
    ),
    4: np.array(
        [
            -2.732592,
            -2.069017,
            -1.618048,
            -1.256157,
            -0.942336,
            -0.656757,
            -0.388044,
            -0.128395,
            0.128395,
            0.388044,
            0.656757,
            0.942336,
            1.256157,
            1.618048,
            2.069017,
            2.732592,
        ],
        dtype=np.float32,
    ),
}

# Canonical bitrate tier presets: (k_bits, v_bits, qjl_k, k_scale_mode)
TIER_PRESETS: Dict[str, Tuple[float, float, bool, str]] = {
    "1.5b": (1.25, 1.75, False, "unbiased"),
    "2.0b": (1.50, 2.50, False, "unbiased"),
    "2.0b-sym": (2.00, 2.00, False, "unbiased"),
    "2.0b-qjl": (1.50, 1.50, True, "mmse"),
    "2.5b": (2.00, 3.00, False, "unbiased"),
    "3.0b": (2.50, 3.50, False, "unbiased"),
}

_TIER_ALIASES: Dict[str, str] = {
    "meb_e8_1p5b": "1.5b",
    "meb_e8_2p0b": "2.0b",
    "meb_e8_2p0b_sym": "2.0b-sym",
    "meb_e8_2p0b_qjl": "2.0b-qjl",
    "meb_e8_2p5b": "2.5b",
    "meb_e8_3p0b": "3.0b",
}


# =============================================================================
# 2. NUMERIC PRIMITIVES, FWHT & CONWAY-SLOANE E8 LATTICE
# =============================================================================

def next_valid_fwht_dim(d: int) -> int:
    """Return smallest power-of-2 dimension >= max(8, d) (divisible by 8 for E8)."""
    di = int(d)
    if di <= 0:
        raise ValueError(f"head_dim must be positive, got {d}")
    if di <= 8:
        return 8
    return 1 << (di - 1).bit_length()


def softmax_f64(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable FP64 softmax."""
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def sigmoid_f32(x: np.ndarray) -> np.ndarray:
    """Clipped FP32 sigmoid for gated attention outputs."""
    x64 = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-x64))).astype(np.float32)


def sqnr_db(ref: np.ndarray, est: np.ndarray) -> float:
    """Signal-to-quantization-noise ratio in dB."""
    ref64 = np.asarray(ref, dtype=np.float64)
    err64 = ref64 - np.asarray(est, dtype=np.float64)
    sig = float(np.sum(ref64 * ref64))
    nse = float(np.sum(err64 * err64))
    if nse <= 1e-30:
        return 120.0
    if sig <= 1e-30:
        return 0.0
    return 10.0 * math.log10(sig / nse)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two arrays flattened to 1D."""
    a64 = np.asarray(a, dtype=np.float64).reshape(-1)
    b64 = np.asarray(b, dtype=np.float64).reshape(-1)
    den = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    return float(np.dot(a64, b64) / max(den, 1e-30))


def fp16_round_up(x: np.ndarray | float) -> np.ndarray:
    """Exact CPU equivalent of IEEE-754 round-toward-+inf FP16 (__float2half_ru)."""
    x32 = np.asarray(x, dtype=np.float32)
    h = x32.astype(np.float16)
    need_up = h.astype(np.float32) < x32
    if np.any(need_up):
        h = np.where(need_up, np.nextafter(h, np.float16(np.inf)), h)
    return h


def quantize_int_signed_sym(v: np.ndarray, qmax: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row symmetric signed quantization with FP16 scale -> (q_int, scale_f16, deq_f32)."""
    v64 = np.asarray(v, dtype=np.float64)
    mx = np.maximum(np.max(np.abs(v64), axis=-1, keepdims=True), 1e-7)
    sc_f16 = np.maximum((mx / float(qmax)).astype(np.float16), np.float16(1e-4))
    sc_f64 = sc_f16.astype(np.float64)
    q = np.clip(np.rint(v64 / sc_f64), -qmax, qmax).astype(np.int8)
    deq = (q.astype(np.float32) * sc_f16.astype(np.float32))
    return q, sc_f16[..., 0], deq


def fwht_block(x: np.ndarray, block_size: int = DEFAULT_HEAD_DIM) -> np.ndarray:
    """Normalized orthogonal Sylvester Walsh-Hadamard transform along the last axis."""
    orig_shape = x.shape
    k = orig_shape[-1]
    if k % block_size != 0 or block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"Last dim {k} must be divisible by power-of-2 block_size={block_size}")
    y = np.asarray(x, dtype=np.float64).reshape(-1, block_size).copy()
    h = 1
    while h < block_size:
        y = y.reshape(-1, block_size // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = np.stack([a + b, a - b], axis=2).reshape(-1, block_size)
        h <<= 1
    return (y * (1.0 / math.sqrt(block_size))).reshape(orig_shape)


def _fwht_torch(x: Any, block_size: int) -> Any:  # pragma: no cover
    orig = x.shape
    y = x.reshape(-1, block_size).to(_torch.float32)
    h = 1
    while h < block_size:
        y = y.reshape(-1, block_size // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = _torch.stack((a + b, a - b), dim=2).reshape(-1, block_size)
        h <<= 1
    return (y * (1.0 / math.sqrt(block_size))).reshape(orig)


def sigma3(m: int) -> int:
    """Sum of cubes of positive divisors of m (Jacobi theta E8 shell coefficient)."""
    return sum(d * d * d for d in range(1, m + 1) if m % d == 0)


def e8_shell_size(m: int) -> int:
    """Exact number of E8 lattice vectors with squared norm ||v||^2 = 2*m."""
    return 1 if m == 0 else 240 * sigma3(m)


_E8_SHELL_BITS_CACHE: Dict[int, int] = {0: 0}
_E8_SHELL_LOG2_CACHE: Dict[int, float] = {0: 0.0}


def e8_shell_payload_bits(m: int) -> int:
    """Fixed-width intra-shell bit length ceil(log2(N_m)) for E8 shell m."""
    mi = int(m)
    if mi not in _E8_SHELL_BITS_CACHE:
        sz = e8_shell_size(mi)
        _E8_SHELL_BITS_CACHE[mi] = 0 if sz <= 1 else int(math.ceil(math.log2(sz)))
        _E8_SHELL_LOG2_CACHE[mi] = 0.0 if sz <= 1 else math.log2(sz)
    return _E8_SHELL_BITS_CACHE[mi]


def e8_shell_log2_size(m: int) -> float:
    """Exact log2(N_m) for E8 shell m."""
    mi = int(m)
    if mi not in _E8_SHELL_LOG2_CACHE:
        e8_shell_payload_bits(mi)
    return _E8_SHELL_LOG2_CACHE[mi]


def resolve_universal_e8_scale(target_bits: float) -> float:
    """Interpolate universal N(0, I_8) E8 lattice scale s*(R) for rate R in [1.0, 3.5]."""
    r = float(target_bits)
    if r in UNIVERSAL_E8_SCALE_BY_RATE:
        return UNIVERSAL_E8_SCALE_BY_RATE[r]
    ks = sorted(UNIVERSAL_E8_SCALE_BY_RATE.keys())
    vs = [UNIVERSAL_E8_SCALE_BY_RATE[k] for k in ks]
    return float(np.interp(r, ks, vs))


def huffman_avg_bits(counts: Mapping[int, int]) -> Tuple[float, Dict[int, int]]:
    """Compute exact optimal Huffman code lengths and average bits/symbol."""
    total = sum(counts.values())
    if total <= 0:
        return 0.0, {}
    items = [(c, sym) for sym, c in counts.items() if c > 0]
    if len(items) == 1:
        return 0.0, {int(items[0][1]): 0}
    heap: List[Tuple[int, int, Any]] = []
    uid = 0
    for c, sym in items:
        heapq.heappush(heap, (c, uid, sym))
        uid += 1
    while len(heap) > 1:
        c1, _, n1 = heapq.heappop(heap)
        c2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (c1 + c2, uid, (n1, n2)))
        uid += 1
    lengths: Dict[int, int] = {}

    def _walk(node: Any, depth: int) -> None:
        if isinstance(node, tuple):
            _walk(node[0], depth + 1)
            _walk(node[1], depth + 1)
        else:
            lengths[int(node)] = depth

    _walk(heap[0][2], 0)
    avg = sum(counts[s] * lengths[s] for s in lengths) / float(total)
    return avg, lengths


def nearest_d8(x: np.ndarray) -> np.ndarray:
    """Exact Conway-Sloane O(8) nearest-point quantizer in D8 (integer even sum)."""
    f = np.rint(x)
    odd = (np.sum(f, axis=-1).astype(np.int64) & 1) != 0
    if np.any(odd):
        xo = x[odd]
        fo = f[odd]
        delta = xo - fo
        k = np.argmax(np.abs(delta), axis=-1)
        idx = np.arange(fo.shape[0])
        fo[idx, k] += np.where(delta[idx, k] >= 0.0, 1.0, -1.0)
        f[odd] = fo
    return f


def nearest_e8(x: np.ndarray) -> np.ndarray:
    """Exact Conway-Sloane O(8) nearest-point quantizer in E8 = D8 U (D8 + 0.5*1)."""
    y0 = nearest_d8(x)
    y1 = nearest_d8(x - 0.5) + 0.5
    d0 = np.sum((x - y0) ** 2, axis=-1)
    d1 = np.sum((x - y1) ** 2, axis=-1)
    return np.where((d0 <= d1)[..., None], y0, y1)


def _nearest_e8_torch(x: Any) -> Any:  # pragma: no cover
    def _nd8(z: Any) -> Any:
        f = _torch.round(z)
        odd = (f.sum(dim=-1).to(_torch.int64) & 1) != 0
        if odd.any():
            zo = z[odd]
            fo = f[odd]
            delta = zo - fo
            k = delta.abs().argmax(dim=-1)
            ar = _torch.arange(fo.shape[0], device=fo.device)
            fo[ar, k] += _torch.where(delta[ar, k] >= 0.0, 1.0, -1.0)
            f[odd] = fo
        return f

    y0 = _nd8(x)
    y1 = _nd8(x - 0.5) + 0.5
    d0 = ((x - y0) ** 2).sum(dim=-1)
    d1 = ((x - y1) ** 2).sum(dim=-1)
    return _torch.where((d0 <= d1).unsqueeze(-1), y0, y1)


def is_valid_e8(q: np.ndarray, tol: float = 1e-7) -> bool:
    """Return True iff every 8D vector along the last axis belongs to E8."""
    q2 = np.rint(2.0 * q).astype(np.int64)
    if float(np.max(np.abs(2.0 * q - q2))) > tol:
        return False
    par0 = q2[..., 0:1] & 1
    same_par = np.all((q2 & 1) == par0, axis=-1)
    div4 = (np.sum(q2, axis=-1) % 4) == 0
    return bool(np.all(same_par & div4))


@dataclass(frozen=True)
class E8LeaderClass:
    shell_m: int
    leader_2v: Tuple[int, ...]
    is_half: bool
    n_perms: int
    n_signs: int
    total_pts: int
    shell_offset: int


_FACTORIALS: Tuple[int, ...] = tuple(math.factorial(i) for i in range(9))


def _multiset_perm_count(counts: Dict[int, int], length: int) -> int:
    den = 1
    for c in counts.values():
        den *= _FACTORIALS[c]
    return _FACTORIALS[length] // den


def _rank_multiset_perm(seq: Tuple[int, ...]) -> int:
    counts = Counter(seq)
    n = len(seq)
    rank = 0
    for i, val in enumerate(seq):
        rem = n - 1 - i
        for cand in sorted(counts.keys()):
            if cand >= val:
                break
            if counts[cand] > 0:
                counts[cand] -= 1
                rank += _multiset_perm_count(counts, rem)
                counts[cand] += 1
        counts[val] -= 1
        if counts[val] == 0:
            del counts[val]
    return rank


def _unrank_multiset_perm(sorted_leader: Tuple[int, ...], rank: int) -> Tuple[int, ...]:
    counts = Counter(sorted_leader)
    n = len(sorted_leader)
    out: List[int] = []
    rem_rank = int(rank)
    for i in range(n):
        rem = n - 1 - i
        for cand in sorted(counts.keys()):
            if counts[cand] <= 0:
                continue
            counts[cand] -= 1
            block = _multiset_perm_count(counts, rem)
            if rem_rank < block:
                out.append(cand)
                if counts[cand] == 0:
                    del counts[cand]
                break
            rem_rank -= block
            counts[cand] += 1
    return tuple(out)


class E8LeaderCatalog:
    """Exact Conway-Sloane E8 leader catalog for shells m = 0..max_m with bijective pack/unpack."""

    def __init__(self, max_m: int = 8) -> None:
        self.max_m = int(max_m)
        self.shells: Dict[int, List[E8LeaderClass]] = {}
        self.leader_lookup: Dict[Tuple[int, ...], E8LeaderClass] = {}
        self.d8_subshell_sizes: Dict[int, int] = {}
        self.h8_subshell_sizes: Dict[int, int] = {}
        self._build()

    def _build(self) -> None:
        for m in range(self.max_m + 1):
            sq8 = 8 * m
            raw_leaders: List[Tuple[Tuple[int, ...], bool]] = []

            def _gen_d8(idx: int, rem: int, max_v: int, cur: List[int]) -> None:
                if idx == 8:
                    if rem == 0 and (sum(cur) % 4 == 0):
                        raw_leaders.append((tuple(cur), False))
                    return
                hi = min(max_v, int(math.isqrt(rem)))
                if hi % 2 == 1:
                    hi -= 1
                for v in range(hi, -1, -2):
                    _gen_d8(idx + 1, rem - v * v, v, cur + [v])

            hi0 = int(math.isqrt(sq8))
            if hi0 % 2 == 1:
                hi0 -= 1
            _gen_d8(0, sq8, hi0, [])

            if sq8 >= 8:
                def _gen_h8(idx: int, rem: int, max_v: int, cur: List[int]) -> None:
                    if idx == 8:
                        if rem == 0:
                            raw_leaders.append((tuple(cur), True))
                        return
                    min_rem = 8 - idx - 1
                    if rem < min_rem + 1:
                        return
                    hi = min(max_v, int(math.isqrt(rem - min_rem)))
                    if hi % 2 == 0:
                        hi -= 1
                    for v in range(hi, 0, -2):
                        _gen_h8(idx + 1, rem - v * v, v, cur + [v])

                hi_h = int(math.isqrt(sq8 - 7))
                if hi_h % 2 == 0:
                    hi_h -= 1
                _gen_h8(0, sq8, hi_h, [])

            classes: List[E8LeaderClass] = []
            offset = 0
            d8_tot = 0
            h8_tot = 0
            for ldr, is_h in sorted(raw_leaders, key=lambda t: (t[1], t[0])):
                n_perms = _multiset_perm_count(Counter(ldr), 8)
                n_signs = 128 if is_h else (1 << sum(1 for x in ldr if x > 0))
                tot = n_perms * n_signs
                cls = E8LeaderClass(
                    shell_m=m,
                    leader_2v=ldr,
                    is_half=is_h,
                    n_perms=n_perms,
                    n_signs=n_signs,
                    total_pts=tot,
                    shell_offset=offset,
                )
                classes.append(cls)
                self.leader_lookup[ldr] = cls
                offset += tot
                if is_h:
                    h8_tot += tot
                else:
                    d8_tot += tot

            expected = e8_shell_size(m)
            if offset != expected:
                raise RuntimeError(f"E8 shell m={m} count mismatch: got {offset}, expected {expected}")
            self.shells[m] = classes
            self.d8_subshell_sizes[m] = d8_tot
            self.h8_subshell_sizes[m] = h8_tot

    def pack_point(self, v: np.ndarray) -> Tuple[int, int]:
        """Bijectively pack single E8 vector v (shape [8]) into (shell_m, intra_shell_idx)."""
        v2 = np.rint(2.0 * v).astype(np.int64)
        m = int(np.sum(v2 * v2)) // 8
        abs_v2 = tuple(int(abs(x)) for x in v2)
        ldr_key = tuple(sorted(abs_v2, reverse=True))
        cls = self.leader_lookup[ldr_key]
        p_rank = _rank_multiset_perm(abs_v2)
        sign_mask = 0
        if cls.is_half:
            for i in range(7):
                if v2[i] < 0:
                    sign_mask |= 1 << i
        else:
            bit = 0
            for i in range(8):
                if abs_v2[i] > 0:
                    if v2[i] < 0:
                        sign_mask |= 1 << bit
                    bit += 1
        intra_idx = cls.shell_offset + p_rank * cls.n_signs + sign_mask
        return m, intra_idx

    def unpack_point(self, shell_m: int, intra_shell_idx: int) -> np.ndarray:
        """Exact inverse of pack_point -> float64 E8 vector of shape [8]."""
        classes = self.shells[shell_m]
        chosen: Optional[E8LeaderClass] = None
        for cls in classes:
            if cls.shell_offset <= intra_shell_idx < cls.shell_offset + cls.total_pts:
                chosen = cls
                break
        if chosen is None:
            raise ValueError(f"Index {intra_shell_idx} out of range for E8 shell m={shell_m}")
        rem = intra_shell_idx - chosen.shell_offset
        p_rank, sign_mask = divmod(rem, chosen.n_signs)
        abs_v2 = _unrank_multiset_perm(chosen.leader_2v, p_rank)
        v2 = np.empty(8, dtype=np.int64)
        if chosen.is_half:
            s7 = 0
            for i in range(7):
                val = -abs_v2[i] if ((sign_mask >> i) & 1) else abs_v2[i]
                v2[i] = val
                s7 += val
            v2[7] = abs_v2[7] if ((s7 + abs_v2[7]) % 4 == 0) else -abs_v2[7]
        else:
            bit = 0
            for i in range(8):
                if abs_v2[i] == 0:
                    v2[i] = 0
                else:
                    v2[i] = -abs_v2[i] if ((sign_mask >> bit) & 1) else abs_v2[i]
                    bit += 1
        return v2.astype(np.float64) * 0.5


_E8_CATALOG_CACHE: Optional[E8LeaderCatalog] = None


def get_e8_catalog(max_m: int = 8) -> E8LeaderCatalog:
    global _E8_CATALOG_CACHE
    if _E8_CATALOG_CACHE is None or _E8_CATALOG_CACHE.max_m < max_m:
        _E8_CATALOG_CACHE = E8LeaderCatalog(max_m=max_m)
    return _E8_CATALOG_CACHE


def measure_e8_shell_rate(q_lat_8d: np.ndarray) -> Dict[str, float]:
    """Compute empirical E8 shell entropy and Huffman+leader packed bits/scalar."""
    v2 = np.rint(2.0 * q_lat_8d).astype(np.int64)
    m_arr = (np.sum(v2 * v2, axis=-1) // 8).astype(np.int64)
    vals_m, cnts_m = np.unique(m_arr, return_counts=True)
    n_tot = float(max(m_arr.size, 1))

    ent_8 = 0.0
    pay_8 = 0.0
    counts_dict: Dict[int, int] = {}
    for mv, c in zip(vals_m, cnts_m):
        mi = int(mv)
        ci = int(c)
        counts_dict[mi] = ci
        pm = float(ci) / n_tot
        ent_8 += pm * (-math.log2(pm) + e8_shell_log2_size(mi))
        pay_8 += float(ci) * float(e8_shell_payload_bits(mi))

    hdr_8, _ = huffman_avg_bits(counts_dict)
    packed_b = (hdr_8 + pay_8 / n_tot) / 8.0
    ent_b = ent_8 / 8.0
    return {
        "entropy_b_elem": round(ent_b, 4),
        "packed_b_elem": round(packed_b, 4),
        "max_shell_m": int(vals_m.max()) if vals_m.size else 0,
        "zero_shell_pct": round(100.0 * float(np.mean(m_arr == 0)), 2),
    }


def badoiu_clarkson_meb_8step(vecs: np.ndarray) -> np.ndarray:
    """Vectorized 8-step Badoiu-Clarkson core-set MEB center over vecs [n_blocks, Lb, D]."""
    nb = vecs.shape[0]
    ar = np.arange(nb)
    x64 = np.asarray(vecs, dtype=np.float64)
    c = np.mean(x64, axis=1)
    x2 = np.sum(x64 * x64, axis=2)
    for step in range(1, 9):
        c2 = np.sum(c * c, axis=1, keepdims=True)
        d2 = x2 - 2.0 * np.matmul(x64, c[:, :, None]).squeeze(-1) + c2
        far = np.argmax(d2, axis=1)
        c = c + (x64[ar, far] - c) / float(step + 1)
    return c.astype(np.float32)


# =============================================================================
# 3. CONFIGURATION
# =============================================================================

@dataclass(frozen=True)
class MEBE8Config:
    """Configuration for MEB-E8-KV compression and certified MEB attention."""

    bits: float = 2.0
    k_bits: Optional[float] = None
    v_bits: Optional[float] = None
    symmetric: bool = False
    head_dim: int = DEFAULT_HEAD_DIM
    block_size: int = DEFAULT_BLOCK_SIZE
    k_scale_mode: str = "unbiased"
    qjl_k: bool = False
    use_block_mean: bool = True
    eps_l1_target: float = 1e-4
    dense_fallback_frac: float = 0.85
    gate_mode: str = "certified"
    topk_keep_frac: float = 0.20
    topk_blocks: Optional[int] = None
    gqa_aligned: bool = True
    seed: int = 155
    use_torch_gpu: bool = False

    def __post_init__(self) -> None:
        if self.head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {self.head_dim}")
        if self.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {self.block_size}")
        if self.k_scale_mode not in ("unbiased", "norm", "mmse"):
            raise ValueError(f"Unsupported k_scale_mode={self.k_scale_mode!r}")
        if self.gate_mode not in ("certified", "meb_mean_topk"):
            raise ValueError(f"Unsupported gate_mode={self.gate_mode!r}; expected 'certified' or 'meb_mean_topk'")
        if not (0.0 < float(self.topk_keep_frac) <= 1.0):
            raise ValueError(f"topk_keep_frac must be in (0, 1], got {self.topk_keep_frac}")
        if self.topk_blocks is not None and int(self.topk_blocks) <= 0:
            raise ValueError(f"topk_blocks must be positive, got {self.topk_blocks}")

    @classmethod
    def from_tier(cls, tier: str, **overrides: Any) -> "MEBE8Config":
        key = _TIER_ALIASES.get(tier.lower(), tier.lower())
        if key not in TIER_PRESETS:
            raise ValueError(f"Unknown tier {tier!r}; valid tiers={sorted(TIER_PRESETS.keys())}")
        kb, vb, qjl, smode = TIER_PRESETS[key]
        avg_b = 0.5 * (kb + (1.0 if qjl else 0.0) + vb)
        params: Dict[str, Any] = {
            "bits": avg_b,
            "k_bits": kb,
            "v_bits": vb,
            "symmetric": (kb == vb and not qjl),
            "qjl_k": qjl,
            "k_scale_mode": smode,
        }
        params.update(overrides)
        return cls(**params)

    @property
    def padded_dim(self) -> int:
        return next_valid_fwht_dim(self.head_dim)

    @property
    def resolved_k_bits(self) -> float:
        if self.k_bits is not None:
            return float(self.k_bits)
        if self.symmetric:
            return float(self.bits)
        key = f"{float(self.bits):.1f}b"
        if key in TIER_PRESETS:
            return TIER_PRESETS[key][0]
        return max(1.0, float(self.bits) - 0.5)

    @property
    def resolved_v_bits(self) -> float:
        if self.v_bits is not None:
            return float(self.v_bits)
        if self.symmetric:
            return float(self.bits)
        key = f"{float(self.bits):.1f}b"
        if key in TIER_PRESETS:
            return TIER_PRESETS[key][1]
        return min(3.5, float(self.bits) + 0.5)

    @property
    def k_payload_bits(self) -> float:
        return self.resolved_k_bits + (1.0 if self.qjl_k else 0.0)

    @property
    def v_payload_bits(self) -> float:
        return self.resolved_v_bits

    @property
    def avg_payload_bits(self) -> float:
        return 0.5 * (self.k_payload_bits + self.v_payload_bits)

    def block_meta_bytes_per_head(self) -> int:
        """Exact wire metadata bytes per KV head per block_size tokens."""
        d = self.padded_dim
        if self.use_block_mean:
            # mu_K (INT8 d + 2B FP16) + delta_bc (INT4 d/2 + 2B FP16) + mu_V (INT8 d + 2B FP16) + 10B radii/hdr
            return (d + 2) + (d // 2 + 2) + (d + 2) + 10
        # c_meb (INT8 d + 2B FP16) + 10B radii/hdr
        return (d + 2) + 10

    def payload_bytes_per_token(self, h_kv: int = 2) -> float:
        d = float(self.padded_dim)
        return float(h_kv) * d * (self.k_payload_bits + self.v_payload_bits) / 8.0

    def meta_bytes_per_token(self, h_kv: int = 2) -> float:
        tok_scales = float(h_kv) * 4.0  # FP16 K scale + FP16 V scale
        qjl_norm = float(h_kv) * 2.0 if self.qjl_k else 0.0
        blk_meta = float(h_kv * self.block_meta_bytes_per_head()) / float(self.block_size)
        return tok_scales + qjl_norm + blk_meta

    def total_bytes_per_token(self, h_kv: int = 2) -> float:
        return self.payload_bytes_per_token(h_kv) + self.meta_bytes_per_token(h_kv)

    def all_in_bits_per_scalar(self, h_kv: int = 2) -> float:
        scalars = float(h_kv * 2 * self.head_dim)
        return (self.total_bytes_per_token(h_kv) * 8.0) / scalars


# =============================================================================
# 4. MEBE8Codec: DATA-FREE FULL-RANK E8 + DUAL-MODE MEB ENGINE
# =============================================================================

def select_meb_mean_topk_blocks(
    q_rot: np.ndarray,
    mu_k_rot: np.ndarray,
    *,
    keep_frac: float = 0.20,
    topk_blocks: Optional[int] = None,
    gqa_aligned: bool = True,
    pin_sink: bool = True,
    pin_tail: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mode-B zero-extra-byte budgeted Top-K block selector using existing block means `mu_K`.

    Ranks unpinned blocks by `score = <q_rot, mu_K>` (reusing the exact v1.0 400 B header
    with zero additional metadata bytes) while unconditionally pinning sink block `0` and
    tail block `n_blocks - 1`. When `gqa_aligned=True`, query heads sharing a KV head select
    a single common active block set via shift-invariant group max scoring so KV block loads
    stay coalesced across the GQA group.

    Args:
        q_rot: Scaled rotated queries of shape `[H_q, D]`.
        mu_k_rot: Rotated quantized block key means of shape `[H_kv, n_blocks, D]`.
        keep_frac: Fraction of blocks to retain in `(0, 1]` when `topk_blocks` is None
            (e.g., `0.20` keeps ~20% of blocks -> ~80% skip).
        topk_blocks: Explicit total block budget (including pinned sink and tail blocks).
        gqa_aligned: Share one active block subset per KV head across its GQA query group.
        pin_sink: Always retain block `0` (attention sink protection).
        pin_tail: Always retain block `n_blocks - 1` (local tail protection).

    Returns:
        `(active_mask, scores)` where `active_mask` is `bool[H_q, n_blocks]` and `scores`
        is `float64[H_q, n_blocks]` containing exact `<q_rot[hq], mu_k_rot[hkv, b]>`.
    """
    q_arr = np.asarray(q_rot, dtype=np.float64)
    mu_arr = np.asarray(mu_k_rot, dtype=np.float64)
    if q_arr.ndim != 2:
        raise ValueError(f"Expected q_rot of shape [H_q, D], got {q_arr.shape}")
    if mu_arr.ndim != 3:
        raise ValueError(f"Expected mu_k_rot of shape [H_kv, n_blocks, D], got {mu_arr.shape}")
    h_q, d_q = q_arr.shape
    h_kv, n_blocks, d_mu = mu_arr.shape
    if d_q != d_mu:
        raise ValueError(f"Dimension mismatch: q_rot has D={d_q}, mu_k_rot has D={d_mu}")
    if h_kv <= 0 or h_q % h_kv != 0:
        raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")

    if n_blocks == 0:
        return np.zeros((h_q, 0), dtype=np.bool_), np.zeros((h_q, 0), dtype=np.float64)

    gqa_ratio = h_q // h_kv
    scores = np.empty((h_q, n_blocks), dtype=np.float64)
    for hq in range(h_q):
        hkv = hq // gqa_ratio
        scores[hq] = mu_arr[hkv] @ q_arr[hq]

    pinned_set: set[int] = set()
    if pin_sink and n_blocks >= 1:
        pinned_set.add(0)
    if pin_tail and n_blocks >= 2:
        pinned_set.add(n_blocks - 1)
    pinned = sorted(pinned_set)

    if topk_blocks is not None:
        tb = int(topk_blocks)
        if tb <= 0:
            raise ValueError(f"topk_blocks must be positive, got {topk_blocks}")
        k_keep = min(n_blocks, max(len(pinned), tb))
    else:
        kf = float(keep_frac)
        if not (0.0 < kf <= 1.0):
            raise ValueError(f"keep_frac must be in (0, 1], got {keep_frac}")
        k_keep = min(n_blocks, max(len(pinned), int(round(kf * float(n_blocks)))))

    unpinned = [b for b in range(n_blocks) if b not in pinned_set]
    need_extra = max(0, k_keep - len(pinned))

    active_mask = np.zeros((h_q, n_blocks), dtype=np.bool_)
    if need_extra >= len(unpinned):
        active_mask[:, :] = True
        return active_mask, scores

    if gqa_aligned:
        for hkv in range(h_kv):
            h0, h1 = hkv * gqa_ratio, (hkv + 1) * gqa_ratio
            grp = scores[h0:h1]
            # Shift-invariant per-head centering matches softmax shift invariance
            # while preserving sharp retrieval spikes in any single GQA head.
            grp_centered = grp - np.mean(grp, axis=1, keepdims=True)
            grp_score = np.max(grp_centered, axis=0)
            ranked = sorted(unpinned, key=lambda b: (-float(grp_score[b]), b))
            chosen = pinned + ranked[:need_extra]
            active_mask[h0:h1, chosen] = True
    else:
        for hq in range(h_q):
            sc = scores[hq]
            ranked = sorted(unpinned, key=lambda b: (-float(sc[b]), b))
            chosen = pinned + ranked[:need_extra]
            active_mask[hq, chosen] = True

    return active_mask, scores

class MEBE8Codec:
    """Data-free full-rank MEB-E8-KV codec supporting arbitrary H_kv, H_q, and head_dim."""

    def __init__(self, config: Optional[MEBE8Config] = None, **kwargs: Any) -> None:
        if config is None:
            config = MEBE8Config(**kwargs)
        elif kwargs:
            raise ValueError("Pass either config or keyword arguments, not both")
        self.config = config
        self.head_dim = int(config.head_dim)
        self.d = int(config.padded_dim)
        self.block_size = int(config.block_size)
        self.seed = int(config.seed)
        self.use_torch_gpu = bool(
            config.use_torch_gpu and (_torch is not None) and _torch.cuda.is_available()
        )

        # Deterministic zero-byte Rademacher sign masks
        rng = np.random.default_rng(self.seed + 15501)
        self.k_s1 = rng.choice([-1.0, 1.0], size=self.d).astype(np.float64)
        self.k_s2 = rng.choice([-1.0, 1.0], size=self.d).astype(np.float64)
        self.v_s1 = rng.choice([-1.0, 1.0], size=self.d).astype(np.float64)
        self.v_s2 = rng.choice([-1.0, 1.0], size=self.d).astype(np.float64)

        self.s_k_lat = resolve_universal_e8_scale(config.resolved_k_bits)
        self.s_v_lat = resolve_universal_e8_scale(config.resolved_v_bits)

        self.s_qjl: Optional[np.ndarray] = None
        if config.qjl_k:
            rng_q = np.random.default_rng(self.seed + 99155)
            self.s_qjl = rng_q.standard_normal((self.d, self.d)).astype(np.float32)

    def _pad_last(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        dim = arr.shape[-1]
        if dim == self.d:
            return arr
        if dim != self.head_dim:
            raise ValueError(f"Expected last dim {self.head_dim} (or padded {self.d}), got {dim}")
        pad_w = [(0, 0)] * (arr.ndim - 1) + [(0, self.d - dim)]
        return np.pad(arr, pad_w, mode="constant", constant_values=0.0)

    def _unpad_last(self, x: np.ndarray) -> np.ndarray:
        if x.shape[-1] == self.head_dim:
            return x
        return np.ascontiguousarray(x[..., : self.head_dim])

    def rotate_k(self, x: np.ndarray) -> np.ndarray:
        xp = self._pad_last(x)
        if self.use_torch_gpu:  # pragma: no cover
            dev = _torch.device("cuda:0")
            t = _torch.from_numpy(np.ascontiguousarray(xp.astype(np.float32))).to(dev)
            s1 = _torch.from_numpy(self.k_s1.astype(np.float32)).to(dev)
            s2 = _torch.from_numpy(self.k_s2.astype(np.float32)).to(dev)
            y = _fwht_torch(_fwht_torch(t * s1, self.d) * s2, self.d)
            return y.cpu().numpy().astype(np.float64)
        return fwht_block(fwht_block(xp * self.k_s1, self.d) * self.k_s2, self.d)

    def irotate_k(self, y: np.ndarray) -> np.ndarray:
        yp = np.asarray(y, dtype=np.float64)
        if self.use_torch_gpu:  # pragma: no cover
            dev = _torch.device("cuda:0")
            t = _torch.from_numpy(np.ascontiguousarray(yp.astype(np.float32))).to(dev)
            s1 = _torch.from_numpy(self.k_s1.astype(np.float32)).to(dev)
            s2 = _torch.from_numpy(self.k_s2.astype(np.float32)).to(dev)
            x = _fwht_torch(_fwht_torch(t, self.d) * s2, self.d) * s1
            return self._unpad_last(x.cpu().numpy().astype(np.float32))
        x = fwht_block(fwht_block(yp, self.d) * self.k_s2, self.d) * self.k_s1
        return self._unpad_last(x.astype(np.float32))

    def rotate_v(self, x: np.ndarray) -> np.ndarray:
        xp = self._pad_last(x)
        if self.use_torch_gpu:  # pragma: no cover
            dev = _torch.device("cuda:0")
            t = _torch.from_numpy(np.ascontiguousarray(xp.astype(np.float32))).to(dev)
            s1 = _torch.from_numpy(self.v_s1.astype(np.float32)).to(dev)
            s2 = _torch.from_numpy(self.v_s2.astype(np.float32)).to(dev)
            y = _fwht_torch(_fwht_torch(t * s1, self.d) * s2, self.d)
            return y.cpu().numpy().astype(np.float64)
        return fwht_block(fwht_block(xp * self.v_s1, self.d) * self.v_s2, self.d)

    def irotate_v(self, y: np.ndarray) -> np.ndarray:
        yp = np.asarray(y, dtype=np.float64)
        if self.use_torch_gpu:  # pragma: no cover
            dev = _torch.device("cuda:0")
            t = _torch.from_numpy(np.ascontiguousarray(yp.astype(np.float32))).to(dev)
            s1 = _torch.from_numpy(self.v_s1.astype(np.float32)).to(dev)
            s2 = _torch.from_numpy(self.v_s2.astype(np.float32)).to(dev)
            x = _fwht_torch(_fwht_torch(t, self.d) * s2, self.d) * s1
            return self._unpad_last(x.cpu().numpy().astype(np.float32))
        x = fwht_block(fwht_block(yp, self.d) * self.v_s2, self.d) * self.v_s1
        return self._unpad_last(x.astype(np.float32))

    def _e8_quant_rotated(
        self,
        x_rot: np.ndarray,
        s_lat: float,
        *,
        scale_mode: str,
        use_block_mean: bool,
    ) -> Dict[str, Any]:
        hkv, seq_len, dim = x_rot.shape
        lb = self.block_size
        n_blocks = seq_len // lb

        if use_block_mean:
            xb = x_rot.reshape(hkv, n_blocks, lb, dim)
            mu_fp = np.mean(xb, axis=2)
            mu_i8, sc_mu_f16, mu_f32 = quantize_int_signed_sym(mu_fp, 127)
            mu_q = mu_f32.astype(np.float64)
            res = (xb - mu_q[:, :, None, :]).reshape(hkv, seq_len, dim)
        else:
            mu_i8 = np.zeros((hkv, n_blocks, dim), dtype=np.int8)
            sc_mu_f16 = np.zeros((hkv, n_blocks), dtype=np.float16)
            mu_q = np.zeros((hkv, n_blocks, dim), dtype=np.float64)
            res = x_rot

        rms = np.sqrt(np.mean(res * res, axis=-1, keepdims=True) + 1e-12)
        rms_q = np.maximum(rms.astype(np.float16).astype(np.float64), 1e-7)
        x8 = (res / rms_q).reshape(-1, 8)

        if self.use_torch_gpu:  # pragma: no cover
            dev = _torch.device("cuda:0")
            t8 = _torch.from_numpy(np.ascontiguousarray((x8 * s_lat).astype(np.float32))).to(dev)
            ql = _nearest_e8_torch(t8).cpu().numpy().astype(np.float64)
        else:
            ql = nearest_e8(x8 * s_lat)

        rate_stats = measure_e8_shell_rate(ql)
        q2_raw = np.rint(2.0 * ql).astype(np.int64).reshape(hkv, seq_len, dim)
        if q2_raw.size > 0 and int(np.max(np.abs(q2_raw))) <= 127:
            q2_store = q2_raw.astype(np.int8)
        else:
            q2_store = q2_raw.astype(np.int16)

        q_tok = (ql / float(s_lat)).reshape(hkv, seq_len, dim)
        dot_rq = np.sum(res * q_tok, axis=-1, keepdims=True)
        n2_r = np.sum(res * res, axis=-1, keepdims=True)
        n2_q = np.sum(q_tok * q_tok, axis=-1, keepdims=True)

        if scale_mode == "mmse":
            alpha = dot_rq / np.maximum(n2_q, 1e-12)
        elif scale_mode == "norm":
            alpha = np.sqrt(n2_r / np.maximum(n2_q, 1e-12))
        elif scale_mode == "unbiased":
            al_n = np.sqrt(n2_r / np.maximum(n2_q, 1e-12))
            al_u = np.where(dot_rq > 1e-8 * n2_r, n2_r / np.maximum(dot_rq, 1e-12), al_n)
            alpha = np.clip(al_u, 0.0, 1.35 * al_n)
        else:
            raise ValueError(f"Unknown scale_mode={scale_mode!r}")

        alpha_f16 = alpha[..., 0].astype(np.float16)
        rec_res = q_tok * alpha_f16.astype(np.float64)[..., None]
        rec_rot = (rec_res.reshape(hkv, n_blocks, lb, dim) + mu_q[:, :, None, :]).reshape(hkv, seq_len, dim)
        return {
            "rec_rot": rec_rot.astype(np.float32),
            "q2": q2_store,
            "alpha_f16": alpha_f16,
            "s_lat": float(s_lat),
            "mu_i8": mu_i8,
            "sc_mu_f16": sc_mu_f16,
            "mu_q": mu_q.astype(np.float32),
            "rate_stats": rate_stats,
        }

    def compress(
        self,
        K: np.ndarray,
        V: np.ndarray,
        *,
        materialize_rot: bool = True,
    ) -> Dict[str, Any]:
        """Compress K, V of shape [H_kv, S, D] (S % block_size == 0) into MEB-E8 state."""
        K_arr = np.asarray(K, dtype=np.float32)
        V_arr = np.asarray(V, dtype=np.float32)
        if K_arr.ndim != 3 or V_arr.ndim != 3 or K_arr.shape != V_arr.shape:
            raise ValueError(f"Expected K, V with identical 3D shape [H_kv, S, D], got {K_arr.shape}, {V_arr.shape}")
        hkv, seq_len, dim = K_arr.shape
        if dim != self.head_dim and dim != self.d:
            raise ValueError(f"Expected head_dim={self.head_dim}, got {dim}")
        if seq_len == 0 or seq_len % self.block_size != 0:
            raise ValueError(f"seq_len={seq_len} must be a positive multiple of block_size={self.block_size}")
        n_blocks = seq_len // self.block_size

        k_rot = self.rotate_k(K_arr)
        v_rot = self.rotate_v(V_arr)

        kq = self._e8_quant_rotated(
            k_rot,
            self.s_k_lat,
            scale_mode=self.config.k_scale_mode,
            use_block_mean=self.config.use_block_mean,
        )
        vq = self._e8_quant_rotated(
            v_rot,
            self.s_v_lat,
            scale_mode="mmse",
            use_block_mean=self.config.use_block_mean,
        )
        k_hat_rot = kq["rec_rot"]
        v_hat_rot = vq["rec_rot"]

        qjl_signs: Optional[np.ndarray] = None
        qjl_res_norm: Optional[np.ndarray] = None
        meb_r_qjl: Optional[np.ndarray] = None
        if self.config.qjl_k:
            assert self.s_qjl is not None
            res_k = (k_rot - k_hat_rot.astype(np.float64)).astype(np.float32)
            rn = np.linalg.norm(res_k, axis=-1).astype(np.float16).astype(np.float32)
            qjl_res_norm = rn
            qjl_signs = np.where((res_k @ self.s_qjl.T) >= 0.0, 1, -1).astype(np.int8)
            meb_r_qjl = np.empty((hkv, n_blocks), dtype=np.float16)
            for h in range(hkv):
                meb_r_qjl[h] = fp16_round_up(np.max(rn[h].reshape(n_blocks, self.block_size), axis=1) * 1.0001)

        half_d = self.d // 2
        meb_c_q = np.empty((hkv, n_blocks, self.d), dtype=np.float32)
        meb_r_full = np.empty((hkv, n_blocks), dtype=np.float16)
        meb_r_lo = np.empty((hkv, n_blocks), dtype=np.float16)
        meb_r_hi = np.empty((hkv, n_blocks), dtype=np.float16)

        for h in range(hkv):
            kb = k_hat_rot[h].reshape(n_blocks, self.block_size, self.d)
            c_bc = badoiu_clarkson_meb_8step(kb)
            if self.config.use_block_mean:
                _, _, delta_bc_q = quantize_int_signed_sym(c_bc - kq["mu_q"][h], 7)
                c_q = (kq["mu_q"][h] + delta_bc_q).astype(np.float32)
            else:
                _, _, c_q = quantize_int_signed_sym(c_bc, 127)
            meb_c_q[h] = c_q
            diff = kb.astype(np.float64) - c_q[:, None, :].astype(np.float64)
            d2_lo = np.sum(diff[:, :, :half_d] ** 2, axis=2)
            d2_hi = np.sum(diff[:, :, half_d:] ** 2, axis=2)
            meb_r_full[h] = fp16_round_up(np.sqrt(np.max(d2_lo + d2_hi, axis=1)).astype(np.float32) * 1.0001)
            meb_r_lo[h] = fp16_round_up(np.sqrt(np.max(d2_lo, axis=1)).astype(np.float32) * 1.0001)
            meb_r_hi[h] = fp16_round_up(np.sqrt(np.max(d2_hi, axis=1)).astype(np.float32) * 1.0001)

        meta_b = (self.config.meta_bytes_per_token(hkv) * 8.0) / float(hkv * 2 * self.head_dim)
        emp_k_b = float(kq["rate_stats"]["packed_b_elem"]) + (1.0 if self.config.qjl_k else 0.0)
        emp_v_b = float(vq["rate_stats"]["packed_b_elem"])
        emp_all_in_b = 0.5 * (emp_k_b + emp_v_b) * (float(self.d) / float(self.head_dim)) + meta_b

        state: Dict[str, Any] = {
            "h_kv": hkv,
            "seq_len": seq_len,
            "head_dim": self.head_dim,
            "padded_dim": self.d,
            "block_size": self.block_size,
            "n_blocks": n_blocks,
            "k_q2": kq["q2"],
            "k_alpha_f16": kq["alpha_f16"],
            "k_s_lat": kq["s_lat"],
            "mu_k_i8": kq["mu_i8"],
            "sc_mu_k_f16": kq["sc_mu_f16"],
            "v_q2": vq["q2"],
            "v_alpha_f16": vq["alpha_f16"],
            "v_s_lat": vq["s_lat"],
            "mu_v_i8": vq["mu_i8"],
            "sc_mu_v_f16": vq["sc_mu_f16"],
            "qjl_signs": qjl_signs,
            "qjl_res_norm": qjl_res_norm,
            "meb_c_q": meb_c_q,
            "meb_r_full": meb_r_full,
            "meb_r_lo": meb_r_lo,
            "meb_r_hi": meb_r_hi,
            "meb_r_qjl": meb_r_qjl,
            "wire_bytes": int(round(seq_len * self.config.total_bytes_per_token(hkv))),
            "rate_telemetry": {
                "k_e8": kq["rate_stats"],
                "v_e8": vq["rate_stats"],
                "empirical_k_payload_b": round(emp_k_b, 4),
                "empirical_v_payload_b": round(emp_v_b, 4),
                "meta_b_elem": round(meta_b, 4),
                "empirical_all_in_b_elem": round(emp_all_in_b, 4),
            },
        }
        if materialize_rot:
            state["k_hat_rot"] = k_hat_rot
            state["v_hat_rot"] = v_hat_rot
            state["mu_k_q"] = kq["mu_q"]
            state["mu_v_q"] = vq["mu_q"]
        return state

    def _reconstruct_rot(self, state: Mapping[str, Any], which: str) -> np.ndarray:
        mat_key = "k_hat_rot" if which == "k" else "v_hat_rot"
        if mat_key in state and state[mat_key] is not None:
            return state[mat_key]
        q2 = state[f"{which}_q2"]
        alpha = state[f"{which}_alpha_f16"].astype(np.float32)
        s_lat = float(state[f"{which}_s_lat"])
        mu_i8 = state[f"mu_{which}_i8"]
        sc_mu = state[f"sc_mu_{which}_f16"].astype(np.float32)
        hkv, seq_len, dim = q2.shape
        lb = int(state["block_size"])
        nb = seq_len // lb
        res = q2.astype(np.float32) * (0.5 / s_lat) * alpha[..., None]
        mu = mu_i8.astype(np.float32) * sc_mu[..., None]
        return (res.reshape(hkv, nb, lb, dim) + mu[:, :, None, :]).reshape(hkv, seq_len, dim).astype(np.float32)

    def _reconstruct_mu_k_rot(self, state: Mapping[str, Any]) -> np.ndarray:
        """Reconstruct rotated block means `mu_K` directly from the existing v1.0 wire header (0 B extra)."""
        if not self.config.use_block_mean:
            return np.asarray(state["meb_c_q"], dtype=np.float32)
        if "mu_k_q" in state and state["mu_k_q"] is not None:
            return np.asarray(state["mu_k_q"], dtype=np.float32)
        mu_i8 = state["mu_k_i8"]
        sc_mu = state["sc_mu_k_f16"].astype(np.float32)
        return (mu_i8.astype(np.float32) * sc_mu[..., None]).astype(np.float32)

    def decode(self, state: Mapping[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """Decompress state back into (K_hat, V_hat) of shape [H_kv, S, head_dim]."""
        k_rot = self._reconstruct_rot(state, "k")
        v_rot = self._reconstruct_rot(state, "v")
        return self.irotate_k(k_rot), self.irotate_v(v_rot)

    def attend(
        self,
        Q: np.ndarray,
        state: Mapping[str, Any],
        *,
        gate: Optional[np.ndarray] = None,
        use_meb_gate: bool = True,
        gate_mode: Optional[str] = None,
        eps_l1_target: Optional[float] = None,
        dense_fallback_frac: Optional[float] = None,
        topk_keep_frac: Optional[float] = None,
        topk_blocks: Optional[int] = None,
        gqa_aligned: Optional[bool] = None,
        sm_scale: Optional[float] = None,
        tail_k: Optional[np.ndarray] = None,
        tail_v: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
        """Dual-mode MEB attention decode over compressed blocks + optional uncompressed tail.

        Mode A (`gate_mode="certified"`): Theorem 1 certified Badoiu-Clarkson MEB pruning
            (`||p_meb - p_dense||_1 <= eps_l1_target`) with automatic dense fallback.
        Mode B (`gate_mode="meb_mean_topk"`): Zero-extra-byte budgeted Top-K selection
            ranking blocks by `score = <q_rot, mu_K>` with sink block `0`, tail block
            `n_blocks - 1`, and any uncompressed sliding tail pinned.
        """
        Q_arr = np.asarray(Q, dtype=np.float32)
        if Q_arr.ndim != 2:
            raise ValueError(f"Expected Q of shape [H_q, D], got {Q_arr.shape}")
        h_q = int(Q_arr.shape[0])
        h_kv = int(state["h_kv"]) if "h_kv" in state else int(state["k_hat_rot"].shape[0])
        if h_q % h_kv != 0:
            raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
        gqa_ratio = h_q // h_kv

        k_hat_rot = self._reconstruct_rot(state, "k")
        v_hat_rot = self._reconstruct_rot(state, "v")
        seq_blk = int(k_hat_rot.shape[1])
        lb = int(state.get("block_size", self.block_size))
        n_blocks = int(state["n_blocks"])
        half_d = self.d // 2

        eff_mode = self.config.gate_mode if gate_mode is None else str(gate_mode)
        if eff_mode not in ("certified", "meb_mean_topk"):
            raise ValueError(f"Unsupported gate_mode={eff_mode!r}; expected 'certified' or 'meb_mean_topk'")
        eff_eps = self.config.eps_l1_target if eps_l1_target is None else float(eps_l1_target)
        eff_fb = self.config.dense_fallback_frac if dense_fallback_frac is None else float(dense_fallback_frac)
        eff_keep_frac = self.config.topk_keep_frac if topk_keep_frac is None else float(topk_keep_frac)
        eff_topk_blocks = self.config.topk_blocks if topk_blocks is None else int(topk_blocks)
        eff_gqa_aligned = self.config.gqa_aligned if gqa_aligned is None else bool(gqa_aligned)
        eff_scale = (1.0 / math.sqrt(float(self.head_dim))) if sm_scale is None else float(sm_scale)

        has_tail = tail_k is not None and tail_v is not None and tail_k.shape[1] > 0
        tail_len = int(tail_k.shape[1]) if has_tail else 0
        tail_k_rot = self.rotate_k(tail_k).astype(np.float32) if has_tail else None
        tail_v_rot = self.rotate_v(tail_v).astype(np.float32) if has_tail else None
        seq_tot = seq_blk + tail_len

        has_qjl = bool(self.config.qjl_k and state.get("qjl_signs") is not None)
        qjl_const = (math.sqrt(math.pi / 2.0) / float(self.d)) if has_qjl else 0.0

        q_rot_all = (self.rotate_k(Q_arr) * eff_scale).astype(np.float32)

        topk_mask: Optional[np.ndarray] = None
        if use_meb_gate and eff_mode == "meb_mean_topk":
            mu_k_rot = self._reconstruct_mu_k_rot(state)
            topk_mask, _ = select_meb_mean_topk_blocks(
                q_rot_all,
                mu_k_rot,
                keep_frac=eff_keep_frac,
                topk_blocks=eff_topk_blocks,
                gqa_aligned=eff_gqa_aligned,
                pin_sink=True,
                pin_tail=True,
            )

        logits_out = np.full((h_q, seq_tot), -1e9, dtype=np.float32)
        probs_out = np.zeros((h_q, seq_tot), dtype=np.float64)
        o_rot_out = np.empty((h_q, self.d), dtype=np.float64)

        total_blocks = h_q * n_blocks
        skipped_blocks = 0
        dense_fallbacks = 0

        for hq in range(h_q):
            hkv = hq // gqa_ratio
            qr = q_rot_all[hq]
            sq: Optional[np.ndarray] = None
            qjl_l1_fac = 0.0
            if has_qjl:
                assert self.s_qjl is not None
                sq = (self.s_qjl @ qr).astype(np.float32)
                qjl_l1_fac = qjl_const * float(np.sum(np.abs(sq), dtype=np.float64))

            def _score_slice(t0: int, t1: int) -> np.ndarray:
                s_blk = (k_hat_rot[hkv, t0:t1] @ qr).astype(np.float64)
                if has_qjl:
                    assert sq is not None
                    dq = qjl_const * state["qjl_res_norm"][hkv, t0:t1].astype(np.float64) * (
                        state["qjl_signs"][hkv, t0:t1].astype(np.float64) @ sq.astype(np.float64)
                    )
                    s_blk = s_blk + dq
                return s_blk

            s_tail = (tail_k_rot[hkv] @ qr).astype(np.float64) if has_tail else None

            if not use_meb_gate:
                active_blks = np.arange(n_blocks, dtype=np.int32)
            elif eff_mode == "meb_mean_topk":
                assert topk_mask is not None
                active_blks = np.flatnonzero(topk_mask[hq]).astype(np.int32)
                skipped_blocks += n_blocks - int(active_blks.size)
            elif n_blocks <= 3 or eff_eps <= 0.0:
                active_blks = np.arange(n_blocks, dtype=np.int32)
            else:
                dot_c = (state["meb_c_q"][hkv] @ qr).astype(np.float64)
                nq_full = float(np.linalg.norm(qr))
                nq_lo = float(np.linalg.norm(qr[:half_d]))
                nq_hi = float(np.linalg.norm(qr[half_d:]))
                rad_full = nq_full * state["meb_r_full"][hkv].astype(np.float64)
                rad_split = (
                    nq_lo * state["meb_r_lo"][hkv].astype(np.float64)
                    + nq_hi * state["meb_r_hi"][hkv].astype(np.float64)
                )
                ub = dot_c + np.minimum(rad_full, rad_split)
                if has_qjl and state.get("meb_r_qjl") is not None:
                    ub = ub + qjl_l1_fac * state["meb_r_qjl"][hkv].astype(np.float64)

                top_b = int(np.argmax(ub))
                pinned = sorted({0, n_blocks - 1, top_b})
                pin_parts = [_score_slice(pb * lb, (pb + 1) * lb) for pb in pinned]
                if s_tail is not None:
                    pin_parts.append(s_tail)
                pin_cat = np.concatenate(pin_parts, axis=0)
                m_lb = float(np.max(pin_cat))
                z_lb = float(np.sum(np.exp(pin_cat - m_lb)))

                cand = [b for b in range(n_blocks) if b not in pinned]
                cand.sort(key=lambda b: float(ub[b]))
                mass_budget = 0.5 * eff_eps * z_lb
                acc_drop_mass = 0.0
                dropped: set[int] = set()
                for b in cand:
                    blk_mass_ub = float(lb) * math.exp(min(float(ub[b]) - m_lb, 60.0))
                    if acc_drop_mass + blk_mass_ub <= mass_budget:
                        acc_drop_mass += blk_mass_ub
                        dropped.add(b)
                    else:
                        break

                active_list = [b for b in range(n_blocks) if b not in dropped]
                if len(active_list) > int(eff_fb * n_blocks):
                    active_blks = np.arange(n_blocks, dtype=np.int32)
                    dense_fallbacks += 1
                else:
                    active_blks = np.array(active_list, dtype=np.int32)
                    skipped_blocks += len(dropped)

            act_scores: List[np.ndarray] = []
            act_slices: List[Tuple[int, int]] = []
            for b in active_blks:
                t0, t1 = int(b) * lb, (int(b) + 1) * lb
                s_blk = _score_slice(t0, t1).astype(np.float32)
                logits_out[hq, t0:t1] = s_blk
                act_scores.append(s_blk)
                act_slices.append((t0, t1))

            if s_tail is not None:
                s_tail_f32 = s_tail.astype(np.float32)
                logits_out[hq, seq_blk:seq_tot] = s_tail_f32
                act_scores.append(s_tail_f32)

            scores_cat = np.concatenate(act_scores, axis=0)
            p_act = softmax_f64(scores_cat, axis=-1)
            o_rot = np.zeros(self.d, dtype=np.float64)
            cursor = 0
            for t0, t1 in act_slices:
                p_seg = p_act[cursor : cursor + lb]
                probs_out[hq, t0:t1] = p_seg
                o_rot += p_seg @ v_hat_rot[hkv, t0:t1].astype(np.float64)
                cursor += lb
            if s_tail is not None and tail_v_rot is not None:
                p_tail = p_act[cursor : cursor + tail_len]
                probs_out[hq, seq_blk:seq_tot] = p_tail
                o_rot += p_tail @ tail_v_rot[hkv].astype(np.float64)
            o_rot_out[hq] = o_rot

        v_ctx_all = self.irotate_v(o_rot_out)
        if gate is not None:
            attn_out = (sigmoid_f32(gate) * v_ctx_all).astype(np.float32)
        else:
            attn_out = v_ctx_all.astype(np.float32)

        meta = {
            "blocks_skipped_pct": 100.0 * float(skipped_blocks) / float(max(total_blocks, 1)),
            "dense_fallback_heads_pct": 100.0 * float(dense_fallbacks) / float(max(h_q, 1)),
        }
        return logits_out, probs_out, attn_out, meta


# =============================================================================
# 5. FUNCTIONAL HELPERS & STANDALONE STREAMING KV CACHE
# =============================================================================

def _resolve_codec(
    config_or_codec: Optional[MEBE8Codec | MEBE8Config],
    head_dim: int,
    kwargs: Dict[str, Any],
) -> MEBE8Codec:
    if isinstance(config_or_codec, MEBE8Codec):
        return config_or_codec
    if isinstance(config_or_codec, MEBE8Config):
        return MEBE8Codec(config_or_codec)
    params = dict(kwargs)
    params.setdefault("head_dim", head_dim)
    return MEBE8Codec(MEBE8Config(**params))


def encode_kv_block(
    K: np.ndarray,
    V: np.ndarray,
    config_or_codec: Optional[MEBE8Codec | MEBE8Config] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Encode a KV block [H_kv, S, D] (S divisible by block_size) into MEB-E8 state."""
    K_arr = np.asarray(K, dtype=np.float32)
    codec = _resolve_codec(config_or_codec, int(K_arr.shape[-1]), kwargs)
    return codec.compress(K_arr, V)


def decode_kv_block(
    state: Mapping[str, Any],
    config_or_codec: Optional[MEBE8Codec | MEBE8Config] = None,
    **kwargs: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode an encoded MEB-E8 state back into (K_hat, V_hat) [H_kv, S, D]."""
    head_dim = int(state.get("head_dim", DEFAULT_HEAD_DIM))
    codec = _resolve_codec(config_or_codec, head_dim, kwargs)
    return codec.decode(state)


def certified_meb_attention(
    Q: np.ndarray,
    state: Mapping[str, Any],
    config_or_codec: Optional[MEBE8Codec | MEBE8Config] = None,
    *,
    gate: Optional[np.ndarray] = None,
    use_meb_gate: bool = True,
    eps_l1_target: float = 1e-4,
    dense_fallback_frac: float = 0.85,
    sm_scale: Optional[float] = None,
    **kwargs: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Run Mode-A certified Badoiu-Clarkson MEB attention on a compressed MEB-E8 state."""
    head_dim = int(state.get("head_dim", int(np.asarray(Q).shape[-1])))
    codec = _resolve_codec(config_or_codec, head_dim, kwargs)
    return codec.attend(
        Q,
        state,
        gate=gate,
        use_meb_gate=use_meb_gate,
        gate_mode="certified",
        eps_l1_target=eps_l1_target,
        dense_fallback_frac=dense_fallback_frac,
        sm_scale=sm_scale,
    )


def meb_mean_topk_attention(
    Q: np.ndarray,
    state: Mapping[str, Any],
    config_or_codec: Optional[MEBE8Codec | MEBE8Config] = None,
    *,
    gate: Optional[np.ndarray] = None,
    topk_keep_frac: float = 0.20,
    topk_blocks: Optional[int] = None,
    gqa_aligned: bool = True,
    sm_scale: Optional[float] = None,
    **kwargs: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Run Mode-B zero-extra-byte budgeted Top-K `MEB-Mean` attention (`score = q . mu_K`)."""
    head_dim = int(state.get("head_dim", int(np.asarray(Q).shape[-1])))
    codec = _resolve_codec(config_or_codec, head_dim, kwargs)
    return codec.attend(
        Q,
        state,
        gate=gate,
        use_meb_gate=True,
        gate_mode="meb_mean_topk",
        topk_keep_frac=topk_keep_frac,
        topk_blocks=topk_blocks,
        gqa_aligned=gqa_aligned,
        sm_scale=sm_scale,
    )


def _concat_block_states(states: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge a list of compressed MEB-E8 block states along the sequence/block axis."""
    if len(states) == 1:
        return states[0]
    first = states[0]
    merged: Dict[str, Any] = {
        "h_kv": first["h_kv"],
        "seq_len": sum(int(s["seq_len"]) for s in states),
        "head_dim": first["head_dim"],
        "padded_dim": first["padded_dim"],
        "block_size": first["block_size"],
        "n_blocks": sum(int(s["n_blocks"]) for s in states),
        "k_q2": np.concatenate([s["k_q2"] for s in states], axis=1),
        "k_alpha_f16": np.concatenate([s["k_alpha_f16"] for s in states], axis=1),
        "k_s_lat": first["k_s_lat"],
        "mu_k_i8": np.concatenate([s["mu_k_i8"] for s in states], axis=1),
        "sc_mu_k_f16": np.concatenate([s["sc_mu_k_f16"] for s in states], axis=1),
        "v_q2": np.concatenate([s["v_q2"] for s in states], axis=1),
        "v_alpha_f16": np.concatenate([s["v_alpha_f16"] for s in states], axis=1),
        "v_s_lat": first["v_s_lat"],
        "mu_v_i8": np.concatenate([s["mu_v_i8"] for s in states], axis=1),
        "sc_mu_v_f16": np.concatenate([s["sc_mu_v_f16"] for s in states], axis=1),
        "meb_c_q": np.concatenate([s["meb_c_q"] for s in states], axis=1),
        "meb_r_full": np.concatenate([s["meb_r_full"] for s in states], axis=1),
        "meb_r_lo": np.concatenate([s["meb_r_lo"] for s in states], axis=1),
        "meb_r_hi": np.concatenate([s["meb_r_hi"] for s in states], axis=1),
        "wire_bytes": sum(int(s["wire_bytes"]) for s in states),
        "qjl_signs": (
            np.concatenate([s["qjl_signs"] for s in states], axis=1)
            if first.get("qjl_signs") is not None
            else None
        ),
        "qjl_res_norm": (
            np.concatenate([s["qjl_res_norm"] for s in states], axis=1)
            if first.get("qjl_res_norm") is not None
            else None
        ),
        "meb_r_qjl": (
            np.concatenate([s["meb_r_qjl"] for s in states], axis=1)
            if first.get("meb_r_qjl") is not None
            else None
        ),
    }
    if all(s.get("k_hat_rot") is not None for s in states):
        merged["k_hat_rot"] = np.concatenate([s["k_hat_rot"] for s in states], axis=1)
        merged["v_hat_rot"] = np.concatenate([s["v_hat_rot"] for s in states], axis=1)
    return merged


class MEBE8KVCache:
    """Standalone streaming KV cache compressing every `block_size` (128) tokens with an exact sliding tail.

    Accepts single-sequence `[H_kv, S_new, D]` NumPy arrays (or PyTorch tensors when installed).
    """

    def __init__(
        self,
        bits: float = 2.0,
        *,
        symmetric: bool = False,
        head_dim: Optional[int] = None,
        block_size: int = DEFAULT_BLOCK_SIZE,
        eps_l1_target: float = 1e-4,
        gate_mode: str = "certified",
        topk_keep_frac: float = 0.20,
        topk_blocks: Optional[int] = None,
        gqa_aligned: bool = True,
        k_scale_mode: str = "unbiased",
        use_block_mean: bool = True,
        seed: int = 155,
        config: Optional[MEBE8Config] = None,
    ) -> None:
        self._base_config = config
        self._init_kwargs = {
            "bits": float(bits),
            "symmetric": bool(symmetric),
            "block_size": int(block_size),
            "eps_l1_target": float(eps_l1_target),
            "gate_mode": str(gate_mode),
            "topk_keep_frac": float(topk_keep_frac),
            "topk_blocks": None if topk_blocks is None else int(topk_blocks),
            "gqa_aligned": bool(gqa_aligned),
            "k_scale_mode": k_scale_mode,
            "use_block_mean": bool(use_block_mean),
            "seed": int(seed),
        }
        self.codec: Optional[MEBE8Codec] = None
        if config is not None:
            self.codec = MEBE8Codec(config)
        elif head_dim is not None:
            self.codec = MEBE8Codec(MEBE8Config(head_dim=int(head_dim), **self._init_kwargs))

        self._h_kv: Optional[int] = None
        self._blocks: List[Dict[str, Any]] = []
        self._merged_state: Optional[Dict[str, Any]] = None
        self._tail_k: Optional[np.ndarray] = None
        self._tail_v: Optional[np.ndarray] = None

    def _ensure_codec(self, h_kv: int, head_dim: int) -> MEBE8Codec:
        if self.codec is None:
            self.codec = MEBE8Codec(MEBE8Config(head_dim=head_dim, **self._init_kwargs))
        elif self.codec.head_dim != head_dim:
            raise ValueError(f"Mismatched head_dim: expected {self.codec.head_dim}, got {head_dim}")
        if self._h_kv is None:
            self._h_kv = int(h_kv)
        elif self._h_kv != h_kv:
            raise ValueError(f"Mismatched H_kv: expected {self._h_kv}, got {h_kv}")
        return self.codec

    @staticmethod
    def _to_np_f32(x: Any) -> np.ndarray:
        if _torch is not None and isinstance(x, _torch.Tensor):  # pragma: no cover
            return x.detach().to(device="cpu", dtype=_torch.float32).numpy()
        return np.asarray(x, dtype=np.float32)

    @property
    def block_size(self) -> int:
        if self.codec is not None:
            return self.codec.block_size
        return int(self._init_kwargs["block_size"])

    @property
    def num_compressed_blocks(self) -> int:
        return sum(int(b["n_blocks"]) for b in self._blocks)

    @property
    def compressed_len(self) -> int:
        return self.num_compressed_blocks * self.block_size

    @property
    def tail_len(self) -> int:
        return 0 if self._tail_k is None else int(self._tail_k.shape[1])

    @property
    def seq_len(self) -> int:
        return self.compressed_len + self.tail_len

    def reset(self) -> None:
        self._blocks.clear()
        self._merged_state = None
        self._tail_k = None
        self._tail_v = None

    def append(self, K: Any, V: Any) -> int:
        """Append new K, V states of shape [H_kv, S_new, D] and commit full 128-token blocks."""
        k_np = self._to_np_f32(K)
        v_np = self._to_np_f32(V)
        if k_np.ndim != 3 or v_np.ndim != 3 or k_np.shape != v_np.shape:
            raise ValueError(f"Expected K, V of shape [H_kv, S_new, D], got {k_np.shape}, {v_np.shape}")
        h_kv, s_new, dim = k_np.shape
        codec = self._ensure_codec(h_kv, dim)
        if s_new == 0:
            return self.seq_len

        if self._tail_k is None:
            self._tail_k = k_np.copy()
            self._tail_v = v_np.copy()
        else:
            assert self._tail_v is not None
            self._tail_k = np.concatenate([self._tail_k, k_np], axis=1)
            self._tail_v = np.concatenate([self._tail_v, v_np], axis=1)

        lb = codec.block_size
        cur_tail = int(self._tail_k.shape[1])
        if cur_tail >= lb:
            n_commit_toks = (cur_tail // lb) * lb
            k_commit = self._tail_k[:, :n_commit_toks, :]
            v_commit = self._tail_v[:, :n_commit_toks, :]
            st = codec.compress(k_commit, v_commit, materialize_rot=False)
            self._blocks.append(st)
            self._merged_state = None
            if n_commit_toks < cur_tail:
                self._tail_k = np.ascontiguousarray(self._tail_k[:, n_commit_toks:, :])
                self._tail_v = np.ascontiguousarray(self._tail_v[:, n_commit_toks:, :])
            else:
                self._tail_k = None
                self._tail_v = None
        return self.seq_len

    def get_compressed_state(self) -> Optional[Dict[str, Any]]:
        if not self._blocks:
            return None
        if self._merged_state is None:
            self._merged_state = _concat_block_states(self._blocks)
        return self._merged_state

    def decode(self) -> Tuple[np.ndarray, np.ndarray]:
        """Reconstruct full (K_hat, V_hat) [H_kv, seq_len, D] from compressed blocks + exact tail."""
        if self.seq_len == 0:
            raise RuntimeError("Cannot decode an empty MEBE8KVCache")
        assert self.codec is not None
        k_parts: List[np.ndarray] = []
        v_parts: List[np.ndarray] = []
        state = self.get_compressed_state()
        if state is not None:
            kb, vb = self.codec.decode(state)
            k_parts.append(kb)
            v_parts.append(vb)
        if self._tail_k is not None and self._tail_v is not None:
            k_parts.append(self._tail_k)
            v_parts.append(self._tail_v)
        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return np.concatenate(k_parts, axis=1), np.concatenate(v_parts, axis=1)

    def attend(
        self,
        Q: Any,
        *,
        gate: Optional[Any] = None,
        use_meb_gate: bool = True,
        gate_mode: Optional[str] = None,
        eps_l1_target: Optional[float] = None,
        dense_fallback_frac: Optional[float] = None,
        topk_keep_frac: Optional[float] = None,
        topk_blocks: Optional[int] = None,
        gqa_aligned: Optional[bool] = None,
        sm_scale: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
        """Attend with Q [H_q, D] over compressed blocks (Mode-A certified or Mode-B MEB-Mean Top-K) + exact sliding tail."""
        if self.seq_len == 0:
            raise RuntimeError("Cannot attend on an empty MEBE8KVCache")
        assert self.codec is not None
        q_np = self._to_np_f32(Q)
        g_np = None if gate is None else self._to_np_f32(gate)
        state = self.get_compressed_state()
        if state is not None:
            return self.codec.attend(
                q_np,
                state,
                gate=g_np,
                use_meb_gate=use_meb_gate,
                gate_mode=gate_mode,
                eps_l1_target=eps_l1_target,
                dense_fallback_frac=dense_fallback_frac,
                topk_keep_frac=topk_keep_frac,
                topk_blocks=topk_blocks,
                gqa_aligned=gqa_aligned,
                sm_scale=sm_scale,
                tail_k=self._tail_k,
                tail_v=self._tail_v,
            )

        # Tail-only exact attention (< block_size tokens)
        assert self._tail_k is not None and self._tail_v is not None
        eff_scale = (1.0 / math.sqrt(float(self.codec.head_dim))) if sm_scale is None else float(sm_scale)
        h_q = int(q_np.shape[0])
        h_kv = int(self._tail_k.shape[0])
        gqa_ratio = h_q // h_kv
        s_len = int(self._tail_k.shape[1])
        logits = np.empty((h_q, s_len), dtype=np.float32)
        probs = np.empty((h_q, s_len), dtype=np.float64)
        out = np.empty((h_q, self.codec.head_dim), dtype=np.float32)
        sig_g = sigmoid_f32(g_np) if g_np is not None else None
        for hq in range(h_q):
            hkv = hq // gqa_ratio
            sc = (self._tail_k[hkv] @ q_np[hq]) * eff_scale
            p = softmax_f64(sc, axis=-1)
            v_ctx = (p.astype(np.float32) @ self._tail_v[hkv]).astype(np.float32)
            logits[hq] = sc
            probs[hq] = p
            out[hq] = (sig_g[hq] * v_ctx) if sig_g is not None else v_ctx
        return logits, probs, out, {"blocks_skipped_pct": 0.0, "dense_fallback_heads_pct": 0.0}

    def memory_bytes(self) -> int:
        """Exact wire byte footprint of committed blocks + FP16 tail buffer."""
        blk_bytes = sum(int(s["wire_bytes"]) for s in self._blocks)
        tail_bytes = 0
        if self._tail_k is not None:
            tail_bytes = int(self._tail_k.size * 2 * 2)  # K + V in FP16/BF16
        return blk_bytes + tail_bytes

    def compression_ratio(self) -> float:
        """Compression ratio relative to uncompressed BF16/FP16 KV cache."""
        if self.seq_len == 0 or self._h_kv is None or self.codec is None:
            return 1.0
        bf16_bytes = self._h_kv * self.seq_len * self.codec.head_dim * 2 * 2
        return float(bf16_bytes) / float(max(self.memory_bytes(), 1))


# =============================================================================
# 6. PURE-NUMPY TURBOQUANT REFERENCE BASELINE (FOR PARITY & BENCHMARKS)
# =============================================================================

def _haar_orthogonal(d: int, rng: np.random.Generator) -> np.ndarray:
    g = rng.standard_normal((d, d), dtype=np.float64)
    q, r = np.linalg.qr(g)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return (q * signs[None, :]).astype(np.float32)


def _lloyd_max_quantize_unit(y_scaled: np.ndarray, bits: int) -> np.ndarray:
    levels = LLOYD_MAX_LEVELS[bits]
    mids = 0.5 * (levels[:-1] + levels[1:])
    idx = np.searchsorted(mids, y_scaled)
    return levels[idx]


class TurboQuantKVCodec:
    """Pure-NumPy reference implementation of TurboQuant (PolarQuant/Lloyd-Max + 1-bit QJL on K)."""

    def __init__(self, bits: int, d: int = DEFAULT_HEAD_DIM, seed: int = 2025) -> None:
        if bits not in (3, 4):
            raise ValueError(f"TurboQuant supports bits in {{3, 4}}, got {bits}")
        self.bits = int(bits)
        self.k_mse_bits = self.bits - 1
        self.d = int(d)
        rng = np.random.default_rng(seed + bits * 17)
        self.pi_k = _haar_orthogonal(self.d, rng)
        self.pi_v = _haar_orthogonal(self.d, rng)
        self.s_qjl = rng.standard_normal((self.d, self.d)).astype(np.float32)

    def compress(self, K: np.ndarray, V: np.ndarray) -> Dict[str, np.ndarray]:
        sqrt_d = math.sqrt(float(self.d))
        k_norm = np.linalg.norm(K, axis=-1, keepdims=True).astype(np.float16).astype(np.float32)
        k_unit = K / np.maximum(k_norm, 1e-7)
        k_rot = (k_unit @ self.pi_k.T) * sqrt_d
        k_rot_q = _lloyd_max_quantize_unit(k_rot, self.k_mse_bits)
        k_mse = ((k_rot_q / sqrt_d) @ self.pi_k) * k_norm

        res = K - k_mse
        res_norm = np.linalg.norm(res, axis=-1, keepdims=True).astype(np.float16).astype(np.float32)
        qjl_signs = np.where((res @ self.s_qjl.T) >= 0.0, 1.0, -1.0).astype(np.int8)

        v_norm = np.linalg.norm(V, axis=-1, keepdims=True).astype(np.float16).astype(np.float32)
        v_unit = V / np.maximum(v_norm, 1e-7)
        v_rot = (v_unit @ self.pi_v.T) * sqrt_d
        v_rot_q = _lloyd_max_quantize_unit(v_rot, self.bits)
        v_hat = ((v_rot_q / sqrt_d) @ self.pi_v) * v_norm

        return {
            "k_mse": k_mse.astype(np.float32),
            "res_norm": res_norm[..., 0].astype(np.float32),
            "qjl_signs": qjl_signs,
            "v_hat": v_hat.astype(np.float32),
        }

    def attend(
        self,
        Q: np.ndarray,
        state: Mapping[str, np.ndarray],
        *,
        gate: Optional[np.ndarray] = None,
        sm_scale: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        qjl_const = math.sqrt(math.pi / 2.0) / float(self.d)
        eff_scale = (1.0 / math.sqrt(float(self.d))) if sm_scale is None else float(sm_scale)
        h_q = int(Q.shape[0])
        h_kv = int(state["k_mse"].shape[0])
        gqa_ratio = h_q // h_kv
        s_len = int(state["k_mse"].shape[1])
        logits = np.empty((h_q, s_len), dtype=np.float32)
        probs = np.empty((h_q, s_len), dtype=np.float64)
        out = np.empty((h_q, self.d), dtype=np.float32)
        sig_g = sigmoid_f32(gate) if gate is not None else None

        for hq in range(h_q):
            hkv = hq // gqa_ratio
            q = Q[hq]
            dot_mse = state["k_mse"][hkv] @ q
            sq = self.s_qjl @ q
            dot_qjl = qjl_const * state["res_norm"][hkv] * (state["qjl_signs"][hkv].astype(np.float32) @ sq)
            s_hat = (dot_mse + dot_qjl) * eff_scale
            p_hat = softmax_f64(s_hat, axis=-1)
            v_ctx = (p_hat.astype(np.float32) @ state["v_hat"][hkv]).astype(np.float32)
            logits[hq] = s_hat
            probs[hq] = p_hat
            out[hq] = (sig_g[hq] * v_ctx) if sig_g is not None else v_ctx
        return logits, probs, out


def exact_fp32_attend(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    *,
    gate: Optional[np.ndarray] = None,
    sm_scale: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact FP32/FP64 reference attention over Q [H_q, D], K/V [H_kv, S, D]."""
    h_q = int(Q.shape[0])
    h_kv = int(K.shape[0])
    gqa_ratio = h_q // h_kv
    s_len = int(K.shape[1])
    d_head = int(K.shape[2])
    eff_scale = (1.0 / math.sqrt(float(d_head))) if sm_scale is None else float(sm_scale)
    logits = np.empty((h_q, s_len), dtype=np.float32)
    probs = np.empty((h_q, s_len), dtype=np.float64)
    out = np.empty((h_q, d_head), dtype=np.float32)
    sig_g = sigmoid_f32(gate) if gate is not None else None

    for hq in range(h_q):
        hkv = hq // gqa_ratio
        s_true = (K[hkv] @ Q[hq]) * eff_scale
        p_true = softmax_f64(s_true, axis=-1)
        v_ctx = (p_true.astype(np.float32) @ V[hkv]).astype(np.float32)
        logits[hq] = s_true
        probs[hq] = p_true
        out[hq] = (sig_g[hq] * v_ctx) if sig_g is not None else v_ctx
    return logits, probs, out
