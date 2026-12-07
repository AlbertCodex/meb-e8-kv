"""Standalone sm_75/sm_80/sm_89 CUDA bridge, wire packer, and pure-NumPy mirror for MEB-E8-KV.

Compiles and loads `meb_e8_kv/csrc/meb_e8_kv.cu` on demand via `nvcc` (no PyTorch C++ headers,
SHA-256 cached, CUDA-Graph safe), verifies C-ABI and <= 32 KB SMEM parity statically without a GPU,
and provides bit-exact wire packers and pure-NumPy reference mirrors.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from .codec import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_HEAD_DIM,
    LLOYD_MAX_LEVELS,
    MEBE8Codec,
    MEBE8Config,
    TurboQuantKVCodec,
    badoiu_clarkson_meb_8step,
    fp16_round_up,
    fwht_block,
    get_e8_catalog,
    is_valid_e8,
    nearest_e8,
    sigmoid_f32,
    softmax_f64,
)


# =============================================================================
# 1. CONSTANTS, WIRE TIERS & C-ABI SPECIFICATIONS
# =============================================================================

LIB_NAME = "meb_e8_kv"
CU_FILENAME = "meb_e8_kv.cu"
SO_FILENAME = "meb_e8_kv.dll" if os.name == "nt" else "meb_e8_kv.so"
DUAL_ARCH_HEADER = "dual_arch.cuh"

H_Q = 16
H_KV = 2
GQA_RATIO = H_Q // H_KV
D_HEAD = DEFAULT_HEAD_DIM
D_V = DEFAULT_HEAD_DIM
LB = DEFAULT_BLOCK_SIZE
SM_SCALE = 1.0 / math.sqrt(float(D_HEAD))

T_TILE = 8
MAX_SPLIT_K = 256
MEB_K_META_BYTES = 400
MU_V_BYTES_PER_BLK = D_HEAD + 2  # 256 B INT8 + 2 B FP16 = 258 B
ACTIVE_V_CUTOFF = 27.6

TAU16_LADDER: Tuple[float, ...] = (
    8.0,
    10.0,
    12.0,
    14.0,
    16.0,
    17.5,
    19.0,
    20.0,
    21.0,
    22.0,
    23.0,
    24.0,
    25.0,
    26.5,
    28.0,
    31.0,
)
RAD_10B_SCALES: np.ndarray = np.array([0.85, 1.38, 1.95, 2.70], dtype=np.float32)
RAD_VOR4_SCALES: np.ndarray = np.array([0.52, 0.82, 1.18, 1.68], dtype=np.float32)
VORONOI_DITHER: np.ndarray = np.array(
    [0.071, -0.053, 0.037, -0.029, 0.023, -0.019, 0.013, -0.011],
    dtype=np.float64,
)

# LLL-reduced unimodular Smith Normal Form basis B of E8 (2 * B exact integers)
E8_SNF_B2: np.ndarray = np.array(
    [
        [0, 4, 0, 0, 0, 0, 0, 0],
        [-2, -2, 2, 2, 0, 0, 0, 0],
        [0, 0, -2, 2, 2, 2, 0, 0],
        [0, 2, 0, -2, 2, 0, 2, 0],
        [0, 0, 2, 2, 0, 0, 0, 0],
        [-2, 0, 0, 0, 2, -2, 2, 0],
        [1, 1, -1, -1, -1, -1, 1, 1],
        [0, -2, 2, 0, 0, 0, 0, 0],
    ],
    dtype=np.int64,
)
E8_SNF_B: np.ndarray = 0.5 * E8_SNF_B2.astype(np.float64)
E8_SNF_BINV2: np.ndarray = np.array(
    [
        [-1, -2, 0, 0, 2, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 2],
        [-1, 0, 0, 0, 2, 0, 0, -2],
        [3, -2, 2, -2, -2, 2, 0, 6],
        [-1, 2, 0, 2, 0, -2, 0, -2],
        [-5, 2, -2, 4, 4, -2, 0, -8],
        [7, 0, 4, -4, -6, 2, 4, 12],
    ],
    dtype=np.int64,
)

_H2 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64)
E8_T_MAT: np.ndarray = np.kron(np.eye(4, dtype=np.float64), _H2)

VORONOI_SCALE_BY_R: Dict[int, float] = {
    3: 0.7022,  # 12b/8D (1.50 b/elem)
    4: 0.9305,  # 16b/8D (2.00 b/elem)
    5: 1.3541,  # 20b/8D (2.50 b/elem)
    6: 1.7942,  # 24b/8D (3.00 b/elem)
    7: 2.3773,  # 28b/8D (3.50 b/elem)
}
RAD2_VOR_SCALE_BY_R: Dict[int, float] = {
    3: 0.7650,  # 14b/8D (1.75 b/elem)
    4: 1.0795,  # 18b/8D (2.25 b/elem)
    5: 1.7100,  # 22b/8D (2.75 b/elem)
    6: 2.1675,  # 26b/8D (3.25 b/elem)
    7: 3.0650,  # 30b/8D (3.75 b/elem)
}

VALID_E8_BITS: Tuple[int, ...] = (10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30)


@dataclass(frozen=True)
class MEBE8CudaTier:
    """Fixed-width wire-format specification for a CUDA MEB-E8-KV tier."""

    key: str
    name: str
    k_bits: int
    v_bits: int

    @property
    def payload_bytes_per_tok_layer(self) -> float:
        return float(H_KV * 4 * (self.k_bits + self.v_bits))

    @property
    def meta_bytes_per_tok_layer(self) -> float:
        return 8.0 + float(H_KV * (MEB_K_META_BYTES + MU_V_BYTES_PER_BLK)) / float(LB)

    @property
    def dynamic_bytes_per_tok_layer(self) -> float:
        return self.payload_bytes_per_tok_layer + self.meta_bytes_per_tok_layer

    @property
    def all_in_bits_per_scalar(self) -> float:
        return (self.dynamic_bytes_per_tok_layer * 8.0) / float(H_KV * (D_HEAD + D_V))

    def vram_mib(self, seq_len: int, n_layers: int = 10) -> float:
        return (float(n_layers) * float(seq_len) * self.dynamic_bytes_per_tok_layer) / (1024.0 ** 2)


MEB_E8_CUDA_TIERS: Dict[str, MEBE8CudaTier] = {
    "meb_e8_1p5b": MEBE8CudaTier("meb_e8_1p5b", "MEB-E8-KV-1.5b (K10/V14)", 10, 14),
    "meb_e8_2p0b": MEBE8CudaTier("meb_e8_2p0b", "MEB-E8-KV-2.0b (K12/V20)", 12, 20),
    "meb_e8_2p0b_sym": MEBE8CudaTier("meb_e8_2p0b_sym", "MEB-E8-KV-2.0b-Sym (K16/V16)", 16, 16),
    "meb_e8_2p0b_rad2": MEBE8CudaTier("meb_e8_2p0b_rad2", "MEB-E8-KV-2.0b-Rad2 (K10/V22)", 10, 22),
    "meb_e8_2p5b": MEBE8CudaTier("meb_e8_2p5b", "MEB-E8-KV-2.5b (K16/V24)", 16, 24),
    "meb_e8_2p5b_rad2": MEBE8CudaTier("meb_e8_2p5b_rad2", "MEB-E8-KV-2.5b-Rad2 (K14/V26)", 14, 26),
    "meb_e8_3p0b": MEBE8CudaTier("meb_e8_3p0b", "MEB-E8-KV-3.0b (K20/V28)", 20, 28),
    "meb_e8_3p0b_rad2": MEBE8CudaTier("meb_e8_3p0b_rad2", "MEB-E8-KV-3.0b-Rad2 (K18/V30)", 18, 30),
}

_C_VP = ctypes.c_void_p
_C_INT = ctypes.c_int
_C_FLT = ctypes.c_float
_C_DBL = ctypes.c_double
_C_I64 = ctypes.c_int64
_C_U64 = ctypes.c_uint64
_C_U32 = ctypes.c_uint32


@dataclass(frozen=True)
class MEBE8FunctionSpec:
    name: str
    argtypes: Tuple[Any, ...]
    restype: Any = _C_INT


MEB_E8_KERNEL_SPECS: Tuple[MEBE8FunctionSpec, ...] = (
    MEBE8FunctionSpec(
        name="v155_meb_e8_stage1_gate",
        argtypes=(_C_VP,) * 8 + (_C_FLT,) + (_C_INT,) * 4 + (_C_VP,) * 11,
        restype=_C_INT,
    ),
    MEBE8FunctionSpec(
        name="v155_meb_e8_stage23_decode",
        argtypes=(_C_VP,) * 15 + (_C_INT,) * 6 + (_C_VP,) * 4,
        restype=_C_INT,
    ),
    MEBE8FunctionSpec(
        name="v155_meb_e8_reduce",
        argtypes=(_C_VP,) * 6 + (_C_INT,) * 2 + (_C_VP,) * 2,
        restype=_C_INT,
    ),
    MEBE8FunctionSpec(
        name="v155_tq_ref_dense_decode",
        argtypes=(_C_VP,) * 7 + (_C_INT,) * 4 + (_C_VP,) * 4,
        restype=_C_INT,
    ),
)

MEB_E8_SPEC_MAP: Dict[str, MEBE8FunctionSpec] = {s.name: s for s in MEB_E8_KERNEL_SPECS}


# =============================================================================
# 2. STATIC C-ABI, SMEM & DUAL-ARCH PARITY VALIDATOR (NO GPU REQUIRED)
# =============================================================================

def _default_csrc_dir() -> Path:
    return Path(__file__).resolve().parent / "csrc"


def _resolve_ext_cache_dir(cache_dir: str | Path | None = None) -> Path:
    if cache_dir is not None and str(cache_dir).strip():
        return Path(str(cache_dir).strip())
    env_val = os.environ.get("MEB_E8_CACHE_DIR", "").strip()
    if env_val:
        return Path(env_val)
    if os.name == "posix":
        return Path("/tmp/meb_e8_kv_cache")
    return Path(tempfile.gettempdir()) / "meb_e8_kv_cache"


def _normalize_arch(arch: str) -> str:
    s = arch.strip().lower().replace(".", "")
    if s.startswith("sm_"):
        return s
    if s.startswith("sm"):
        return f"sm_{s[2:]}"
    if s.isdigit():
        return f"sm_{s}"
    return s


def _c_param_to_ctype(param_decl: str) -> Any:
    cleaned = re.sub(r"//[^\n]*", "", param_decl)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL).strip()
    if "*" in cleaned:
        return _C_VP
    tokens = cleaned.split()
    if not tokens:
        raise ValueError(f"Empty C parameter declaration: {param_decl!r}")
    type_part = " ".join(tokens[:-1]) if len(tokens) > 1 else tokens[0]
    type_part = re.sub(r"\b(const|volatile|__restrict__|restrict)\b", "", type_part).strip()
    if type_part in ("cudaStream_t", "CUstream"):
        return _C_VP
    if type_part == "float":
        return _C_FLT
    if type_part == "double":
        return _C_DBL
    if type_part in ("int64_t", "long long", "ssize_t"):
        return _C_I64
    if type_part in ("uint64_t", "size_t", "unsigned long long"):
        return _C_U64
    if type_part in ("uint32_t", "unsigned int", "unsigned"):
        return _C_U32
    if type_part in ("int", "int32_t", "cudaError_t"):
        return _C_INT
    raise ValueError(f"Unsupported C parameter type {type_part!r} in {param_decl!r}")


def parse_extern_c_signatures(cu_source_text: str) -> Dict[str, MEBE8FunctionSpec]:
    """Parse every extern \"C\" function definition from CUDA source."""
    no_block = re.sub(r"/\*.*?\*/", "", cu_source_text, flags=re.DOTALL)
    no_line = re.sub(r"//[^\n]*", "", no_block)

    specs: Dict[str, MEBE8FunctionSpec] = {}
    for m_blk in re.finditer(r'extern\s+"C"\s*\{', no_line):
        start = m_blk.end()
        depth = 1
        pos = start
        n_len = len(no_line)
        while pos < n_len and depth > 0:
            ch = no_line[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        body = no_line[start : pos - 1]

        fn_re = re.compile(
            r"(?:^|\n)\s*(cudaError_t|int|int32_t|void)\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{",
            flags=re.MULTILINE | re.DOTALL,
        )
        for fm in fn_re.finditer(body):
            ret_s = fm.group(1).strip()
            fn_name = fm.group(2).strip()
            params_raw = fm.group(3).strip()
            restype = None if ret_s == "void" else _C_INT
            if not params_raw or params_raw == "void":
                argtypes: Tuple[Any, ...] = ()
            else:
                parts = [p.strip() for p in params_raw.split(",") if p.strip()]
                argtypes = tuple(_c_param_to_ctype(p) for p in parts)
            specs[fn_name] = MEBE8FunctionSpec(name=fn_name, argtypes=argtypes, restype=restype)
    return specs


@dataclass(frozen=True)
class MEBE8ABIReport:
    ok: bool
    cu_path: Path
    header_present: bool
    includes_dual_arch: bool
    zero_torch_headers: bool
    smem_asserts_ok: bool
    streaming_v4_present: bool
    verified_symbols: Tuple[str, ...]
    mismatches: Tuple[str, ...]


def verify_meb_e8_abi_parity(cu_path: str | Path | None = None) -> MEBE8ABIReport:
    """Validate C-ABI signatures, dual_arch.cuh, zero PyTorch headers, and <= 32 KB SMEM static_asserts."""
    src_path = Path(cu_path) if cu_path is not None else (_default_csrc_dir() / CU_FILENAME)
    header_path = src_path.parent / DUAL_ARCH_HEADER
    mismatches: List[str] = []

    if not src_path.is_file():
        return MEBE8ABIReport(
            ok=False,
            cu_path=src_path,
            header_present=header_path.is_file(),
            includes_dual_arch=False,
            zero_torch_headers=False,
            smem_asserts_ok=False,
            streaming_v4_present=False,
            verified_symbols=(),
            mismatches=(f"Missing CUDA source: {src_path}",),
        )

    header_present = header_path.is_file()
    if not header_present:
        mismatches.append(f"Missing dual-arch header: {header_path}")

    text = src_path.read_text(encoding="utf-8")
    includes_dual_arch = bool(re.search(r'#\s*include\s+"dual_arch\.cuh"', text))
    if not includes_dual_arch:
        mismatches.append('Missing #include "dual_arch.cuh"')

    torch_hit = re.search(r"#\s*include\s*[<\"](torch|ATen|c10)/", text)
    zero_torch_headers = torch_hit is None
    if not zero_torch_headers:
        mismatches.append(f"Forbidden PyTorch header include: {torch_hit.group(0)!r}")

    req_smem_structs = (
        "MebE8Stage1ScanSmem",
        "MebE8Stage1Smem",
        "MebE8Stage23Smem",
        "MebE8ReduceSmem",
        "TqDenseSmem",
    )
    smem_missing = [
        st
        for st in req_smem_structs
        if not re.search(rf"static_assert\s*\(\s*sizeof\s*\(\s*{st}\s*\)\s*<=\s*32768", text)
    ]
    if not re.search(r"static_assert\s*\(\s*sizeof\s*\(\s*MebE8KMeta400\s*\)\s*==\s*400", text):
        smem_missing.append("MebE8KMeta400==400")
    smem_asserts_ok = len(smem_missing) == 0
    if not smem_asserts_ok:
        mismatches.append(f"Missing static_assert(s): {smem_missing}")

    streaming_v4_present = bool(re.search(r"ld\.global\.cs\.v4\.u32", text))
    if not streaming_v4_present:
        mismatches.append("Missing ld.global.cs.v4.u32 streaming load PTX helper")

    for bad_call in ("cudaMalloc", "cudaFree", "cudaDeviceSynchronize", "cudaStreamSynchronize", "malloc("):
        if bad_call in text:
            mismatches.append(f"CUDA-Graph-unsafe call found: {bad_call}")

    parsed = parse_extern_c_signatures(text)
    expected_names = set(MEB_E8_SPEC_MAP.keys())
    parsed_names = set(parsed.keys())
    for missing in sorted(expected_names - parsed_names):
        mismatches.append(f"Missing extern C symbol: {missing}")
    for extra in sorted(parsed_names - expected_names):
        mismatches.append(f"Unbound extra extern C symbol: {extra}")

    verified: List[str] = []
    for name in sorted(expected_names & parsed_names):
        exp = MEB_E8_SPEC_MAP[name]
        got = parsed[name]
        if exp.restype != got.restype:
            mismatches.append(f"{name}: restype mismatch ({exp.restype} vs {got.restype})")
            continue
        if len(exp.argtypes) != len(got.argtypes):
            mismatches.append(f"{name}: arg count mismatch ({len(exp.argtypes)} vs {len(got.argtypes)})")
            continue
        bad = [
            f"arg[{i}]: expected {e.__name__}, got {g.__name__}"
            for i, (e, g) in enumerate(zip(exp.argtypes, got.argtypes))
            if e != g
        ]
        if bad:
            mismatches.append(f"{name}: " + "; ".join(bad))
        else:
            verified.append(name)

    return MEBE8ABIReport(
        ok=(len(mismatches) == 0 and len(verified) == len(MEB_E8_SPEC_MAP)),
        cu_path=src_path,
        header_present=header_present,
        includes_dual_arch=includes_dual_arch,
        zero_torch_headers=zero_torch_headers,
        smem_asserts_ok=smem_asserts_ok,
        streaming_v4_present=streaming_v4_present,
        verified_symbols=tuple(verified),
        mismatches=tuple(mismatches),
    )


# =============================================================================
# 3. ON-DEMAND NVCC JIT COMPILER & SHA-256 CACHED CTYPES LOADER
# =============================================================================

def build_meb_e8_compile_command(
    *,
    arch: str = "sm_75",
    cu_path: Path,
    output_so: Path,
    csrc_dir: Path | None = None,
    nvcc_bin: str = "nvcc",
) -> List[str]:
    inc_dir = cu_path.parent if csrc_dir is None else csrc_dir
    cmd = [
        nvcc_bin,
        "-O3",
        "-std=c++17",
        f"-arch={_normalize_arch(arch)}",
        f"-I{inc_dir}",
        "--shared",
    ]
    if os.name == "posix":
        cmd.extend(["-Xcompiler", "-fPIC"])
    cmd.extend([str(cu_path), "-o", str(output_so)])
    return cmd


def _source_digest(csrc_dir: Path, arch: str) -> str:
    h = hashlib.sha256()
    h.update(_normalize_arch(arch).encode("utf-8"))
    for fname in (CU_FILENAME, DUAL_ARCH_HEADER):
        p = csrc_dir / fname
        if p.is_file():
            h.update(fname.encode("utf-8"))
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


@dataclass
class LoadedMEBE8Library:
    so_path: Path
    cdll: Any
    compile_sec: float = 0.0
    from_cache: bool = False
    symbols: Dict[str, Any] = field(default_factory=dict)

    def __getattr__(self, name: str) -> Any:
        syms = object.__getattribute__(self, "symbols")
        if name in syms:
            return syms[name]
        raise AttributeError(f"Library {LIB_NAME!r} has no symbol {name!r}")


def compile_meb_e8_library(
    *,
    arch: str = "sm_75",
    csrc_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    force: bool = False,
    timeout_sec: float = 120.0,
) -> Tuple[Path, float, bool]:
    """Compile meb_e8_kv.cu -> (so_path, compile_sec, from_cache)."""
    eff_arch = _normalize_arch(arch)
    src_dir = _default_csrc_dir() if csrc_dir is None else Path(csrc_dir)
    cu_path = src_dir / CU_FILENAME
    if not cu_path.is_file():
        raise FileNotFoundError(f"CUDA source not found: {cu_path}")

    out_dir = _resolve_ext_cache_dir(cache_dir) / eff_arch
    out_dir.mkdir(parents=True, exist_ok=True)
    out_so = out_dir / SO_FILENAME
    stamp_path = out_dir / f"{LIB_NAME}.sha256"
    digest = _source_digest(src_dir, eff_arch)

    if (not force) and out_so.is_file() and stamp_path.is_file():
        if stamp_path.read_text(encoding="utf-8").strip() == digest:
            return out_so, 0.0, True

    nvcc_bin = shutil.which("nvcc")
    if not nvcc_bin:
        raise RuntimeError(f"nvcc not found in PATH; cannot compile {SO_FILENAME}")

    cmd = build_meb_e8_compile_command(
        arch=eff_arch, cu_path=cu_path, output_so=out_so, csrc_dir=src_dir, nvcc_bin=nvcc_bin
    )
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0 or not out_so.is_file():
        tail = (proc.stderr or proc.stdout or f"nvcc rc={proc.returncode}")[-1200:]
        raise RuntimeError(f"nvcc failed for {CU_FILENAME} ({eff_arch}): {tail}")

    stamp_path.write_text(digest, encoding="utf-8")
    return out_so, elapsed, False


def load_meb_e8_library(
    *,
    arch: str = "sm_75",
    csrc_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    force: bool = False,
) -> LoadedMEBE8Library:
    so_path, compile_sec, from_cache = compile_meb_e8_library(
        arch=arch, csrc_dir=csrc_dir, cache_dir=cache_dir, force=force
    )
    cdll_obj = ctypes.CDLL(str(so_path))
    symbols: Dict[str, Any] = {}
    for spec in MEB_E8_KERNEL_SPECS:
        fn = getattr(cdll_obj, spec.name)
        fn.argtypes = list(spec.argtypes)
        fn.restype = spec.restype
        symbols[spec.name] = fn
    return LoadedMEBE8Library(
        so_path=so_path,
        cdll=cdll_obj,
        compile_sec=compile_sec,
        from_cache=from_cache,
        symbols=symbols,
    )


# =============================================================================
# 4. E8 VORONOI / LUT ENCODERS & DECODERS (BIT-EXACT MIRROR OF CUDA)
# =============================================================================

_E8_8B_CACHE: Optional[Tuple[np.ndarray, np.ndarray]] = None
_E8_12B_CACHE: Optional[Tuple[np.ndarray, np.ndarray]] = None


def _pack_8x4b_e8_u32(q_arr: np.ndarray) -> np.ndarray:
    """Pack [..., 8] E8 vectors (2*q in [-8..+7]) into uint32 (8 offset-INT4 nibbles)."""
    q2 = np.rint(2.0 * q_arr).astype(np.int64)
    if q2.size > 0 and (int(q2.min()) < -8 or int(q2.max()) > 7):
        raise ValueError(f"2*q out of signed int4 range [-8..7]: [{q2.min()}, {q2.max()}]")
    nib = (q2 + 8).astype(np.uint32)
    out = np.zeros(q_arr.shape[:-1], dtype=np.uint32)
    for i in range(8):
        out |= (nib[..., i] & np.uint32(0x0F)) << np.uint32(i * 4)
    return out


def _unpack_8x4b_e8_u32(packed: np.ndarray) -> np.ndarray:
    """Exact inverse of _pack_8x4b_e8_u32 -> [..., 8] float32 E8 vectors."""
    out = np.empty(packed.shape + (8,), dtype=np.float32)
    for i in range(8):
        nib = ((packed >> np.uint32(i * 4)) & np.uint32(0x0F)).astype(np.int32) - 8
        out[..., i] = nib.astype(np.float32) * np.float32(0.5)
    return out


def build_e8_8b_lut_u32() -> Tuple[np.ndarray, np.ndarray]:
    """Return (lut_u32 [256], pts_f32 [256, 8]): 1 zero + 240 E8 roots + 15 shell-2 axis vectors."""
    global _E8_8B_CACHE
    if _E8_8B_CACHE is not None:
        return _E8_8B_CACHE
    cat = get_e8_catalog(max_m=2)
    pts = [np.zeros(8, dtype=np.float64)]
    for idx in range(240):
        pts.append(cat.unpack_point(1, idx))
    for i in range(7):
        v = np.zeros(8, dtype=np.float64)
        v[i] = 2.0
        pts.append(v)
        v2 = np.zeros(8, dtype=np.float64)
        v2[i] = -2.0
        pts.append(v2)
    v7 = np.zeros(8, dtype=np.float64)
    v7[7] = 2.0
    pts.append(v7)
    arr = np.asarray(pts, dtype=np.float64)
    assert arr.shape == (256, 8) and is_valid_e8(arr)
    lut_u32 = _pack_8x4b_e8_u32(arr)
    _E8_8B_CACHE = (lut_u32, arr.astype(np.float32))
    return _E8_8B_CACHE


def decode_e8_voronoi_np(vcodes: np.ndarray, r: int, *, use_fp32_mirror: bool = True) -> np.ndarray:
    """Vectorized exact mirror of CUDA decode_e8_voronoi_unit(vcode, r) -> [..., 8] float32."""
    orig_shape = vcodes.shape
    vc = np.asarray(vcodes, dtype=np.uint32).reshape(-1)
    k = r // 2
    odd = r & 1
    bw0 = k
    bw1 = k + odd
    m0 = np.uint32((1 << bw0) - 1)
    m1 = np.uint32((1 << bw1) - 1)
    dtype = np.float32 if use_fp32_mirror else np.float64

    u0 = ((vc >> np.uint32(0 * bw0)) & m0).astype(dtype)
    u1 = ((vc >> np.uint32(1 * bw0)) & m0).astype(dtype)
    u2 = ((vc >> np.uint32(2 * bw0)) & m0).astype(dtype)
    u3 = ((vc >> np.uint32(3 * bw0)) & m0).astype(dtype)
    o4 = 4 * bw0
    u4 = ((vc >> np.uint32(o4 + 0 * bw1)) & m1).astype(dtype)
    u5 = ((vc >> np.uint32(o4 + 1 * bw1)) & m1).astype(dtype)
    u6 = ((vc >> np.uint32(o4 + 2 * bw1)) & m1).astype(dtype)
    u7 = ((vc >> np.uint32(o4 + 3 * bw1)) & m1).astype(dtype)

    h6 = dtype(0.5) * u6
    y = np.stack(
        [
            -u1 - u5 + h6,
            dtype(2.0) * u0 - u1 + u3 - u7 + h6,
            u1 - u2 + u4 + u7 - h6,
            u1 + u2 - u3 + u4 - h6,
            u2 + u3 + u5 - h6,
            u2 - u5 - h6,
            u3 + u5 + h6,
            h6,
        ],
        axis=-1,
    )

    dith = VORONOI_DITHER.astype(dtype)
    sc2 = dtype(1 << k)
    if odd == 0:
        arg = (y - dith[None, :]) * dtype(1.0 / float(1 << k))
        z = nearest_e8(arg.astype(np.float64)).astype(dtype)
        q = y - sc2 * z
    else:
        inv_2sc2 = dtype(0.5 / float(1 << k))
        ym = y - dith[None, :]
        arg = np.empty_like(ym)
        for p in range(4):
            a = ym[:, 2 * p]
            b = ym[:, 2 * p + 1]
            arg[:, 2 * p] = (a + b) * inv_2sc2
            arg[:, 2 * p + 1] = (a - b) * inv_2sc2
        z = nearest_e8(arg.astype(np.float64)).astype(dtype)
        q = np.empty_like(y)
        for p in range(4):
            za = z[:, 2 * p]
            zb = z[:, 2 * p + 1]
            q[:, 2 * p] = y[:, 2 * p] - sc2 * (za + zb)
            q[:, 2 * p + 1] = y[:, 2 * p + 1] - sc2 * (za - zb)
    return q.astype(np.float32).reshape(orig_shape + (8,))


def build_e8_12b_lut_u32() -> Tuple[np.ndarray, np.ndarray]:
    """Return (lut_u32 [4096], pts_f32 [4096, 8]) for E8 / T^3 E8 (16 KB SMEM LUT)."""
    global _E8_12B_CACHE
    if _E8_12B_CACHE is not None:
        return _E8_12B_CACHE
    codes = np.arange(4096, dtype=np.uint32)
    pts_f32 = decode_e8_voronoi_np(codes, 3, use_fp32_mirror=False)
    lut_u32 = _pack_8x4b_e8_u32(pts_f32.astype(np.float64))
    _E8_12B_CACHE = (lut_u32, pts_f32)
    return _E8_12B_CACHE


def _encode_voronoi_e8_points(q: np.ndarray, r: int) -> np.ndarray:
    k = r // 2
    odd = r & 1
    bw0 = k
    bw1 = k + odd
    q2 = np.rint(2.0 * q).astype(np.int64)
    u_raw = (q2 @ E8_SNF_BINV2) // 4
    codes = np.zeros(q.shape[0], dtype=np.uint32)
    sh = 0
    for i in range(8):
        bw = bw0 if i < 4 else bw1
        mask = (1 << bw) - 1
        codes |= (u_raw[:, i] & mask).astype(np.uint32) << np.uint32(sh)
        sh += bw
    return codes


def quantize_and_encode_e8_8d(x8: np.ndarray, bits: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """Quantize [N, 8] normalized vectors to fixed-width `bits`-wide E8 codes."""
    if bits not in VALID_E8_BITS:
        raise ValueError(f"Unsupported E8 bit width {bits}; valid={VALID_E8_BITS}")
    x64 = np.asarray(x8, dtype=np.float64)
    n = x64.shape[0]

    if bits == 10:
        _, pts_256 = build_e8_8b_lut_u32()
        roots = pts_256[1:241].astype(np.float64)
        c_cands = RAD_10B_SCALES.astype(np.float64)
        dots = x64 @ roots.T
        best_j = np.argmax(dots, axis=-1)
        best_v = roots[best_j]
        best_proj = dots[np.arange(n), best_j] * 0.5
        idx_c = np.argmin(np.abs(best_proj[:, None] - c_cands[None, :]), axis=-1)
        q_out = best_v * c_cands[idx_c][:, None]
        err_v = np.sum((x64 - q_out) ** 2, axis=-1)
        err_0 = np.sum(x64 ** 2, axis=-1)
        is_zero = err_0 < err_v
        q_out[is_zero] = 0.0
        idx8 = np.where(is_zero, 0, best_j + 1).astype(np.uint32)
        rad2 = np.where(is_zero, 0, idx_c).astype(np.uint32)
        codes = idx8 | (rad2 << np.uint32(8))
        return codes, q_out, 1.0

    has_rad2 = (bits & 3) == 2
    vor_bits = bits - 2 if has_rad2 else bits
    r = vor_bits // 4
    k = r // 2
    sc2 = float(1 << k)
    s_inv = ((1.0 / sc2) * np.eye(8)) if (r % 2 == 0) else ((1.0 / (2.0 * sc2)) * E8_T_MAT)

    def _quant_vor_single(x_in: np.ndarray, s_lat: float) -> Tuple[np.ndarray, np.ndarray]:
        y = x_in * s_lat
        q = nearest_e8(y)
        z = nearest_e8((q - VORONOI_DITHER) @ s_inv.T)
        bad = np.any(z != 0, axis=-1)
        if np.any(bad):
            yb = y[bad]
            lo = np.zeros(yb.shape[0], dtype=np.float64)
            hi = np.ones(yb.shape[0], dtype=np.float64)
            qb = np.zeros_like(yb)
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                qm = nearest_e8(yb * mid[:, None])
                ok = np.all(nearest_e8((qm - VORONOI_DITHER) @ s_inv.T) == 0, axis=-1)
                qb[ok] = qm[ok]
                lo = np.where(ok, mid, lo)
                hi = np.where(ok, hi, mid)
            q[bad] = qb
        vcodes = _encode_voronoi_e8_points(q, r)
        return vcodes, q

    if not has_rad2:
        s_lat = VORONOI_SCALE_BY_R[r]
        vcodes, q_lat = _quant_vor_single(x64, s_lat)
        return vcodes, q_lat / s_lat, s_lat

    s_base = RAD2_VOR_SCALE_BY_R[r]
    scales4 = RAD_VOR4_SCALES.astype(np.float64)
    best_err = np.full(n, 1e30, dtype=np.float64)
    best_q = np.zeros((n, 8), dtype=np.float64)
    best_vc = np.zeros(n, dtype=np.uint32)
    best_rad = np.zeros(n, dtype=np.uint32)

    for ri, sc in enumerate(scales4):
        vc_c, q_lat_c = _quant_vor_single(x64 / sc, s_base)
        q_rec_c = q_lat_c * (sc / s_base)
        e_c = np.sum((x64 - q_rec_c) ** 2, axis=-1)
        take = e_c < best_err
        best_err[take] = e_c[take]
        best_q[take] = q_rec_c[take]
        best_vc[take] = vc_c[take]
        best_rad[take] = np.uint32(ri)

    codes = best_vc | (best_rad << np.uint32(vor_bits))
    return codes, best_q, s_base


def pack_e8_codes_32xB_to_u32(codes_32: np.ndarray, bits: int) -> np.ndarray:
    """Pack [..., 32] bits-wide uint32 codes into [..., bits] uint32 words."""
    orig = codes_32.shape[:-1]
    c = np.asarray(codes_32, dtype=np.uint32).reshape(-1, 32)
    n = c.shape[0]
    out = np.zeros((n, bits), dtype=np.uint32)
    mask = np.uint32((1 << bits) - 1)
    for lane in range(32):
        bit_pos = lane * bits
        w0 = bit_pos >> 5
        sh = bit_pos & 31
        val = c[:, lane] & mask
        out[:, w0] |= val << np.uint32(sh)
        if sh + bits > 32:
            out[:, w0 + 1] |= val >> np.uint32(32 - sh)
    return out.reshape(orig + (bits,))


def unpack_e8_codes_u32_to_32xB(words: np.ndarray, bits: int) -> np.ndarray:
    """Exact inverse of pack_e8_codes_32xB_to_u32 -> [..., 32] uint32 codes."""
    orig = words.shape[:-1]
    w = np.asarray(words, dtype=np.uint32).reshape(-1, bits)
    n = w.shape[0]
    out = np.empty((n, 32), dtype=np.uint32)
    mask = np.uint32((1 << bits) - 1)
    for lane in range(32):
        bit_pos = lane * bits
        w0 = bit_pos >> 5
        sh = bit_pos & 31
        code = w[:, w0] >> np.uint32(sh)
        if sh + bits > 32:
            code |= w[:, w0 + 1] << np.uint32(32 - sh)
        out[:, lane] = code & mask
    return out.reshape(orig + (32,))


def decode_e8_packed_tokens_np(
    words_u32: np.ndarray,
    scales_f16: np.ndarray,
    bits: int,
) -> np.ndarray:
    """Decode [..., bits] packed uint32 tokens + [...] FP16 scales -> [..., 256] float32 residuals."""
    codes = unpack_e8_codes_u32_to_32xB(words_u32, bits)
    sc = np.asarray(scales_f16, dtype=np.float16).astype(np.float32)

    if bits == 10:
        lut8_u32, _ = build_e8_8b_lut_u32()
        pts8 = _unpack_8x4b_e8_u32(lut8_u32)
        idx8 = codes & np.uint32(0xFF)
        rad = (codes >> np.uint32(8)) & np.uint32(3)
        q8 = pts8[idx8] * RAD_10B_SCALES[rad][..., None]
        res = q8 * sc[..., None, None]
        return res.reshape(sc.shape + (D_HEAD,)).astype(np.float32)

    has_rad2 = (bits & 3) == 2
    vor_bits = bits - 2 if has_rad2 else bits
    r = vor_bits // 4
    vcod = codes & np.uint32((1 << vor_bits) - 1)
    if vor_bits == 12:
        lut12_u32, _ = build_e8_12b_lut_u32()
        pts12 = _unpack_8x4b_e8_u32(lut12_u32)
        q8 = pts12[vcod]
    else:
        q8 = decode_e8_voronoi_np(vcod, r, use_fp32_mirror=True)
    if has_rad2:
        rad = (codes >> np.uint32(vor_bits)) & np.uint32(3)
        q8 = q8 * RAD_VOR4_SCALES[rad][..., None]
    res = q8 * sc[..., None, None]
    return res.reshape(sc.shape + (D_HEAD,)).astype(np.float32)


# =============================================================================
# 5. BIJECTIVE GPU LAYOUT PACKERS
# =============================================================================

def _quant_sym_i8_with_scale(v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    v64 = np.asarray(v, dtype=np.float64)
    mx = np.maximum(np.max(np.abs(v64), axis=-1, keepdims=True), 1e-7)
    sc_f16 = np.maximum((mx / 127.0).astype(np.float16), np.float16(1e-4))
    sc_f64 = sc_f16.astype(np.float64)
    q = np.clip(np.rint(v64 / sc_f64), -127, 127).astype(np.int8)
    deq = q.astype(np.float32) * sc_f16.astype(np.float32)
    return q, sc_f16[..., 0], deq


def _quant_sym_i4_with_scale(v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    v64 = np.asarray(v, dtype=np.float64)
    mx = np.maximum(np.max(np.abs(v64), axis=-1, keepdims=True), 1e-7)
    sc_f16 = np.maximum((mx / 7.0).astype(np.float16), np.float16(1e-4))
    sc_f64 = sc_f16.astype(np.float64)
    q = np.clip(np.rint(v64 / sc_f64), -7, 7).astype(np.int32)
    nib = (q + 8).astype(np.uint8)
    packed = (nib[..., 0::2] | (nib[..., 1::2] << np.uint8(4))).astype(np.uint8)
    deq = q.astype(np.float32) * sc_f16.astype(np.float32)
    return packed, sc_f16[..., 0], deq


def pack_meb_k_meta_400(
    mu_k_i8: np.ndarray,
    delta_bc_i4: np.ndarray,
    sc_mu_k: np.ndarray,
    sc_delta_bc: np.ndarray,
    r_full: np.ndarray,
    r_lo128: np.ndarray,
    r_hi128: np.ndarray,
    r_qjl: np.ndarray | None = None,
    flags: np.ndarray | None = None,
) -> np.ndarray:
    """Pack exact 400-byte MebE8KMeta400 struct array [H_KV, nb, 400] uint8."""
    hkv, nb, dim = mu_k_i8.shape
    assert dim == D_HEAD and delta_bc_i4.shape == (hkv, nb, D_HEAD // 2)
    buf = np.zeros((hkv, nb, MEB_K_META_BYTES), dtype=np.uint8)
    buf[:, :, 0:256] = mu_k_i8.view(np.uint8)
    buf[:, :, 256:384] = delta_bc_i4

    rq = np.zeros((hkv, nb), dtype=np.float16) if r_qjl is None else np.asarray(r_qjl, dtype=np.float16)
    fl = np.zeros((hkv, nb), dtype=np.uint16) if flags is None else np.asarray(flags, dtype=np.uint16)
    fl[:, 0] |= np.uint16(1)

    buf[:, :, 384:386] = np.asarray(sc_mu_k, dtype=np.float16).view(np.uint8).reshape(hkv, nb, 2)
    buf[:, :, 386:388] = np.asarray(sc_delta_bc, dtype=np.float16).view(np.uint8).reshape(hkv, nb, 2)
    buf[:, :, 388:390] = np.asarray(r_full, dtype=np.float16).view(np.uint8).reshape(hkv, nb, 2)
    buf[:, :, 390:392] = np.asarray(r_lo128, dtype=np.float16).view(np.uint8).reshape(hkv, nb, 2)
    buf[:, :, 392:394] = np.asarray(r_hi128, dtype=np.float16).view(np.uint8).reshape(hkv, nb, 2)
    buf[:, :, 394:396] = rq.view(np.uint8).reshape(hkv, nb, 2)
    buf[:, :, 396:398] = fl.view(np.uint8).reshape(hkv, nb, 2)
    return np.ascontiguousarray(buf)


def unpack_meb_k_meta_400(meta_u8: np.ndarray) -> Dict[str, np.ndarray]:
    """Exact unpack of [H_KV, nb, 400] uint8 MebE8KMeta400."""
    hkv, nb, sz = meta_u8.shape
    assert sz == MEB_K_META_BYTES
    mu_k_i8 = np.ascontiguousarray(meta_u8[:, :, 0:256]).view(np.int8)
    delta_i4 = np.ascontiguousarray(meta_u8[:, :, 256:384])
    sc_mu_k = np.ascontiguousarray(meta_u8[:, :, 384:386]).view(np.float16).reshape(hkv, nb)
    sc_delta = np.ascontiguousarray(meta_u8[:, :, 386:388]).view(np.float16).reshape(hkv, nb)
    r_full = np.ascontiguousarray(meta_u8[:, :, 388:390]).view(np.float16).reshape(hkv, nb)
    r_lo = np.ascontiguousarray(meta_u8[:, :, 390:392]).view(np.float16).reshape(hkv, nb)
    r_hi = np.ascontiguousarray(meta_u8[:, :, 392:394]).view(np.float16).reshape(hkv, nb)
    r_qjl = np.ascontiguousarray(meta_u8[:, :, 394:396]).view(np.float16).reshape(hkv, nb)
    flags = np.ascontiguousarray(meta_u8[:, :, 396:398]).view(np.uint16).reshape(hkv, nb)

    mu_k_f32 = mu_k_i8.astype(np.float32) * sc_mu_k.astype(np.float32)[:, :, None]
    d_lo = (delta_i4 & np.uint8(0x0F)).astype(np.int32) - 8
    d_hi = ((delta_i4 >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int32) - 8
    d_full = np.empty((hkv, nb, D_HEAD), dtype=np.float32)
    d_full[:, :, 0::2] = d_lo.astype(np.float32)
    d_full[:, :, 1::2] = d_hi.astype(np.float32)
    c_meb_f32 = mu_k_f32 + d_full * sc_delta.astype(np.float32)[:, :, None]

    return {
        "mu_k_i8": mu_k_i8,
        "delta_bc_i4": delta_i4,
        "sc_mu_k": sc_mu_k,
        "sc_delta_bc": sc_delta,
        "r_full": r_full,
        "r_lo128": r_lo,
        "r_hi128": r_hi,
        "r_qjl": r_qjl,
        "flags": flags,
        "mu_k_f32": mu_k_f32,
        "c_meb_f32": c_meb_f32,
    }


def pack_meb_e8_cuda_layout(
    K: np.ndarray,
    V: np.ndarray,
    *,
    tier_key: str = "meb_e8_2p0b",
    k_bits: int | None = None,
    v_bits: int | None = None,
    seed: int = 155,
    codec: MEBE8Codec | None = None,
) -> Dict[str, Any]:
    """Pack (K, V) [H_KV, S, 256] into exact meb_e8_kv.cu GPU wire layout + Badoiu-Clarkson MEB."""
    tier = MEB_E8_CUDA_TIERS.get(tier_key)
    kb = int(k_bits if k_bits is not None else (tier.k_bits if tier is not None else 12))
    vb = int(v_bits if v_bits is not None else (tier.v_bits if tier is not None else 20))
    if kb not in VALID_E8_BITS or vb not in VALID_E8_BITS:
        raise ValueError(f"Invalid (k_bits={kb}, v_bits={vb}); must be in {VALID_E8_BITS}")

    hkv, seq_len, dim = K.shape
    if hkv != H_KV or dim != D_HEAD or seq_len % LB != 0:
        raise ValueError(f"CUDA kernel requires [H_KV={H_KV}, S%128==0, D={D_HEAD}], got {K.shape}")
    nb = seq_len // LB

    if codec is None:
        cfg = MEBE8Config(
            bits=0.5 * (float(kb) + float(vb)) / 8.0,
            k_bits=float(kb) / 8.0,
            v_bits=float(vb) / 8.0,
            head_dim=D_HEAD,
            block_size=LB,
            seed=seed,
        )
        codec = MEBE8Codec(cfg)

    k_rot = codec.rotate_k(K)
    v_rot = codec.rotate_v(V)

    def _pack_tensor(
        x_rot: np.ndarray, bits: int, scale_mode: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xb = x_rot.reshape(hkv, nb, LB, dim)
        mu_i8, sc_mu_f16, mu_f32 = _quant_sym_i8_with_scale(np.mean(xb, axis=2))
        res = (xb - mu_f32[:, :, None, :].astype(np.float64)).reshape(hkv, seq_len, dim)
        rms = np.sqrt(np.mean(res * res, axis=-1, keepdims=True) + 1e-12)
        rms_q = np.maximum(rms.astype(np.float16).astype(np.float64), 1e-7)
        x8 = (res / rms_q).reshape(-1, 8)
        codes_8d, q_unit, s_div = quantize_and_encode_e8_8d(x8, bits)
        q_tok = q_unit.reshape(hkv, seq_len, dim)

        dot_rq = np.sum(res * q_tok, axis=-1, keepdims=True)
        n2_r = np.sum(res * res, axis=-1, keepdims=True)
        n2_q = np.sum(q_tok * q_tok, axis=-1, keepdims=True)
        if scale_mode == "mmse":
            alpha = dot_rq / np.maximum(n2_q, 1e-12)
        else:
            al_n = np.sqrt(n2_r / np.maximum(n2_q, 1e-12))
            al_u = np.where(dot_rq > 1e-8 * n2_r, n2_r / np.maximum(dot_rq, 1e-12), al_n)
            alpha = np.clip(al_u, 0.0, 1.35 * al_n)

        eff_sc_f16 = (alpha[..., 0] / float(s_div)).astype(np.float16)
        codes_u32 = pack_e8_codes_32xB_to_u32(codes_8d.reshape(hkv, seq_len, 32), bits)
        dec_res = decode_e8_packed_tokens_np(codes_u32, eff_sc_f16, bits)
        rec_rot = (dec_res.reshape(hkv, nb, LB, dim) + mu_f32[:, :, None, :]).reshape(hkv, seq_len, dim).astype(np.float32)
        return codes_u32, eff_sc_f16, mu_i8, sc_mu_f16, rec_rot

    k_codes_u32, k_scales_f16, mu_k_i8, sc_mu_k_f16, k_hat_rot = _pack_tensor(k_rot, kb, "unbiased")
    v_codes_u32, v_scales_f16, mu_v_i8, sc_mu_v_f16, v_hat_rot = _pack_tensor(v_rot, vb, "mmse")

    half_d = D_HEAD // 2
    mu_k_f32 = mu_k_i8.astype(np.float32) * sc_mu_k_f16.astype(np.float32)[:, :, None]
    delta_bc_i4 = np.empty((hkv, nb, D_HEAD // 2), dtype=np.uint8)
    sc_delta_bc = np.empty((hkv, nb), dtype=np.float16)
    r_full = np.empty((hkv, nb), dtype=np.float16)
    r_lo = np.empty((hkv, nb), dtype=np.float16)
    r_hi = np.empty((hkv, nb), dtype=np.float16)
    meb_c_q = np.empty((hkv, nb, D_HEAD), dtype=np.float32)

    for h in range(hkv):
        kb_blk = k_hat_rot[h].reshape(nb, LB, D_HEAD)
        c_bc = badoiu_clarkson_meb_8step(kb_blk)
        d_pk, d_sc, d_deq = _quant_sym_i4_with_scale(c_bc - mu_k_f32[h])
        delta_bc_i4[h] = d_pk
        sc_delta_bc[h] = d_sc
        c_q = (mu_k_f32[h] + d_deq).astype(np.float32)
        meb_c_q[h] = c_q
        diff = kb_blk.astype(np.float64) - c_q[:, None, :].astype(np.float64)
        d2_lo = np.sum(diff[:, :, :half_d] ** 2, axis=2)
        d2_hi = np.sum(diff[:, :, half_d:] ** 2, axis=2)
        r_full[h] = fp16_round_up(np.sqrt(np.max(d2_lo + d2_hi, axis=1)).astype(np.float32) * 1.0002)
        r_lo[h] = fp16_round_up(np.sqrt(np.max(d2_lo, axis=1)).astype(np.float32) * 1.0002)
        r_hi[h] = fp16_round_up(np.sqrt(np.max(d2_hi, axis=1)).astype(np.float32) * 1.0002)

    meb_k_meta_u8 = pack_meb_k_meta_400(
        mu_k_i8, delta_bc_i4, sc_mu_k_f16, sc_delta_bc, r_full, r_lo, r_hi
    )
    mu_v_f32 = mu_v_i8.astype(np.float32) * sc_mu_v_f16.astype(np.float32)[:, :, None]

    codec_state = {
        "h_kv": hkv,
        "seq_len": seq_len,
        "head_dim": D_HEAD,
        "padded_dim": D_HEAD,
        "block_size": LB,
        "k_hat_rot": k_hat_rot,
        "v_hat_rot": v_hat_rot,
        "mu_k_q": mu_k_f32,
        "mu_v_q": mu_v_f32,
        "qjl_signs": None,
        "qjl_res_norm": None,
        "meb_c_q": meb_c_q,
        "meb_r_full": r_full,
        "meb_r_lo": r_lo,
        "meb_r_hi": r_hi,
        "meb_r_qjl": None,
        "n_blocks": nb,
    }

    return {
        "tier_key": tier_key,
        "k_bits": kb,
        "v_bits": vb,
        "seq_len": seq_len,
        "n_blocks": nb,
        "meb_k_meta_u8": meb_k_meta_u8,
        "mu_v_i8": np.ascontiguousarray(mu_v_i8),
        "sc_mu_v_f16": np.ascontiguousarray(sc_mu_v_f16),
        "k_codes_u32": np.ascontiguousarray(k_codes_u32),
        "k_scales_f16": np.ascontiguousarray(k_scales_f16),
        "v_codes_u32": np.ascontiguousarray(v_codes_u32),
        "v_scales_f16": np.ascontiguousarray(v_scales_f16),
        "k_s1": codec.k_s1.astype(np.float32),
        "k_s2": codec.k_s2.astype(np.float32),
        "v_s1": codec.v_s1.astype(np.float32),
        "v_s2": codec.v_s2.astype(np.float32),
        "codec": codec,
        "codec_state": codec_state,
    }


def unpack_meb_e8_cuda_layout(packed: Mapping[str, Any]) -> Dict[str, Any]:
    """Bijectively unpack GPU wire buffers back into MEBE8Codec-compatible state."""
    kb = int(packed["k_bits"])
    vb = int(packed["v_bits"])
    meta = unpack_meb_k_meta_400(packed["meb_k_meta_u8"])
    hkv, nb, _ = meta["mu_k_f32"].shape
    seq_len = nb * LB

    k_res = decode_e8_packed_tokens_np(packed["k_codes_u32"], packed["k_scales_f16"], kb)
    v_res = decode_e8_packed_tokens_np(packed["v_codes_u32"], packed["v_scales_f16"], vb)
    mu_v_f32 = packed["mu_v_i8"].astype(np.float32) * packed["sc_mu_v_f16"].astype(np.float32)[:, :, None]

    k_hat_rot = (k_res.reshape(hkv, nb, LB, D_HEAD) + meta["mu_k_f32"][:, :, None, :]).reshape(hkv, seq_len, D_HEAD)
    v_hat_rot = (v_res.reshape(hkv, nb, LB, D_HEAD) + mu_v_f32[:, :, None, :]).reshape(hkv, seq_len, D_HEAD)

    return {
        "h_kv": hkv,
        "seq_len": seq_len,
        "head_dim": D_HEAD,
        "padded_dim": D_HEAD,
        "block_size": LB,
        "k_hat_rot": k_hat_rot.astype(np.float32),
        "v_hat_rot": v_hat_rot.astype(np.float32),
        "mu_k_q": meta["mu_k_f32"],
        "mu_v_q": mu_v_f32,
        "qjl_signs": None,
        "qjl_res_norm": None,
        "meb_c_q": meta["c_meb_f32"],
        "meb_r_full": meta["r_full"],
        "meb_r_lo": meta["r_lo128"],
        "meb_r_hi": meta["r_hi128"],
        "meb_r_qjl": None,
        "n_blocks": nb,
    }


def _pack_tq_indices_to_u32(idx: np.ndarray, bits_per_elem: int) -> np.ndarray:
    hkv, s, dim = idx.shape
    assert dim == D_HEAD and bits_per_elem in (2, 3, 4)
    g = idx.reshape(hkv, s, 32, 8).astype(np.uint32)
    if bits_per_elem == 2:
        u16 = np.zeros((hkv, s, 32), dtype=np.uint32)
        for i in range(8):
            u16 |= (g[..., i] & np.uint32(3)) << np.uint32(i * 2)
        out = u16[:, :, 0::2] | (u16[:, :, 1::2] << np.uint32(16))
        return np.ascontiguousarray(out)
    if bits_per_elem == 4:
        out = np.zeros((hkv, s, 32), dtype=np.uint32)
        for i in range(8):
            out |= (g[..., i] & np.uint32(0x0F)) << np.uint32(i * 4)
        return np.ascontiguousarray(out)
    u24 = np.zeros((hkv, s, 32), dtype=np.uint32)
    for i in range(8):
        u24 |= (g[..., i] & np.uint32(7)) << np.uint32(i * 3)
    out = np.zeros((hkv, s, 24), dtype=np.uint32)
    for lane in range(32):
        bit_pos = lane * 24
        w0 = bit_pos >> 5
        sh = bit_pos & 31
        out[:, :, w0] |= u24[:, :, lane] << np.uint32(sh)
        if sh > 8:
            out[:, :, w0 + 1] |= u24[:, :, lane] >> np.uint32(32 - sh)
    return np.ascontiguousarray(out)


def pack_turboquant_cuda_layout(
    K: np.ndarray,
    V: np.ndarray,
    *,
    tq_bits: int = 4,
    seed: int = 2025,
    codec: TurboQuantKVCodec | None = None,
) -> Dict[str, Any]:
    """Pack (K, V) [H_KV, S, 256] into exact v155_tq_ref_dense_decode GPU wire buffers."""
    if tq_bits not in (3, 4):
        raise ValueError(f"tq_bits must be 3 or 4, got {tq_bits}")
    hkv, s, dim = K.shape
    assert hkv == H_KV and dim == D_HEAD and s % T_TILE == 0
    if codec is None:
        codec = TurboQuantKVCodec(bits=tq_bits, d=D_HEAD, seed=seed)

    sqrt_d = math.sqrt(float(D_HEAD))
    k_bits_pq = tq_bits - 1

    k_norm_f16 = np.linalg.norm(K, axis=-1, keepdims=True).astype(np.float16)
    k_norm = k_norm_f16.astype(np.float32)
    k_unit = K / np.maximum(k_norm, 1e-7)
    k_rot = (k_unit @ codec.pi_k.T) * sqrt_d
    lv_k = LLOYD_MAX_LEVELS[k_bits_pq]
    k_idx = np.searchsorted(0.5 * (lv_k[:-1] + lv_k[1:]), k_rot)
    k_rot_q = lv_k[k_idx]
    k_mse = ((k_rot_q / sqrt_d) @ codec.pi_k) * k_norm

    res = K - k_mse
    res_norm_f16 = np.linalg.norm(res, axis=-1).astype(np.float16)
    qjl_pos = (res @ codec.s_qjl.T) >= 0.0
    qjl_u32 = np.zeros((hkv, s, 8), dtype=np.uint32)
    for lane in range(32):
        widx = lane >> 2
        bsh = (lane & 3) * 8
        for i in range(8):
            qjl_u32[:, :, widx] |= qjl_pos[:, :, lane * 8 + i].astype(np.uint32) << np.uint32(bsh + i)

    v_norm_f16 = np.linalg.norm(V, axis=-1, keepdims=True).astype(np.float16)
    v_norm = v_norm_f16.astype(np.float32)
    v_unit = V / np.maximum(v_norm, 1e-7)
    v_rot = (v_unit @ codec.pi_v.T) * sqrt_d
    lv_v = LLOYD_MAX_LEVELS[tq_bits]
    v_idx = np.searchsorted(0.5 * (lv_v[:-1] + lv_v[1:]), v_rot)

    k_pq_u32 = _pack_tq_indices_to_u32(k_idx, k_bits_pq)
    v_pq_u32 = _pack_tq_indices_to_u32(v_idx, tq_bits)

    kv_norms_f16 = np.zeros((hkv, s, 8), dtype=np.float16)
    kv_norms_f16[:, :, 0] = (k_norm[..., 0] / sqrt_d).astype(np.float16)
    kv_norms_f16[:, :, 1] = res_norm_f16
    kv_norms_f16[:, :, 2] = (v_norm[..., 0] / sqrt_d).astype(np.float16)

    return {
        "tq_bits": tq_bits,
        "seq_len": s,
        "k_pq_u32": k_pq_u32,
        "k_qjl_u32": np.ascontiguousarray(qjl_u32),
        "v_pq_u32": v_pq_u32,
        "kv_norms_f16": np.ascontiguousarray(kv_norms_f16),
        "codec": codec,
    }


# =============================================================================
# 6. PURE-NUMPY REFERENCE MIRRORS OF CUDA KERNELS
# =============================================================================

def ref_meb_e8_stage1_gate_np(
    q_rot: np.ndarray,
    packed: Mapping[str, Any],
    *,
    eps_l1_target: float = 1e-4,
) -> Dict[str, np.ndarray]:
    """Pure-NumPy mirror of CUDA v155_meb_e8_stage1_gate."""
    B = int(q_rot.shape[0])
    meta = unpack_meb_k_meta_400(packed["meb_k_meta_u8"])
    unpacked = unpack_meb_e8_cuda_layout(packed)
    nb = int(packed["n_blocks"])
    half_d = D_HEAD // 2

    active_blk_ids = np.zeros((B, H_Q, nb), dtype=np.int32)
    active_blk_cnt = np.zeros((B, H_Q), dtype=np.int32)
    direct_dense = np.zeros((B, H_Q), dtype=np.uint8)
    out_m_lb = np.full((B, H_Q), -1e30, dtype=np.float32)
    out_z_lb = np.ones((B, H_Q), dtype=np.float32)
    keep_masks = np.zeros((B, H_Q, nb), dtype=np.bool_)

    for b in range(B):
        for hq in range(H_Q):
            hkv = hq // GQA_RATIO
            if eps_l1_target <= 0.0:
                active_blk_ids[b, hq] = np.arange(nb, dtype=np.int32)
                active_blk_cnt[b, hq] = nb
                direct_dense[b, hq] = 1
                keep_masks[b, hq, :] = True
                continue

            qr = q_rot[b, hq].astype(np.float32)
            nq_full = float(np.linalg.norm(qr))
            nq_lo = float(np.linalg.norm(qr[:half_d]))
            nq_hi = float(np.linalg.norm(qr[half_d:]))

            dot_c = (meta["c_meb_f32"][hkv] @ qr).astype(np.float32)
            rad_f = nq_full * meta["r_full"][hkv].astype(np.float32)
            rad_s = (
                nq_lo * meta["r_lo128"][hkv].astype(np.float32)
                + nq_hi * meta["r_hi128"][hkv].astype(np.float32)
            )
            rad_m = np.minimum(rad_f, rad_s)
            ub = dot_c + rad_m
            smin = dot_c - rad_m
            is_sink = (meta["flags"][hkv] & np.uint16(1)) != 0

            ub_eff = fp16_round_up(np.maximum(ub, -65504.0)).astype(np.float32) if nb > 4096 else ub

            top_b = int(np.argmax(ub))
            pinned = sorted({0, nb - 1, top_b})
            pin_scores = np.concatenate(
                [
                    (unpacked["k_hat_rot"][hkv, pb * LB : (pb + 1) * LB] @ qr).astype(np.float32)
                    for pb in pinned
                ]
            )
            gm = float(np.max(pin_scores))
            gz = float(np.sum(np.exp(pin_scores - gm)))

            m_lb = max(gm, float(np.max(smin)))
            nonpin = (~is_sink) & (np.arange(nb) != 0) & (np.arange(nb) != nb - 1) & (np.arange(nb) != top_b)
            z_nonpin = (
                float(np.sum(np.exp(np.clip(smin[nonpin] - m_lb, -80.0, 0.0)))) if np.any(nonpin) else 0.0
            )
            z_lb = max(1.0, 0.995 * (gz * math.exp(gm - m_lb) + float(LB) * z_nonpin))
            out_m_lb[b, hq] = np.float32(m_lb)
            out_z_lb[b, hq] = np.float32(z_lb)

            pin_mask = is_sink.copy()
            for pb in pinned:
                pin_mask[pb] = True

            s1_budget = 0.49 * float(eps_l1_target) * z_lb
            chosen = 1e9
            for tau in TAU16_LADDER:
                drop_cand = (~pin_mask) & (ub_eff < (m_lb - tau))
                tot = (
                    float(np.sum(float(LB) * np.exp(np.clip(ub_eff[drop_cand] - m_lb, -80.0, 0.0))))
                    if np.any(drop_cand)
                    else 0.0
                )
                if tot <= s1_budget:
                    chosen = tau
                    break

            if chosen > 1e8:
                keep = np.ones(nb, dtype=np.bool_)
                is_dense = True
            else:
                keep = pin_mask | (ub_eff >= (m_lb - chosen))
                is_dense = int(np.sum(keep)) * 10 > nb * 6

            if is_dense:
                direct_dense[b, hq] = 1
                keep_masks[b, hq, :] = True
                active_blk_cnt[b, hq] = int(np.sum(keep)) if chosen <= 1e8 else nb
                ids = np.where(keep)[0].astype(np.int32)
                active_blk_ids[b, hq, : len(ids)] = ids
            else:
                direct_dense[b, hq] = 0
                keep_masks[b, hq, :] = keep
                ids = np.where(keep)[0].astype(np.int32)
                active_blk_cnt[b, hq] = len(ids)
                active_blk_ids[b, hq, : len(ids)] = ids

    active_grp_ids = np.zeros((B, H_KV, nb), dtype=np.int32)
    active_grp_hmask = np.zeros((B, H_KV, nb), dtype=np.uint8)
    active_grp_cnt = np.zeros((B, H_KV), dtype=np.int32)
    group_dense = np.zeros((B, H_KV), dtype=np.uint8)

    for b in range(B):
        for hkv in range(H_KV):
            h0, h1 = hkv * GQA_RATIO, (hkv + 1) * GQA_RATIO
            if np.all(direct_dense[b, h0:h1] != 0):
                group_dense[b, hkv] = 1
                active_grp_cnt[b, hkv] = nb
                continue
            hm = np.zeros(nb, dtype=np.uint8)
            for g in range(GQA_RATIO):
                hm |= keep_masks[b, h0 + g].astype(np.uint8) << np.uint8(g)
            nz = np.where(hm != 0)[0].astype(np.int32)
            active_grp_cnt[b, hkv] = len(nz)
            active_grp_ids[b, hkv, : len(nz)] = nz
            active_grp_hmask[b, hkv, : len(nz)] = hm[nz]

    return {
        "active_blk_ids": active_blk_ids,
        "active_blk_cnt": active_blk_cnt,
        "direct_dense_flag": direct_dense,
        "out_m_lb": out_m_lb,
        "out_z_lb": out_z_lb,
        "active_grp_ids": active_grp_ids,
        "active_grp_hmask": active_grp_hmask,
        "active_grp_cnt": active_grp_cnt,
        "group_dense_flag": group_dense,
    }


def ref_meb_e8_stage23_and_reduce_np(
    q_rot: np.ndarray,
    packed: Mapping[str, Any],
    s1: Mapping[str, np.ndarray],
    *,
    split_k: int = 4,
    v_s1: np.ndarray | None = None,
    v_s2: np.ndarray | None = None,
    gate: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy mirror of CUDA v155_meb_e8_stage23_decode + v155_meb_e8_reduce."""
    B = int(q_rot.shape[0])
    nb = int(packed["n_blocks"])
    meta = unpack_meb_k_meta_400(packed["meb_k_meta_u8"])
    k_res = decode_e8_packed_tokens_np(packed["k_codes_u32"], packed["k_scales_f16"], int(packed["k_bits"]))
    v_res = decode_e8_packed_tokens_np(packed["v_codes_u32"], packed["v_scales_f16"], int(packed["v_bits"]))
    mu_k = meta["mu_k_f32"]
    mu_v = packed["mu_v_i8"].astype(np.float32) * packed["sc_mu_v_f16"].astype(np.float32)[:, :, None]

    pm = np.full((B, H_Q, split_k), -1e30, dtype=np.float32)
    pl = np.zeros((B, H_Q, split_k), dtype=np.float32)
    po = np.zeros((B, H_Q, split_k, D_HEAD), dtype=np.float32)

    for b in range(B):
        for hkv in range(H_KV):
            grp_dense = bool(s1["group_dense_flag"][b, hkv] != 0)
            tot_blks = nb if grp_dense else int(s1["active_grp_cnt"][b, hkv])
            for sid in range(split_k):
                q_s, r_s = divmod(tot_blks, split_k)
                bi0 = sid * q_s + min(sid, r_s)
                bi1 = bi0 + q_s + (1 if sid < r_s else 0)
                if bi0 >= bi1:
                    continue
                for g in range(GQA_RATIO):
                    hq = hkv * GQA_RATIO + g
                    qr = q_rot[b, hq].astype(np.float32)
                    m_i = -1e30
                    l_i = 0.0
                    o_acc = np.zeros(D_HEAD, dtype=np.float32)

                    for bi in range(bi0, bi1):
                        blk_id = bi if grp_dense else int(s1["active_grp_ids"][b, hkv, bi])
                        hmask = 0xFF if grp_dense else int(s1["active_grp_hmask"][b, hkv, bi])
                        if ((hmask >> g) & 1) == 0:
                            continue
                        blk_q_mu_k = float(np.dot(qr, mu_k[hkv, blk_id]))
                        p_blk_sum = 0.0
                        t0 = blk_id * LB
                        for t_base in range(0, LB, T_TILE):
                            ts = t0 + t_base
                            sc = (k_res[hkv, ts : ts + T_TILE] @ qr).astype(np.float32) + np.float32(blk_q_mu_k)
                            m_tile = float(np.max(sc))
                            m_new = max(m_i, m_tile)
                            if m_new > m_i:
                                alpha = math.exp(m_i - m_new) if m_i > -1e29 else 0.0
                                l_i *= alpha
                                p_blk_sum *= alpha
                                o_acc *= np.float32(alpha)
                                m_i = m_new
                            v_cut = m_i - ACTIVE_V_CUTOFF
                            for ti in range(T_TILE):
                                if float(sc[ti]) >= v_cut:
                                    wt = math.exp(float(sc[ti]) - m_i)
                                    l_i += wt
                                    p_blk_sum += wt
                                    o_acc += np.float32(wt) * v_res[hkv, ts + ti]
                        if p_blk_sum > 0.0:
                            o_acc += np.float32(p_blk_sum) * mu_v[hkv, blk_id]

                    pm[b, hq, sid] = np.float32(m_i)
                    pl[b, hq, sid] = np.float32(l_i)
                    po[b, hq, sid] = o_acc

    o_rot = np.zeros((B, H_Q, D_HEAD), dtype=np.float32)
    for b in range(B):
        for hq in range(H_Q):
            valid = pl[b, hq] > 0.0
            if not np.any(valid):
                continue
            gm = float(np.max(pm[b, hq, valid]))
            w = np.where(valid, np.exp(pm[b, hq] - gm), 0.0).astype(np.float32)
            gl = float(np.sum(pl[b, hq] * w))
            if gl > 1e-30:
                o_rot[b, hq] = (w[:, None] * po[b, hq]).sum(axis=0) / np.float32(gl)

    o_out = o_rot.copy()
    if v_s1 is not None and v_s2 is not None:
        o_out = (
            fwht_block(fwht_block(o_out.astype(np.float64), D_HEAD) * v_s2.astype(np.float64), D_HEAD)
            * v_s1.astype(np.float64)
        ).astype(np.float32)
    if gate is not None:
        o_out = (o_out * sigmoid_f32(gate)).astype(np.float32)
    return o_rot, o_out


def ref_tq_dense_decode_np(
    q_k_rot: np.ndarray,
    q_qjl: np.ndarray,
    tq_packed: Mapping[str, Any],
) -> np.ndarray:
    """Pure-NumPy mirror of CUDA v155_tq_ref_dense_decode -> o_v_rot [B, H_Q, 256]."""
    B = int(q_k_rot.shape[0])
    tq_bits = int(tq_packed["tq_bits"])
    s = int(tq_packed["seq_len"])
    k_pq = tq_packed["k_pq_u32"]
    k_qjl = tq_packed["k_qjl_u32"]
    v_pq = tq_packed["v_pq_u32"]
    norms = tq_packed["kv_norms_f16"].astype(np.float32)

    def _unpack_pq(u32: np.ndarray, bits_e: int) -> np.ndarray:
        lv = LLOYD_MAX_LEVELS[bits_e]
        out = np.empty((H_KV, s, D_HEAD), dtype=np.float32)
        if bits_e == 2:
            for lane in range(32):
                w = u32[:, :, lane >> 1]
                u16 = (w >> np.uint32(16)) if (lane & 1) else (w & np.uint32(0xFFFF))
                for i in range(8):
                    out[:, :, lane * 8 + i] = lv[(u16 >> np.uint32(i * 2)) & np.uint32(3)]
        elif bits_e == 4:
            for lane in range(32):
                w = u32[:, :, lane]
                for i in range(8):
                    out[:, :, lane * 8 + i] = lv[(w >> np.uint32(i * 4)) & np.uint32(0x0F)]
        else:
            for lane in range(32):
                bp = lane * 24
                w0 = bp >> 5
                sh = bp & 31
                u24 = u32[:, :, w0] >> np.uint32(sh)
                if sh > 8:
                    u24 = u24 | (u32[:, :, w0 + 1] << np.uint32(32 - sh))
                for i in range(8):
                    out[:, :, lane * 8 + i] = lv[(u24 >> np.uint32(i * 3)) & np.uint32(7)]
        return out

    k_deq = _unpack_pq(k_pq, tq_bits - 1) * norms[:, :, 0:1]
    v_deq = _unpack_pq(v_pq, tq_bits) * norms[:, :, 2:3]
    qjl_sgn = np.empty((H_KV, s, D_HEAD), dtype=np.float32)
    for lane in range(32):
        widx = lane >> 2
        bsh = (lane & 3) * 8
        qb = (k_qjl[:, :, widx] >> np.uint32(bsh)) & np.uint32(0xFF)
        for i in range(8):
            qjl_sgn[:, :, lane * 8 + i] = np.where(((qb >> np.uint32(i)) & np.uint32(1)) != 0, 1.0, -1.0)

    o_v_rot = np.zeros((B, H_Q, D_HEAD), dtype=np.float32)
    for b in range(B):
        for hq in range(H_Q):
            hkv = hq // GQA_RATIO
            s_pq = k_deq[hkv] @ q_k_rot[b, hq]
            s_qjl = norms[hkv, :, 1] * (qjl_sgn[hkv] @ q_qjl[b, hq])
            p = softmax_f64((s_pq + s_qjl).astype(np.float64), axis=-1).astype(np.float32)
            o_v_rot[b, hq] = p @ v_deq[hkv]
    return o_v_rot


# =============================================================================
# 7. GPU RUNTIME EXECUTOR (LAZY TORCH IMPORT INSIDE GPU METHODS ONLY)
# =============================================================================

def detect_cuda_arch(device: Any = "cuda:0") -> str:
    """Detect NVIDIA SM architecture (e.g. 'sm_75', 'sm_80', 'sm_86', 'sm_89', 'sm_90')."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; cannot detect SM architecture")
    major, minor = torch.cuda.get_device_capability(torch.device(device))
    return f"sm_{major}{minor}"


def upload_packed_meb_layer_gpu(packed: Mapping[str, Any], device: Any = "cuda:0") -> Dict[str, Any]:
    """Upload host-packed MEB-E8 wire buffers onto a CUDA device for MEBE8CudaRunner."""
    import torch

    dev = torch.device(device)
    return {
        "max_seq": int(packed["seq_len"]),
        "max_blocks": int(packed["n_blocks"]),
        "k_bits": int(packed["k_bits"]),
        "v_bits": int(packed["v_bits"]),
        "meb_k_meta": torch.from_numpy(packed["meb_k_meta_u8"].copy()).to(dev),
        "mu_v_i8": torch.from_numpy(packed["mu_v_i8"].copy()).to(dev),
        "sc_mu_v": torch.from_numpy(packed["sc_mu_v_f16"].view(np.int16).copy()).to(dev),
        "k_codes": torch.from_numpy(packed["k_codes_u32"].view(np.int32).copy()).to(dev),
        "k_scales": torch.from_numpy(packed["k_scales_f16"].view(np.int16).copy()).to(dev),
        "v_codes": torch.from_numpy(packed["v_codes_u32"].view(np.int32).copy()).to(dev),
        "v_scales": torch.from_numpy(packed["v_scales_f16"].view(np.int16).copy()).to(dev),
    }


class MEBE8CudaRunner:
    """Zero-alloc, CUDA-Graph-safe sm_75/sm_80/sm_86/sm_89/sm_90 executor for meb_e8_kv.cu."""

    def __init__(
        self,
        lib: LoadedMEBE8Library | None = None,
        *,
        arch: str | None = None,
        max_b: int = 8,
        max_blocks: int = 8192,
        max_split_k: int = 80,
        device: str = "cuda:0",
    ) -> None:
        import torch  # lazy import so CPU/NumPy users never require torch

        self.device = torch.device(device)
        eff_arch = detect_cuda_arch(self.device) if (arch is None and lib is None) else (arch or "sm_75")
        self.arch = _normalize_arch(eff_arch)
        self.lib = load_meb_e8_library(arch=self.arch) if lib is None else lib
        self.max_b = int(max_b)
        self.max_blocks = int(max_blocks)
        self.max_split_k = int(max_split_k)

        lut8_np, _ = build_e8_8b_lut_u32()
        lut12_np, _ = build_e8_12b_lut_u32()
        self.e8_8b_lut = torch.from_numpy(lut8_np.view(np.int32).copy()).to(self.device)
        self.e8_12b_lut = torch.from_numpy(lut12_np.view(np.int32).copy()).to(self.device)

        keep_words = (self.max_blocks + 31) // 32
        self.active_blk_ids = torch.zeros((self.max_b, H_Q, self.max_blocks), dtype=torch.int32, device=self.device)
        self.active_blk_cnt = torch.zeros((self.max_b, H_Q), dtype=torch.int32, device=self.device)
        self.head_keep_bits = torch.zeros((self.max_b, H_Q, keep_words), dtype=torch.int32, device=self.device)
        self.active_grp_ids = torch.zeros((self.max_b, H_KV, self.max_blocks), dtype=torch.int32, device=self.device)
        self.active_grp_hmask = torch.zeros((self.max_b, H_KV, self.max_blocks), dtype=torch.uint8, device=self.device)
        self.active_grp_cnt = torch.zeros((self.max_b, H_KV), dtype=torch.int32, device=self.device)
        self.out_m_lb = torch.zeros((self.max_b, H_Q), dtype=torch.float32, device=self.device)
        self.out_z_lb = torch.ones((self.max_b, H_Q), dtype=torch.float32, device=self.device)
        self.direct_dense_flag = torch.zeros((self.max_b, H_Q), dtype=torch.uint8, device=self.device)
        self.group_dense_flag = torch.zeros((self.max_b, H_KV), dtype=torch.uint8, device=self.device)
        self.dense_group_flag_ones = torch.ones((self.max_b, H_KV), dtype=torch.uint8, device=self.device)

        self.partial_m = torch.zeros((self.max_b, H_Q, self.max_split_k), dtype=torch.float32, device=self.device)
        self.partial_l = torch.zeros((self.max_b, H_Q, self.max_split_k), dtype=torch.float32, device=self.device)
        self.partial_o = torch.zeros((self.max_b, H_Q, self.max_split_k, D_HEAD), dtype=torch.float32, device=self.device)
        self.o_out = torch.zeros((self.max_b, H_Q, D_HEAD), dtype=torch.float32, device=self.device)
        self.d_cur_pos = torch.zeros((1,), dtype=torch.int64, device=self.device)

    def get_stage1_active_ids_view(self, B: int, max_blocks: int) -> Any:
        """Return exact [B, H_Q, max_blocks] view matching stride written by v155_meb_e8_stage1_gate."""
        return self.active_blk_ids.view(-1)[: int(B) * H_Q * int(max_blocks)].view(int(B), H_Q, int(max_blocks))

    def get_stage1_grp_ids_view(self, B: int, max_blocks: int) -> Any:
        """Return exact [B, H_KV, max_blocks] view matching stride written by v155_meb_e8_stage1_gate."""
        return self.active_grp_ids.view(-1)[: int(B) * H_KV * int(max_blocks)].view(int(B), H_KV, int(max_blocks))

    def get_stage1_grp_hmask_view(self, B: int, max_blocks: int) -> Any:
        """Return exact [B, H_KV, max_blocks] view matching stride written by v155_meb_e8_stage1_gate."""
        return self.active_grp_hmask.view(-1)[: int(B) * H_KV * int(max_blocks)].view(int(B), H_KV, int(max_blocks))

    @staticmethod
    def _ptr(t: Any) -> ctypes.c_void_p:
        return ctypes.c_void_p(0 if t is None else int(t.data_ptr()))

    def choose_split_k(self, B: int, n_items: int) -> int:
        target_ctas = 80
        sk = max(1, min(self.max_split_k, target_ctas // max(B * H_KV, 1)))
        return max(1, min(sk, max(1, n_items)))

    def run_meb_e8_layer(
        self,
        q_rot: Any,
        layer_bufs: Mapping[str, Any],
        *,
        seq_len: int,
        k_bits: int,
        v_bits: int,
        eps_l1_target: float = 1e-4,
        split_k: int | None = None,
        v_s1: Any = None,
        v_s2: Any = None,
        gate: Any = None,
        set_cur_pos: bool = True,
        skip_stage1_if_short: bool = True,
    ) -> Any:
        import torch

        B = int(q_rot.shape[0])
        max_seq = int(layer_bufs["max_seq"])
        max_blocks = int(layer_bufs["max_blocks"])
        if set_cur_pos:
            self.d_cur_pos.fill_(int(seq_len))
        nb_cur = max(1, int(seq_len) // LB)
        bypass_stage1 = (float(eps_l1_target) <= 0.0) or (bool(skip_stage1_if_short) and nb_cur <= 16)
        if split_k is not None:
            sk = int(split_k)
        elif nb_cur <= 16:
            sk = min(nb_cur, 20, self.max_split_k)
        else:
            sk = self.choose_split_k(B, nb_cur)
        stream = ctypes.c_void_p(int(torch.cuda.current_stream(self.device).cuda_stream))

        if not bypass_stage1:
            rc = self.lib.v155_meb_e8_stage1_gate(
                self._ptr(q_rot),
                self._ptr(layer_bufs["meb_k_meta"]),
                self._ptr(layer_bufs["k_codes"]),
                self._ptr(layer_bufs["k_scales"]),
                self._ptr(self.e8_8b_lut),
                ctypes.c_void_p(0),
                ctypes.c_void_p(0),
                self._ptr(self.d_cur_pos),
                float(eps_l1_target),
                B,
                max_seq,
                max_blocks,
                int(k_bits),
                self._ptr(self.active_blk_ids),
                self._ptr(self.active_blk_cnt),
                self._ptr(self.head_keep_bits),
                self._ptr(self.active_grp_ids),
                self._ptr(self.active_grp_hmask),
                self._ptr(self.active_grp_cnt),
                self._ptr(self.out_m_lb),
                self._ptr(self.out_z_lb),
                self._ptr(self.direct_dense_flag),
                self._ptr(self.group_dense_flag),
                stream,
            )
            if rc != 0:
                raise RuntimeError(f"v155_meb_e8_stage1_gate failed: cudaError={rc}")

        grp_dense_ptr = self._ptr(self.dense_group_flag_ones if bypass_stage1 else self.group_dense_flag)

        rc = self.lib.v155_meb_e8_stage23_decode(
            self._ptr(q_rot),
            self._ptr(layer_bufs["meb_k_meta"]),
            self._ptr(layer_bufs["mu_v_i8"]),
            self._ptr(layer_bufs["sc_mu_v"]),
            self._ptr(layer_bufs["k_codes"]),
            self._ptr(layer_bufs["k_scales"]),
            self._ptr(layer_bufs["v_codes"]),
            self._ptr(layer_bufs["v_scales"]),
            self._ptr(self.e8_8b_lut),
            self._ptr(self.e8_12b_lut),
            self._ptr(self.active_grp_ids),
            self._ptr(self.active_grp_hmask),
            self._ptr(self.active_grp_cnt),
            grp_dense_ptr,
            self._ptr(self.d_cur_pos),
            B,
            max_seq,
            max_blocks,
            sk,
            int(k_bits),
            int(v_bits),
            self._ptr(self.partial_m),
            self._ptr(self.partial_l),
            self._ptr(self.partial_o),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"v155_meb_e8_stage23_decode failed: cudaError={rc}")

        rc = self.lib.v155_meb_e8_reduce(
            self._ptr(self.partial_m),
            self._ptr(self.partial_l),
            self._ptr(self.partial_o),
            self._ptr(v_s1),
            self._ptr(v_s2),
            self._ptr(gate),
            B,
            sk,
            self._ptr(self.o_out),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"v155_meb_e8_reduce failed: cudaError={rc}")
        return self.o_out[:B]

    def run_meb_e8_stage23_reduce_with_plan(
        self,
        q_rot: Any,
        layer_bufs: Mapping[str, Any],
        *,
        seq_len: int,
        k_bits: int,
        v_bits: int,
        grp_ids: Any,
        grp_hmask: Any,
        grp_cnt: Any,
        grp_dense: Any,
        split_k: int | None = None,
        v_s1: Any = None,
        v_s2: Any = None,
        gate: Any = None,
        set_cur_pos: bool = False,
    ) -> Any:
        """Run Stage-2/3 + Reduce against a pre-built GPU active-block plan (for skip sweeps)."""
        import torch

        B = int(q_rot.shape[0])
        max_seq = int(layer_bufs["max_seq"])
        max_blocks = int(layer_bufs["max_blocks"])
        if set_cur_pos:
            self.d_cur_pos.fill_(int(seq_len))
        sk = int(split_k if split_k is not None else self.choose_split_k(B, max(1, seq_len // LB)))
        stream = ctypes.c_void_p(int(torch.cuda.current_stream(self.device).cuda_stream))

        rc = self.lib.v155_meb_e8_stage23_decode(
            self._ptr(q_rot),
            self._ptr(layer_bufs["meb_k_meta"]),
            self._ptr(layer_bufs["mu_v_i8"]),
            self._ptr(layer_bufs["sc_mu_v"]),
            self._ptr(layer_bufs["k_codes"]),
            self._ptr(layer_bufs["k_scales"]),
            self._ptr(layer_bufs["v_codes"]),
            self._ptr(layer_bufs["v_scales"]),
            self._ptr(self.e8_8b_lut),
            self._ptr(self.e8_12b_lut),
            self._ptr(grp_ids),
            self._ptr(grp_hmask),
            self._ptr(grp_cnt),
            self._ptr(grp_dense),
            self._ptr(self.d_cur_pos),
            B,
            max_seq,
            max_blocks,
            sk,
            int(k_bits),
            int(v_bits),
            self._ptr(self.partial_m),
            self._ptr(self.partial_l),
            self._ptr(self.partial_o),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"v155_meb_e8_stage23_decode (plan) failed: cudaError={rc}")

        rc = self.lib.v155_meb_e8_reduce(
            self._ptr(self.partial_m),
            self._ptr(self.partial_l),
            self._ptr(self.partial_o),
            self._ptr(v_s1),
            self._ptr(v_s2),
            self._ptr(gate),
            B,
            sk,
            self._ptr(self.o_out),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"v155_meb_e8_reduce (plan) failed: cudaError={rc}")
        return self.o_out[:B]

    def run_tq_dense_layer(
        self,
        q_k_rot: Any,
        q_qjl: Any,
        tq_bufs: Mapping[str, Any],
        *,
        seq_len: int,
        tq_bits: int,
        split_k: int | None = None,
        set_cur_pos: bool = True,
    ) -> Any:
        import torch

        B = int(q_k_rot.shape[0])
        max_seq = int(tq_bufs["max_seq"])
        if set_cur_pos:
            self.d_cur_pos.fill_(int(seq_len))
        sk = int(split_k if split_k is not None else self.choose_split_k(B, max(1, seq_len // 16)))
        stream = ctypes.c_void_p(int(torch.cuda.current_stream(self.device).cuda_stream))

        rc = self.lib.v155_tq_ref_dense_decode(
            self._ptr(q_k_rot),
            self._ptr(q_qjl),
            self._ptr(tq_bufs["k_pq"]),
            self._ptr(tq_bufs["k_qjl"]),
            self._ptr(tq_bufs["v_pq"]),
            self._ptr(tq_bufs["kv_norms"]),
            self._ptr(self.d_cur_pos),
            B,
            max_seq,
            sk,
            int(tq_bits),
            self._ptr(self.partial_m),
            self._ptr(self.partial_l),
            self._ptr(self.partial_o),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"v155_tq_ref_dense_decode failed: cudaError={rc}")

        rc = self.lib.v155_meb_e8_reduce(
            self._ptr(self.partial_m),
            self._ptr(self.partial_l),
            self._ptr(self.partial_o),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            B,
            sk,
            self._ptr(self.o_out),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"v155_meb_e8_reduce (TQ) failed: cudaError={rc}")
        return self.o_out[:B]
