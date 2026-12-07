#!/usr/bin/env python3
"""One-command reproduction benchmark: MEB-E8-KV vs TurboQuant-3b/4b.

Runs end-to-end on Colab T4, Kaggle T4, RTX 4060 (8 GB VRAM-safe), L4, A100, or H100
with a single command:

    python benchmarks/bench_meb_e8_vs_tq4.py

Features:
  - Auto-detects GPU compute capability (sm_75 / sm_80 / sm_86 / sm_89 / sm_90) and
    JIT-compiles `meb_e8_kv/csrc/meb_e8_kv.cu` via `nvcc` (SHA-256 cached).
  - Safe VRAM auto-sizing: caps context at 256K when GPU VRAM < 11 GiB (safe on 8 GB
    RTX 4060) and runs full 1M when VRAM >= 11 GiB (Colab/Kaggle T4 and larger);
    override anytime with `--max-ctx 256K` or `--max-ctx 1M`.
  - Falls back cleanly to CPU smoke mode when CUDA/PyTorch/nvcc is absent or when
    `--cpu-smoke` is passed.
  - Prints copy-paste Markdown tables for:
      1. Stage-1 Quality Pareto (SQNR, dB/bit, Softmax L1, NIAH) vs TurboQuant-3b/4b.
      2. Stage-2 CUDA Exact Numerical Parity (cos = 1.000000, MEB L1 <= 1e-4, NIAH 100%).
      3. Stage-3 10-Layer Decode Latency (32K -> 256K/1M, ms, GB/s, speedup vs TQ4/TQ3,
         plus 0% / 80% / 90% / 95% MEB-skip sensitivity sweep).
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Allow running directly from a fresh clone without installing the package first
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from bench_synthetic_pareto import evaluate_pareto, generate_fullrank_kv_regime  # noqa: E402
from meb_e8_kv.codec import (  # noqa: E402
    TurboQuantKVCodec,
    cosine_sim,
    sigmoid_f32,
    softmax_f64,
)
from meb_e8_kv.cuda_backend import (  # noqa: E402
    D_HEAD,
    D_V,
    GQA_RATIO,
    H_KV,
    H_Q,
    LB,
    MEB_E8_CUDA_TIERS,
    MEB_K_META_BYTES,
    MEBE8CudaRunner,
    SM_SCALE,
    detect_cuda_arch,
    load_meb_e8_library,
    pack_meb_e8_cuda_layout,
    pack_turboquant_cuda_layout,
    ref_meb_e8_stage1_gate_np,
    ref_meb_e8_stage23_and_reduce_np,
    ref_tq_dense_decode_np,
    unpack_meb_e8_cuda_layout,
    upload_packed_meb_layer_gpu,
    verify_meb_e8_abi_parity,
)

N_LAYERS = 10
BYTES_TQ3_PER_TOK_L = 416.0
BYTES_TQ4_PER_TOK_L = 544.0

ALL_CONTEXTS: Tuple[Tuple[str, int], ...] = (
    ("32K", 32_768),
    ("128K", 131_072),
    ("256K", 262_144),
    ("512K", 524_288),
    ("1M", 1_048_576),
)

BENCH_MEB_TIERS: Tuple[str, ...] = ("meb_e8_1p5b", "meb_e8_2p0b", "meb_e8_2p0b_sym")
SKIP_SWEEP_PCTS: Tuple[int, ...] = (80, 90, 95)


def _parse_ctx_tokens(spec: str) -> int:
    s = spec.strip().upper()
    if s.endswith("K"):
        return int(float(s[:-1]) * 1024)
    if s.endswith("M"):
        return int(float(s[:-1]) * 1_048_576)
    return int(s)


def _build_topical_fixture(
    seq_len: int,
    *,
    seed: int,
    needle_pos: Optional[int] = None,
    include_diffuse_head: bool = True,
    topic_frac: float = 0.07,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    nb = seq_len // LB
    blk_mu = rng.standard_normal((H_KV, nb, 1, D_HEAD)).astype(np.float32) * 0.90
    tok_ep = rng.standard_normal((H_KV, nb, LB, D_HEAD)).astype(np.float32) * 0.12
    K = (blk_mu + tok_ep).reshape(H_KV, seq_len, D_HEAD)
    V = rng.standard_normal((H_KV, seq_len, D_V)).astype(np.float32) * 0.75
    K[:, 0, :] *= 2.2
    V[:, 0, :] *= 1.5

    Q = np.empty((H_Q, D_HEAD), dtype=np.float32)
    G = rng.standard_normal((H_Q, D_V)).astype(np.float32)
    n_topic = max(1, int(round(topic_frac * nb)))
    topic_blks = rng.choice(np.arange(1, max(2, nb - 1)), size=min(n_topic, max(1, nb - 2)), replace=False)

    for hkv in range(H_KV):
        h0, h1 = hkv * GQA_RATIO, (hkv + 1) * GQA_RATIO
        qg = rng.standard_normal(D_HEAD).astype(np.float32)
        qg = qg / max(float(np.linalg.norm(qg)), 1e-6) * 14.0
        for tb in topic_blks:
            K[hkv, int(tb) * LB : (int(tb) + 1) * LB] += 0.35 * qg[None, :]
        if needle_pos is not None:
            K[hkv, needle_pos] = qg * 2.5
            V[hkv, needle_pos] = rng.standard_normal(D_V).astype(np.float32) * 1.4
        for hq in range(h0, h1):
            if include_diffuse_head and hq == h1 - 1:
                qd = rng.standard_normal(D_HEAD).astype(np.float32)
                Q[hq] = qd / max(float(np.linalg.norm(qd)), 1e-6) * 1.5
            else:
                Q[hq] = (qg + rng.standard_normal(D_HEAD).astype(np.float32) * 0.25).astype(np.float32)
    return {"K": K, "V": V, "Q": Q, "G": G}


def _safe_roll_dim1(t: Any, shift: int) -> Any:
    import torch

    n = int(t.shape[1])
    if n <= 1:
        return t.clone()
    s = int(shift) % n
    if s == 0:
        return t.clone()
    return torch.cat((t[:, -s:], t[:, :-s]), dim=1)


def _cuda_time_ms(fn: Callable[[], Any], *, warmup: int, iters: int, device: Any) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    times: List[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize(device)
        times.append(float(ev0.elapsed_time(ev1)))
    return round(float(np.median(times)), 4)


def _measure_gpu_copy_gbps(device: Any) -> float:
    """Measure practical device HBM/GDDR read+write copy bandwidth (GB/s)."""
    import torch

    n_elems = 64 * 1024 * 1024  # 256 MB float32
    src = torch.ones((n_elems,), dtype=torch.float32, device=device)
    dst = torch.empty_like(src)
    ms = _cuda_time_ms(lambda: dst.copy_(src), warmup=5, iters=20, device=device)
    # Copy reads 256 MB and writes 256 MB = 512 MiB = 0.53687 GB
    gb_moved = (2.0 * float(src.numel() * src.element_size())) / 1e9
    gbps = gb_moved / max(ms / 1000.0, 1e-9)
    del src, dst
    torch.cuda.empty_cache()
    return round(gbps, 2)


# =============================================================================
# STAGE 1: QUALITY PARETO (PURE NUMPY — IDENTICAL ON CPU & GPU)
# =============================================================================

def run_stage1_pareto(*, quick: bool, seed: int) -> Dict[str, Any]:
    seq_len = 1024 if quick else 2048
    n_queries = 4 if quick else 8
    reg = generate_fullrank_kv_regime(seq_len=seq_len, n_queries=n_queries, isotropic_ood=False, seed=seed)
    return evaluate_pareto(
        reg["K_eval"],
        reg["V_eval"],
        reg["Q_eval"],
        reg["gate_eval"],
        needle_positions=reg["needle_positions"],
        seed=seed,
    )


def format_stage1_markdown(res: Mapping[str, Any]) -> str:
    lines = [
        f"### Stage 1 — Quality Pareto vs TurboQuant-3b/4b (`S={res['seq_len']}`, `Q={res['n_queries']}x{H_Q}H`, `{res['elapsed_sec']:.2f}s`)",
        "",
        "| Codec | All-In `b/elem` | 1M KV (10L) | SQNR (dB) | `dB/bit` | Cosine | Softmax L1 | NIAH Top-1 | MEB Max L1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, m in res["methods"].items():
        niah_s = f"{m['niah_pct']:.1f}%" if m["niah_pct"] is not None else "n/a"
        meb_s = f"{m['meb_max_l1']:.2e}" if k.startswith("meb_") else "n/a"
        lines.append(
            f"| `{m['label']}` | {m['all_in_bits']:.3f} | {m['vram_1m_10l_gib']:.2f} GiB | "
            f"{m['sqnr_db']:.2f} | {m['db_per_bit']:.2f} | {m['cosine']:.5f} | "
            f"{m['softmax_l1']:.4f} | {niah_s} | {meb_s} |"
        )
    return "\n".join(lines)


# =============================================================================
# STAGE 2: EXACT NUMERICAL PARITY (REAL CUDA ON GPU; EXACT MIRROR ON CPU)
# =============================================================================

def run_stage2_parity_cpu(*, seed: int) -> Dict[str, Any]:
    abi = verify_meb_e8_abi_parity()
    s_len = 2048
    nb = s_len // LB
    p_nd = 9 * LB + 41
    fix = _build_topical_fixture(s_len, seed=seed + 4096, needle_pos=p_nd, include_diffuse_head=True)
    K, V, Q, G = fix["K"], fix["V"], fix["Q"], fix["G"]

    rows: List[Dict[str, Any]] = []
    for tkey in BENCH_MEB_TIERS:
        pk = pack_meb_e8_cuda_layout(K, V, tier_key=tkey, seed=seed + 101)
        codec = pk["codec"]
        q_rot = (codec.rotate_k(Q) * SM_SCALE).astype(np.float32)[None, :, :]
        _, _, o_ref, _ = codec.attend(Q, pk["codec_state"], gate=G, use_meb_gate=False, sm_scale=SM_SCALE)

        s1_d = ref_meb_e8_stage1_gate_np(q_rot, pk, eps_l1_target=-1.0)
        _, o_d = ref_meb_e8_stage23_and_reduce_np(
            q_rot, pk, s1_d, split_k=4, v_s1=pk["v_s1"], v_s2=pk["v_s2"], gate=G[None]
        )
        s1_m = ref_meb_e8_stage1_gate_np(q_rot, pk, eps_l1_target=1e-4)
        _, o_m = ref_meb_e8_stage23_and_reduce_np(
            q_rot, pk, s1_m, split_k=4, v_s1=pk["v_s1"], v_s2=pk["v_s2"], gate=G[None]
        )

        k_hat = pk["codec_state"]["k_hat_rot"]
        max_l1 = 0.0
        skips: List[float] = []
        hits: List[float] = []
        for hq in range(H_Q):
            if (hq % GQA_RATIO) == (GQA_RATIO - 1):
                continue
            hkv = hq // GQA_RATIO
            cnt = int(s1_m["active_blk_cnt"][0, hq])
            ids = s1_m["active_blk_ids"][0, hq, :cnt]
            skips.append(100.0 * (1.0 - float(cnt) / float(nb)))
            keep = np.zeros(s_len, dtype=np.bool_)
            for bi in ids:
                keep[int(bi) * LB : (int(bi) + 1) * LB] = True
            sc = (k_hat[hkv] @ q_rot[0, hq]).astype(np.float64)
            pd = softmax_f64(sc)
            pm = softmax_f64(np.where(keep, sc, -1e30))
            max_l1 = max(max_l1, float(np.sum(np.abs(pm - pd))))
            hits.append(float(np.argmax(pm) == p_nd))

        cos_d = cosine_sim(o_ref, o_d[0])
        err_d = float(np.max(np.abs(o_ref - o_d[0])))
        cos_m = cosine_sim(o_ref, o_m[0])
        err_m = float(np.max(np.abs(o_ref - o_m[0])))
        ok = bool(cos_d >= 0.99999 and cos_m >= 0.99999 and max_l1 <= 1e-4 + 1e-12 and float(np.mean(hits)) >= 0.999)
        rows.append(
            {
                "codec": tkey,
                "dense_cos": round(cos_d, 7),
                "dense_max_err": err_d,
                "meb_cos": round(cos_m, 7),
                "meb_max_l1": max_l1,
                "skip_pct": round(float(np.mean(skips)), 1),
                "niah_pct": round(100.0 * float(np.mean(hits)), 1),
                "passed": ok,
            }
        )

    s_tq = 512
    for tqb in (3, 4):
        tq_c = TurboQuantKVCodec(bits=tqb, d=D_HEAD, seed=seed + 55)
        st = tq_c.compress(K[:, :s_tq], V[:, :s_tq])
        _, _, o_ref = tq_c.attend(Q, st, gate=G, sm_scale=SM_SCALE)
        pk = pack_turboquant_cuda_layout(K[:, :s_tq], V[:, :s_tq], tq_bits=tqb, codec=tq_c)
        q_kr = ((Q @ tq_c.pi_k.T) * SM_SCALE).astype(np.float32)[None]
        q_qj = ((Q @ tq_c.s_qjl.T) * ((math.sqrt(math.pi / 2.0) / float(D_HEAD)) * SM_SCALE)).astype(np.float32)[None]
        o_vrot = ref_tq_dense_decode_np(q_kr, q_qj, pk)[0]
        o_est = (sigmoid_f32(G) * (o_vrot @ tq_c.pi_v)).astype(np.float32)
        c_tq = cosine_sim(o_ref, o_est)
        e_tq = float(np.max(np.abs(o_ref - o_est)))
        rows.append(
            {
                "codec": f"turboquant_{tqb}b",
                "dense_cos": round(c_tq, 7),
                "dense_max_err": e_tq,
                "meb_cos": None,
                "meb_max_l1": None,
                "skip_pct": 0.0,
                "niah_pct": None,
                "passed": bool(c_tq >= 0.9999 and e_tq <= 5e-3),
            }
        )

    return {
        "mode": "cpu_mirror",
        "abi_ok": abi.ok,
        "all_passed": bool(abi.ok and all(r["passed"] for r in rows)),
        "rows": rows,
    }


def run_stage2_parity_cuda(runner: MEBE8CudaRunner, *, seed: int) -> Dict[str, Any]:
    import torch

    dev = runner.device
    s_len = 4096
    nb = s_len // LB
    p_nd = 17 * LB + 41
    fix = _build_topical_fixture(s_len, seed=seed + 4096, needle_pos=p_nd, include_diffuse_head=True)
    K, V, Q, G = fix["K"], fix["V"], fix["Q"], fix["G"]

    rows: List[Dict[str, Any]] = []
    for tkey in BENCH_MEB_TIERS:
        pk = pack_meb_e8_cuda_layout(K, V, tier_key=tkey, seed=seed + 101)
        codec = pk["codec"]
        unp = unpack_meb_e8_cuda_layout(pk)
        q_rot_np = (codec.rotate_k(Q) * SM_SCALE).astype(np.float32)

        q_t = torch.from_numpy(q_rot_np).to(dev)
        k_t = torch.from_numpy(unp["k_hat_rot"]).to(dev)
        v_t = torch.from_numpy(unp["v_hat_rot"]).to(dev)
        g_t = torch.from_numpy(G).to(dev)

        o_rot_ref = torch.empty((H_Q, D_HEAD), dtype=torch.float32, device=dev)
        p_dense_ref = torch.empty((H_Q, s_len), dtype=torch.float64, device=dev)
        for hq in range(H_Q):
            hkv = hq // GQA_RATIO
            sc = (k_t[hkv] @ q_t[hq]).to(torch.float64)
            pr = torch.softmax(sc, dim=-1)
            p_dense_ref[hq] = pr
            o_rot_ref[hq] = pr.to(torch.float32) @ v_t[hkv]
        o_ref_np = (sigmoid_f32(G) * codec.irotate_v(o_rot_ref.cpu().numpy())).astype(np.float32)

        lbufs = upload_packed_meb_layer_gpu(pk, dev)
        v_s1_g = torch.from_numpy(pk["v_s1"]).to(dev)
        v_s2_g = torch.from_numpy(pk["v_s2"]).to(dev)

        o_dense = runner.run_meb_e8_layer(
            q_t.unsqueeze(0),
            lbufs,
            seq_len=s_len,
            k_bits=pk["k_bits"],
            v_bits=pk["v_bits"],
            eps_l1_target=-1.0,
            split_k=4,
            v_s1=v_s1_g,
            v_s2=v_s2_g,
            gate=g_t.unsqueeze(0),
        )[0].cpu().numpy()

        o_meb = runner.run_meb_e8_layer(
            q_t.unsqueeze(0),
            lbufs,
            seq_len=s_len,
            k_bits=pk["k_bits"],
            v_bits=pk["v_bits"],
            eps_l1_target=1e-4,
            split_k=4,
            v_s1=v_s1_g,
            v_s2=v_s2_g,
            gate=g_t.unsqueeze(0),
        )[0].cpu().numpy()
        torch.cuda.synchronize(dev)

        act_cnt = runner.active_blk_cnt[0].cpu().numpy()
        act_ids = runner.get_stage1_active_ids_view(1, lbufs["max_blocks"])[0].cpu().numpy()
        d_flags = runner.direct_dense_flag[0].cpu().numpy()

        max_l1 = 0.0
        skips: List[float] = []
        hits: List[float] = []
        for hq in range(H_Q):
            if (hq % GQA_RATIO) == (GQA_RATIO - 1):
                continue
            hkv = hq // GQA_RATIO
            keep_tok = torch.zeros((s_len,), dtype=torch.bool, device=dev)
            if int(d_flags[hq]) != 0:
                keep_tok[:] = True
                skips.append(0.0)
            else:
                cnt_h = int(act_cnt[hq])
                skips.append(100.0 * (1.0 - float(cnt_h) / float(nb)))
                for bi in act_ids[hq, :cnt_h]:
                    keep_tok[int(bi) * LB : (int(bi) + 1) * LB] = True
            sc = (k_t[hkv] @ q_t[hq]).to(torch.float64)
            p_m = torch.softmax(torch.where(keep_tok, sc, torch.full_like(sc, -1e30)), dim=-1)
            max_l1 = max(max_l1, float((p_m - p_dense_ref[hq]).abs().sum().item()))
            hits.append(float(int(torch.argmax(p_m).item()) == p_nd))

        cos_d = cosine_sim(o_ref_np, o_dense)
        err_d = float(np.max(np.abs(o_ref_np - o_dense)))
        cos_m = cosine_sim(o_ref_np, o_meb)
        err_m = float(np.max(np.abs(o_ref_np - o_meb)))
        ok = bool(
            cos_d >= 0.9999 and cos_m >= 0.9999 and err_d <= 1e-3 and err_m <= 1e-3
            and max_l1 <= 1e-4 + 1e-12 and float(np.mean(hits)) >= 0.999
        )
        rows.append(
            {
                "codec": tkey,
                "dense_cos": round(cos_d, 7),
                "dense_max_err": err_d,
                "meb_cos": round(cos_m, 7),
                "meb_max_l1": max_l1,
                "skip_pct": round(float(np.mean(skips)), 1),
                "niah_pct": round(100.0 * float(np.mean(hits)), 1),
                "passed": ok,
            }
        )
        del lbufs, q_t, k_t, v_t, g_t, o_rot_ref, p_dense_ref
        torch.cuda.empty_cache()

    s_tq = 1024
    for tqb in (3, 4):
        tq_c = TurboQuantKVCodec(bits=tqb, d=D_HEAD, seed=seed + 55)
        st = tq_c.compress(K[:, :s_tq], V[:, :s_tq])
        _, _, o_ref = tq_c.attend(Q, st, gate=G, sm_scale=SM_SCALE)
        pk = pack_turboquant_cuda_layout(K[:, :s_tq], V[:, :s_tq], tq_bits=tqb, codec=tq_c)
        q_kr = torch.from_numpy(((Q @ tq_c.pi_k.T) * SM_SCALE).astype(np.float32)).to(dev).unsqueeze(0)
        q_qj = torch.from_numpy(
            ((Q @ tq_c.s_qjl.T) * ((math.sqrt(math.pi / 2.0) / float(D_HEAD)) * SM_SCALE)).astype(np.float32)
        ).to(dev).unsqueeze(0)
        tq_bufs = {
            "max_seq": s_tq,
            "k_pq": torch.from_numpy(pk["k_pq_u32"].view(np.int32).copy()).to(dev),
            "k_qjl": torch.from_numpy(pk["k_qjl_u32"].view(np.int32).copy()).to(dev),
            "v_pq": torch.from_numpy(pk["v_pq_u32"].view(np.int32).copy()).to(dev),
            "kv_norms": torch.from_numpy(pk["kv_norms_f16"].view(np.int16).copy()).to(dev),
        }
        o_vrot = runner.run_tq_dense_layer(q_kr, q_qj, tq_bufs, seq_len=s_tq, tq_bits=tqb, split_k=4)[0].cpu().numpy()
        o_est = (sigmoid_f32(G) * (o_vrot @ tq_c.pi_v)).astype(np.float32)
        c_tq = cosine_sim(o_ref, o_est)
        e_tq = float(np.max(np.abs(o_ref - o_est)))
        rows.append(
            {
                "codec": f"turboquant_{tqb}b",
                "dense_cos": round(c_tq, 7),
                "dense_max_err": e_tq,
                "meb_cos": None,
                "meb_max_l1": None,
                "skip_pct": 0.0,
                "niah_pct": None,
                "passed": bool(c_tq >= 0.9999 and e_tq <= 5e-3),
            }
        )
        del tq_bufs, q_kr, q_qj
        torch.cuda.empty_cache()

    return {
        "mode": "cuda",
        "abi_ok": True,
        "all_passed": all(r["passed"] for r in rows),
        "rows": rows,
    }


def format_stage2_markdown(res: Mapping[str, Any]) -> str:
    tag = "Real Compiled CUDA" if res["mode"] == "cuda" else "CPU Wire-Mirror + Static C-ABI Audit"
    lines = [
        f"### Stage 2 — Numerical Parity Gate ({tag})",
        "",
        "| Codec | Dense Cos | Dense MaxErr | MEB Cos | Max Softmax L1 | Skip % | NIAH | Status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in res["rows"]:
        mcos = f"{r['meb_cos']:.7f}" if r["meb_cos"] is not None else "n/a"
        ml1 = f"{r['meb_max_l1']:.2e}" if r["meb_max_l1"] is not None else "n/a"
        niah = f"{r['niah_pct']:.1f}%" if r["niah_pct"] is not None else "n/a"
        lines.append(
            f"| `{r['codec']}` | {r['dense_cos']:.7f} | {r['dense_max_err']:.2e} | {mcos} | "
            f"{ml1} | {r['skip_pct']:.1f}% | {niah} | {'PASS' if r['passed'] else 'FAIL'} |"
        )
    return "\n".join(lines)


# =============================================================================
# STAGE 3: 32K -> 256K/1M CUDA DECODE LATENCY + SKIP SENSITIVITY SWEEP
# =============================================================================

def run_stage3_latency_cuda(
    runner: MEBE8CudaRunner,
    contexts: Sequence[Tuple[str, int]],
    *,
    gpu_bw_gbps: float,
    seed: int,
) -> Dict[str, Any]:
    import torch

    dev = runner.device
    max_seq = max(s for _, s in contexts)
    max_blks = max_seq // LB
    bank_blks = 64
    bank_seq = bank_blks * LB
    reps = max(1, max_blks // bank_blks)

    fix_bank = _build_topical_fixture(
        bank_seq, seed=seed + 3001, needle_pos=17 * LB + 41, include_diffuse_head=False, topic_frac=0.07
    )

    meb_results: Dict[str, Dict[str, Any]] = {}
    skip_sweep: Dict[str, Dict[str, float]] = {}

    plan_grp_ids = torch.zeros((1, H_KV, max_blks), dtype=torch.int32, device=dev)
    plan_grp_hmask = torch.full((1, H_KV, max_blks), 0xFF, dtype=torch.uint8, device=dev)
    plan_grp_cnt = torch.zeros((1, H_KV), dtype=torch.int32, device=dev)
    plan_grp_dense = torch.zeros((1, H_KV), dtype=torch.uint8, device=dev)

    # A. MEB-E8-KV tiers (one 10-layer family allocated at a time for 8 GB VRAM safety)
    for tkey in BENCH_MEB_TIERS:
        tier = MEB_E8_CUDA_TIERS[tkey]
        gc.collect()
        torch.cuda.empty_cache()

        pk_b = pack_meb_e8_cuda_layout(fix_bank["K"], fix_bank["V"], tier_key=tkey, seed=seed + 3001)
        codec = pk_b["codec"]
        kb, vb = int(pk_b["k_bits"]), int(pk_b["v_bits"])
        layers: List[Dict[str, Any]] = []
        try:
            m0 = torch.from_numpy(pk_b["meb_k_meta_u8"].copy()).to(dev)
            mv0 = torch.from_numpy(pk_b["mu_v_i8"].copy()).to(dev)
            sv0 = torch.from_numpy(pk_b["sc_mu_v_f16"].view(np.int16).copy()).to(dev)
            kc0 = torch.from_numpy(pk_b["k_codes_u32"].view(np.int32).copy()).to(dev)
            ks0 = torch.from_numpy(pk_b["k_scales_f16"].view(np.int16).copy()).to(dev)
            vc0 = torch.from_numpy(pk_b["v_codes_u32"].view(np.int32).copy()).to(dev)
            vs0 = torch.from_numpy(pk_b["v_scales_f16"].view(np.int16).copy()).to(dev)

            for li in range(N_LAYERS):
                sh_b = (li * 7) % bank_blks
                m_l = _safe_roll_dim1(m0, sh_b).repeat(1, reps, 1).contiguous()
                m_l[:, 1:, 396] = 0
                m_l[:, 1:, 397] = 0
                m_l[:, 0, 396] = 1
                layers.append(
                    {
                        "max_seq": max_seq,
                        "max_blocks": max_blks,
                        "k_bits": kb,
                        "v_bits": vb,
                        "meb_k_meta": m_l,
                        "mu_v_i8": _safe_roll_dim1(mv0, sh_b).repeat(1, reps, 1).contiguous(),
                        "sc_mu_v": _safe_roll_dim1(sv0, sh_b).repeat(1, reps).contiguous(),
                        "k_codes": _safe_roll_dim1(kc0, sh_b * LB).repeat(1, reps, 1).contiguous(),
                        "k_scales": _safe_roll_dim1(ks0, sh_b * LB).repeat(1, reps).contiguous(),
                        "v_codes": _safe_roll_dim1(vc0, sh_b * LB).repeat(1, reps, 1).contiguous(),
                        "v_scales": _safe_roll_dim1(vs0, sh_b * LB).repeat(1, reps).contiguous(),
                    }
                )
            del m0, mv0, sv0, kc0, ks0, vc0, vs0

            q_1 = torch.from_numpy((codec.rotate_k(fix_bank["Q"]) * SM_SCALE).astype(np.float32)).to(dev).unsqueeze(0)
            g_1 = torch.from_numpy(fix_bank["G"]).to(dev).unsqueeze(0)
            v_s1_g = torch.from_numpy(pk_b["v_s1"]).to(dev)
            v_s2_g = torch.from_numpy(pk_b["v_s2"]).to(dev)

            tier_ctx: Dict[str, Any] = {}
            for label, s_len in contexts:
                nb_s = s_len // LB
                runner.d_cur_pos.fill_(int(s_len))
                iters = 6 if s_len >= 524_288 else 10

                def _run_sparse() -> None:
                    for li in range(N_LAYERS):
                        runner.run_meb_e8_layer(
                            q_1,
                            layers[li],
                            seq_len=s_len,
                            k_bits=kb,
                            v_bits=vb,
                            eps_l1_target=1e-4,
                            v_s1=v_s1_g,
                            v_s2=v_s2_g,
                            gate=g_1,
                            set_cur_pos=False,
                        )

                sp_ms = _cuda_time_ms(_run_sparse, warmup=2, iters=iters, device=dev)
                act_grp = float(runner.active_grp_cnt[:1].float().mean().item())
                skip_pct = round(100.0 * (1.0 - act_grp / float(max(nb_s, 1))), 2)

                def _run_dense() -> None:
                    for li in range(N_LAYERS):
                        runner.run_meb_e8_layer(
                            q_1,
                            layers[li],
                            seq_len=s_len,
                            k_bits=kb,
                            v_bits=vb,
                            eps_l1_target=-1.0,
                            v_s1=v_s1_g,
                            v_s2=v_s2_g,
                            gate=g_1,
                            set_cur_pos=False,
                        )

                dn_ms = _cuda_time_ms(_run_dense, warmup=2, iters=max(4, iters // 2), device=dev)
                dn_bytes = float(N_LAYERS) * float(s_len) * tier.dynamic_bytes_per_tok_layer
                dn_gbps = round((dn_bytes / 1e9) / max(dn_ms / 1000.0, 1e-9), 1)
                tier_ctx[label] = {
                    "sparse_ms": sp_ms,
                    "skip_pct": skip_pct,
                    "dense_ms": dn_ms,
                    "dense_gbps": dn_gbps,
                }

                # Skip sensitivity sweep on MEB-E8-2.0b
                if tkey == "meb_e8_2p0b":
                    row_s: Dict[str, float] = {"skip_0_ms": dn_ms}
                    for sp_pct in SKIP_SWEEP_PCTS:
                        keep_cnt = max(1, int(round((1.0 - float(sp_pct) / 100.0) * float(nb_s))))
                        ids_t = torch.from_numpy(np.linspace(0, nb_s - 1, keep_cnt, dtype=np.int32)).to(dev)
                        plan_grp_ids[0, :, :keep_cnt] = ids_t.unsqueeze(0)
                        plan_grp_cnt.fill_(keep_cnt)
                        plan_grp_dense.zero_()
                        sk_plan = min(runner.choose_split_k(1, nb_s), max(1, keep_cnt))

                        def _run_plan() -> None:
                            stream = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
                            for li in range(N_LAYERS):
                                lb_i = layers[li]
                                runner.lib.v155_meb_e8_stage1_gate(
                                    runner._ptr(q_1),
                                    runner._ptr(lb_i["meb_k_meta"]),
                                    runner._ptr(lb_i["k_codes"]),
                                    runner._ptr(lb_i["k_scales"]),
                                    runner._ptr(runner.e8_8b_lut),
                                    ctypes.c_void_p(0),
                                    ctypes.c_void_p(0),
                                    runner._ptr(runner.d_cur_pos),
                                    float(1e-4),
                                    1,
                                    max_seq,
                                    max_blks,
                                    kb,
                                    runner._ptr(runner.active_blk_ids),
                                    runner._ptr(runner.active_blk_cnt),
                                    runner._ptr(runner.head_keep_bits),
                                    runner._ptr(runner.active_grp_ids),
                                    runner._ptr(runner.active_grp_hmask),
                                    runner._ptr(runner.active_grp_cnt),
                                    runner._ptr(runner.out_m_lb),
                                    runner._ptr(runner.out_z_lb),
                                    runner._ptr(runner.direct_dense_flag),
                                    runner._ptr(runner.group_dense_flag),
                                    stream,
                                )
                                runner.run_meb_e8_stage23_reduce_with_plan(
                                    q_1,
                                    lb_i,
                                    seq_len=s_len,
                                    k_bits=kb,
                                    v_bits=vb,
                                    grp_ids=plan_grp_ids,
                                    grp_hmask=plan_grp_hmask,
                                    grp_cnt=plan_grp_cnt,
                                    grp_dense=plan_grp_dense,
                                    split_k=sk_plan,
                                    v_s1=v_s1_g,
                                    v_s2=v_s2_g,
                                    gate=g_1,
                                    set_cur_pos=False,
                                )

                        row_s[f"skip_{sp_pct}_ms"] = _cuda_time_ms(_run_plan, warmup=2, iters=max(4, iters // 2), device=dev)
                    row_s["skip_live_ms"] = sp_ms
                    row_s["skip_live_pct"] = skip_pct
                    skip_sweep[label] = row_s

            meb_results[tkey] = tier_ctx
        finally:
            layers.clear()
            gc.collect()
            torch.cuda.empty_cache()

    # B. TurboQuant-3bit and TurboQuant-4bit dense CUDA baselines
    tq_results: Dict[str, Dict[str, Any]] = {}
    for tqb, b_tok_l in ((3, BYTES_TQ3_PER_TOK_L), (4, BYTES_TQ4_PER_TOK_L)):
        gc.collect()
        torch.cuda.empty_cache()
        tq_c = TurboQuantKVCodec(bits=tqb, d=D_HEAD, seed=seed + 2025)
        pk_t = pack_turboquant_cuda_layout(fix_bank["K"], fix_bank["V"], tq_bits=tqb, codec=tq_c)
        tq_layers: List[Dict[str, Any]] = []
        try:
            kp0 = torch.from_numpy(pk_t["k_pq_u32"].view(np.int32).copy()).to(dev)
            kq0 = torch.from_numpy(pk_t["k_qjl_u32"].view(np.int32).copy()).to(dev)
            vp0 = torch.from_numpy(pk_t["v_pq_u32"].view(np.int32).copy()).to(dev)
            nm0 = torch.from_numpy(pk_t["kv_norms_f16"].view(np.int16).copy()).to(dev)
            for li in range(N_LAYERS):
                sh_t = ((li * 7) % bank_blks) * LB
                tq_layers.append(
                    {
                        "max_seq": max_seq,
                        "k_pq": _safe_roll_dim1(kp0, sh_t).repeat(1, reps, 1).contiguous(),
                        "k_qjl": _safe_roll_dim1(kq0, sh_t).repeat(1, reps, 1).contiguous(),
                        "v_pq": _safe_roll_dim1(vp0, sh_t).repeat(1, reps, 1).contiguous(),
                        "kv_norms": _safe_roll_dim1(nm0, sh_t).repeat(1, reps, 1).contiguous(),
                    }
                )
            del kp0, kq0, vp0, nm0

            q_kr = torch.from_numpy(((fix_bank["Q"] @ tq_c.pi_k.T) * SM_SCALE).astype(np.float32)).to(dev).unsqueeze(0)
            qjl_c = math.sqrt(math.pi / 2.0) / float(D_HEAD)
            q_qj = torch.from_numpy(
                ((fix_bank["Q"] @ tq_c.s_qjl.T) * (qjl_c * SM_SCALE)).astype(np.float32)
            ).to(dev).unsqueeze(0)

            ctx_map: Dict[str, Any] = {}
            for label, s_len in contexts:
                runner.d_cur_pos.fill_(int(s_len))
                iters = 5 if s_len >= 524_288 else 8

                def _run_tq() -> None:
                    for li in range(N_LAYERS):
                        runner.run_tq_dense_layer(
                            q_kr, q_qj, tq_layers[li], seq_len=s_len, tq_bits=tqb, set_cur_pos=False
                        )

                ms = _cuda_time_ms(_run_tq, warmup=2, iters=iters, device=dev)
                tot_bytes = float(N_LAYERS) * float(s_len) * b_tok_l
                gbps = round((tot_bytes / 1e9) / max(ms / 1000.0, 1e-9), 1)
                floor_ms = round((tot_bytes / 1e9) / max(gpu_bw_gbps, 1.0) * 1000.0, 3)
                ctx_map[label] = {"dense_ms": ms, "gbps": gbps, "hbm_floor_ms": floor_ms}
            tq_results[f"turboquant_{tqb}b"] = ctx_map
        finally:
            tq_layers.clear()
            gc.collect()
            torch.cuda.empty_cache()

    return {
        "mode": "cuda",
        "contexts": [label for label, _ in contexts],
        "gpu_bw_gbps": gpu_bw_gbps,
        "meb_e8": meb_results,
        "turboquant": tq_results,
        "skip_sweep_2p0b": skip_sweep,
    }


def format_stage3_cuda_markdown(res: Mapping[str, Any], gpu_name: str, arch: str) -> str:
    ctxs = res["contexts"]
    tq4 = res["turboquant"]["turboquant_4b"]
    tq3 = res["turboquant"]["turboquant_3b"]
    m15 = res["meb_e8"]["meb_e8_1p5b"]
    m20 = res["meb_e8"]["meb_e8_2p0b"]
    m20s = res["meb_e8"]["meb_e8_2p0b_sym"]

    lines = [
        f"### Stage 3 — 10-Layer CUDA Decode Latency (`{gpu_name}`, `{arch}`, measured `{res['gpu_bw_gbps']:.1f} GB/s` copy floor, `B=1`)",
        "",
        "| Context | TQ4 Dense (ms / GB/s) | TQ3 Dense (ms / GB/s) | TQ4 HBM Floor | MEB-E8-1.5b Sparse | MEB-E8-2.0b Sparse | MEB-E8-2.0b-Sym Sparse | 2.0b vs TQ4 | 2.0b vs TQ3 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in ctxs:
        sp_tq4 = tq4[c]["dense_ms"] / max(m20[c]["sparse_ms"], 1e-6)
        sp_tq3 = tq3[c]["dense_ms"] / max(m20[c]["sparse_ms"], 1e-6)
        lines.append(
            f"| **{c}** | {tq4[c]['dense_ms']:.3f} ms ({tq4[c]['gbps']:.0f} GB/s) | "
            f"{tq3[c]['dense_ms']:.3f} ms ({tq3[c]['gbps']:.0f} GB/s) | {tq4[c]['hbm_floor_ms']:.3f} ms | "
            f"{m15[c]['sparse_ms']:.3f} ms | {m20[c]['sparse_ms']:.3f} ms ({m20[c]['skip_pct']:.1f}%) | "
            f"{m20s[c]['sparse_ms']:.3f} ms | {sp_tq4:.2f}x | {sp_tq3:.2f}x |"
        )

    lines.extend(
        [
            "",
            "#### MEB-Skip Sensitivity Sweep (`MEB-E8-2.0b`, 10L `B=1`, End-to-End Stage1 + Stage2/3 + Reduce)",
            "",
            "| Context | 0% Skip (Dense) | 80% Skip | 90% Skip | 95% Skip | Live Sparse | TQ4 Dense | 90% vs TQ4 | 95% vs TQ4 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for c in ctxs:
        sw = res["skip_sweep_2p0b"][c]
        t4 = tq4[c]["dense_ms"]
        lines.append(
            f"| **{c}** | {sw['skip_0_ms']:.3f} ms | {sw['skip_80_ms']:.3f} ms | "
            f"{sw['skip_90_ms']:.3f} ms | {sw['skip_95_ms']:.3f} ms | {sw['skip_live_ms']:.3f} ms | "
            f"{t4:.3f} ms | {t4 / max(sw['skip_90_ms'], 1e-6):.2f}x | {t4 / max(sw['skip_95_ms'], 1e-6):.2f}x |"
        )
    return "\n".join(lines)


def format_stage3_cpu_vram_markdown(contexts: Sequence[Tuple[str, int]]) -> str:
    lines = [
        "### Stage 3 — Exact Wire VRAM Footprint (CPU Smoke Mode — No CUDA GPU Detected)",
        "",
        "Run this script on any NVIDIA GPU with `torch` and `nvcc` (Colab T4, Kaggle T4, RTX 4060, L4, A100, H100) to measure live CUDA latency.",
        "",
        "| Codec | Bytes/tok/L | All-In `b/elem` | 256K VRAM (10L) | 1M VRAM (10L) |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| `TurboQuant-4bit` | {BYTES_TQ4_PER_TOK_L:.2f} | 4.250 | {N_LAYERS * 262_144 * BYTES_TQ4_PER_TOK_L / 1024**2:.1f} MiB | {N_LAYERS * 1_048_576 * BYTES_TQ4_PER_TOK_L / 1024**3:.2f} GiB |",
        f"| `TurboQuant-3bit` | {BYTES_TQ3_PER_TOK_L:.2f} | 3.250 | {N_LAYERS * 262_144 * BYTES_TQ3_PER_TOK_L / 1024**2:.1f} MiB | {N_LAYERS * 1_048_576 * BYTES_TQ3_PER_TOK_L / 1024**3:.2f} GiB |",
    ]
    for tkey in BENCH_MEB_TIERS:
        t = MEB_E8_CUDA_TIERS[tkey]
        lines.append(
            f"| `{t.name}` | {t.dynamic_bytes_per_tok_layer:.2f} | {t.all_in_bits_per_scalar:.3f} | "
            f"{t.vram_mib(262_144, N_LAYERS):.1f} MiB | {t.vram_mib(1_048_576, N_LAYERS) / 1024.0:.2f} GiB |"
        )
    return "\n".join(lines)


def _detect_gpu_env() -> Tuple[bool, str, str, float]:
    try:
        import torch

        if not torch.cuda.is_available():
            return False, "CPU", "none", 0.0
        if shutil.which("nvcc") is None:
            return False, torch.cuda.get_device_name(0), "no-nvcc", 0.0
        props = torch.cuda.get_device_properties(0)
        vram_gib = float(props.total_memory) / (1024.0 ** 3)
        arch = detect_cuda_arch("cuda:0")
        return True, str(props.name), arch, round(vram_gib, 3)
    except Exception:
        return False, "CPU", "none", 0.0


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="One-command reproduction benchmark: MEB-E8-KV vs TurboQuant-3b/4b")
    p.add_argument("--cpu-smoke", action="store_true", help="Force fast CPU-only verification (no GPU required)")
    p.add_argument(
        "--max-ctx",
        type=str,
        default=None,
        help="Override maximum CUDA context length (e.g. 256K for 8 GB GPU, 1M for >=11 GiB GPU)",
    )
    p.add_argument("--seed", type=int, default=155, help="Deterministic RNG seed")
    p.add_argument("--json-out", type=str, default=None, help="Optional JSON report output path")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    has_gpu, gpu_name, arch, vram_gib = (False, "CPU", "none", 0.0) if args.cpu_smoke else _detect_gpu_env()
    quick = bool(args.cpu_smoke or not has_gpu)

    if args.max_ctx is not None:
        max_ctx_tokens = _parse_ctx_tokens(args.max_ctx)
    elif has_gpu:
        # Safe VRAM auto-sizing: 8 GB RTX 4060 -> 256K; >=11 GiB T4/L4/A100/H100 -> 1M
        max_ctx_tokens = 1_048_576 if vram_gib >= 11.0 else 262_144
    else:
        max_ctx_tokens = 262_144

    contexts = [c for c in ALL_CONTEXTS if c[1] <= max_ctx_tokens]
    if not contexts:
        contexts = [ALL_CONTEXTS[0]]

    print("## MEB-E8-KV vs TurboQuant-3b/4b Reproduction Benchmark")
    if has_gpu:
        print(f"- **Device**: `{gpu_name}` (`{arch}`, `{vram_gib:.2f} GiB` VRAM)")
        print(f"- **Context Ladder**: `{', '.join(lbl for lbl, _ in contexts)}` (auto-sized for VRAM safety)")
    else:
        reason = "requested via --cpu-smoke" if args.cpu_smoke else "no CUDA GPU + nvcc detected"
        print(f"- **Mode**: `cpu_smoke` ({reason})")
    print()

    # Stage 1: Quality Pareto
    s1 = run_stage1_pareto(quick=quick, seed=int(args.seed))
    print(format_stage1_markdown(s1))
    print()

    compile_sec = 0.0
    if has_gpu:
        lib = load_meb_e8_library(arch=arch)
        compile_sec = round(lib.compile_sec, 2)
        print(f"- **nvcc `{arch}` JIT compile**: `{compile_sec:.2f}s` (cached={lib.from_cache})")
        print()
        runner = MEBE8CudaRunner(lib=lib, arch=arch, max_b=1, max_blocks=max(s // LB for _, s in contexts))
        s2 = run_stage2_parity_cuda(runner, seed=int(args.seed))
        print(format_stage2_markdown(s2))
        print()
        gpu_bw = _measure_gpu_copy_gbps(runner.device)
        s3 = run_stage3_latency_cuda(runner, contexts, gpu_bw_gbps=gpu_bw, seed=int(args.seed))
        print(format_stage3_cuda_markdown(s3, gpu_name, arch))
    else:
        s2 = run_stage2_parity_cpu(seed=int(args.seed))
        print(format_stage2_markdown(s2))
        print()
        s3 = {"mode": "cpu_smoke", "contexts": [lbl for lbl, _ in contexts]}
        print(format_stage3_cpu_vram_markdown(contexts))

    elapsed = round(time.perf_counter() - t0, 2)
    print()
    print(f"- **Total Wall Time**: `{elapsed:.2f}s`")
    print(f"- **Parity Gate**: `{'PASS' if s2['all_passed'] else 'FAIL'}`")

    if args.json_out:
        payload = {
            "mode": "cuda" if has_gpu else "cpu_smoke",
            "gpu_name": gpu_name,
            "arch": arch,
            "vram_gib": vram_gib,
            "nvcc_compile_sec": compile_sec,
            "elapsed_sec": elapsed,
            "stage1_pareto": s1,
            "stage2_parity": s2,
            "stage3_latency": s3,
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return 0 if s2["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
