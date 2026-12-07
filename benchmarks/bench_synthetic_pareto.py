#!/usr/bin/env python3
"""Reproducible pure-NumPy benchmark comparing MEB-E8-KV against TurboQuant-3b/4b.

Evaluates both:
  1. Full-rank GQA-8 KV geometry (H_q=16, H_kv=2, D=256) with power-law spectrum,
     RoPE/NoPE energy split, BOS sink, planted distant needles, and diffuse heads.
  2. Adversarial 100% isotropic full-rank OOD keys and values (zero low-rank structure).
  3. Topical long-context MEB active block-skipping certification (||p_meb - p_dense||_1 <= 1e-4).

Usage:
  python benchmarks/bench_synthetic_pareto.py --quick
  python benchmarks/bench_synthetic_pareto.py --seq-len 2048 --n-queries 12
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

# Allow running directly from a fresh clone before `pip install -e .`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from meb_e8_kv.codec import (
    DEFAULT_BLOCK_SIZE,
    DEFAULT_HEAD_DIM,
    MEBE8Codec,
    MEBE8Config,
    TurboQuantKVCodec,
    cosine_sim,
    exact_fp32_attend,
    sqnr_db,
)

H_Q = 16
H_KV = 2
GQA_RATIO = H_Q // H_KV
D_HEAD = DEFAULT_HEAD_DIM
D_ROPE = 64
D_NOPE = D_HEAD - D_ROPE
D_V = DEFAULT_HEAD_DIM
LB = DEFAULT_BLOCK_SIZE
N_FA_LAYERS = 10
SM_SCALE = 1.0 / math.sqrt(float(D_HEAD))


def generate_fullrank_kv_regime(
    *,
    seq_len: int = 2048,
    n_queries: int = 12,
    isotropic_ood: bool = False,
    plant_needles: bool = True,
    seed: int = 155,
) -> Dict[str, Any]:
    """Generate realistic full-rank GQA-8 KV activations or isotropic OOD stress fixture."""
    rng = np.random.default_rng(seed)
    if seq_len % LB != 0 or seq_len < 4 * LB:
        raise ValueError(f"seq_len must be a multiple of {LB} and >= {4 * LB}, got {seq_len}")
    nb = seq_len // LB

    if isotropic_ood:
        K_eval = rng.standard_normal((H_KV, seq_len, D_HEAD)).astype(np.float32) * 0.72
        V_eval = rng.standard_normal((H_KV, seq_len, D_V)).astype(np.float32) * 0.72
    else:
        kn_dim = H_KV * D_NOPE
        v_dim = H_KV * D_V
        sv_k = np.arange(1, kn_dim + 1, dtype=np.float64) ** (-0.34)
        sv_v = np.arange(1, v_dim + 1, dtype=np.float64) ** (-0.24)
        U_k = np.linalg.qr(rng.standard_normal((kn_dim, kn_dim)))[0]
        U_v = np.linalg.qr(rng.standard_normal((v_dim, v_dim)))[0]
        mu_k_true = rng.standard_normal((H_KV, D_NOPE))
        mu_k_true = mu_k_true / np.sqrt(np.mean(mu_k_true ** 2)) * math.sqrt(0.072 / 0.928)
        mu_v_true = rng.standard_normal((H_KV, D_V))
        mu_v_true = mu_v_true / np.sqrt(np.mean(mu_v_true ** 2)) * math.sqrt(0.060 / 0.940)
        kr_gain = math.sqrt((0.202 / 0.798) * (float(D_NOPE) / float(D_ROPE)) * (1.0 + 0.072 / 0.928))

        zk = (
            math.sqrt(0.24) * rng.standard_normal((nb, 1, kn_dim))
            + math.sqrt(0.76) * rng.standard_normal((nb, LB, kn_dim))
        ).reshape(seq_len, kn_dim)
        zv = (
            math.sqrt(0.20) * rng.standard_normal((nb, 1, v_dim))
            + math.sqrt(0.80) * rng.standard_normal((nb, LB, v_dim))
        ).reshape(seq_len, v_dim)
        kn = ((zk * sv_k[None, :]) @ U_k.T).reshape(seq_len, H_KV, D_NOPE).transpose(1, 0, 2)
        vv = ((zv * sv_v[None, :]) @ U_v.T).reshape(seq_len, H_KV, D_V).transpose(1, 0, 2)
        kn = kn / max(float(np.sqrt(np.mean(kn ** 2))), 1e-8) + mu_k_true[:, None, :]
        vv = vv / max(float(np.sqrt(np.mean(vv ** 2))), 1e-8) + mu_v_true[:, None, :]

        kr_raw = (
            math.sqrt(0.30) * rng.standard_normal((H_KV, nb, 1, D_ROPE))
            + math.sqrt(0.70) * rng.standard_normal((H_KV, nb, LB, D_ROPE))
        ).reshape(H_KV, seq_len, D_ROPE)
        kr = kr_raw / max(float(np.sqrt(np.mean(kr_raw ** 2))), 1e-8) * kr_gain
        K_eval = np.concatenate([kr, kn], axis=-1).astype(np.float32)
        V_eval = vv.astype(np.float32)
        K_eval[:, 0, :] *= 2.0
        V_eval[:, 0, :] *= 1.4

    Q_eval = np.empty((n_queries, H_Q, D_HEAD), dtype=np.float32)
    gate_eval = rng.standard_normal((n_queries, H_Q, D_V)).astype(np.float32)
    needle_positions: List[int] = []
    used: set[int] = set()
    fracs = np.linspace(0.20, 0.80, n_queries)
    for qi, fr in enumerate(fracs):
        blk = max(1, min(max(1, nb - 2), int(round(float(fr) * float(nb)))))
        p = blk * LB + (23 + 17 * qi) % LB
        while p in used:
            p = blk * LB + int(rng.integers(0, LB))
        used.add(p)
        needle_positions.append(p)

        for hkv in range(H_KV):
            h0, h1 = hkv * GQA_RATIO, (hkv + 1) * GQA_RATIO
            q_grp = rng.standard_normal(D_HEAD).astype(np.float32)
            b_std = max(float(np.std((K_eval[hkv] @ q_grp) * SM_SCALE)), 1e-6)
            q_grp *= 1.45 / b_std
            if plant_needles:
                cur = float(np.dot(K_eval[hkv, p], q_grp) * SM_SCALE)
                qn2 = max(float(np.dot(q_grp, q_grp) * SM_SCALE), 1e-6)
                K_eval[hkv, p] = K_eval[hkv, p] + ((28.0 - cur) / qn2) * q_grp
                V_eval[hkv, p] = (
                    V_eval[hkv, p] + rng.standard_normal(D_V).astype(np.float32) * 1.1
                ).astype(np.float32)
            for hq in range(h0, h1):
                if hq == h1 - 1:
                    q_d = rng.standard_normal(D_HEAD).astype(np.float32)
                    q_d *= 1.45 / max(float(np.std((K_eval[hkv] @ q_d) * SM_SCALE)), 1e-6)
                    Q_eval[qi, hq] = (0.30 * q_grp + 0.95 * q_d).astype(np.float32)
                else:
                    q_j = rng.standard_normal(D_HEAD).astype(np.float32)
                    q_j *= 0.25 / max(float(np.std((K_eval[hkv] @ q_j) * SM_SCALE)), 1e-6)
                    Q_eval[qi, hq] = (q_grp + q_j).astype(np.float32)

    return {
        "K_eval": K_eval,
        "V_eval": V_eval,
        "Q_eval": Q_eval,
        "gate_eval": gate_eval,
        "needle_positions": needle_positions,
    }


def evaluate_pareto(
    K_eval: np.ndarray,
    V_eval: np.ndarray,
    Q_eval: np.ndarray,
    gate_eval: np.ndarray,
    *,
    tiers: Sequence[str] = ("1.5b", "2.0b", "2.0b-sym", "2.5b", "3.0b"),
    needle_positions: Sequence[int] | None = None,
    eps_l1_target: float = 1e-4,
    seed: int = 155,
) -> Dict[str, Any]:
    """Run head-to-head MEB-E8-KV vs TurboQuant-3b/4b evaluation."""
    t0 = time.perf_counter()
    tq4 = TurboQuantKVCodec(bits=4, d=D_HEAD, seed=seed + 10)
    tq3 = TurboQuantKVCodec(bits=3, d=D_HEAD, seed=seed + 20)
    meb_codecs: Dict[str, MEBE8Codec] = {
        tk: MEBE8Codec(MEBE8Config.from_tier(tk, head_dim=D_HEAD, block_size=LB, seed=seed + 100 + i * 7))
        for i, tk in enumerate(tiers)
    }

    st_tq4 = tq4.compress(K_eval, V_eval)
    st_tq3 = tq3.compress(K_eval, V_eval)
    st_meb = {k: c.compress(K_eval, V_eval) for k, c in meb_codecs.items()}

    keys = ["turboquant_4b", "turboquant_3b"] + [f"meb_e8_{tk}" for tk in tiers]
    acc: Dict[str, Dict[str, List[Any]]] = {
        k: {
            "out_ref": [],
            "out_est": [],
            "l1": [],
            "niah": [],
            "meb_skip": [],
            "meb_l1": [],
        }
        for k in keys
    }

    n_q = int(Q_eval.shape[0])
    for qi in range(n_q):
        Q, G = Q_eval[qi], gate_eval[qi]
        _, p_ref, o_ref = exact_fp32_attend(Q, K_eval, V_eval, gate=G, sm_scale=SM_SCALE)
        p_star = int(needle_positions[qi]) if needle_positions is not None else -1

        rows: List[Tuple[str, np.ndarray, np.ndarray, float, float]] = []
        _, p4, o4 = tq4.attend(Q, st_tq4, gate=G, sm_scale=SM_SCALE)
        rows.append(("turboquant_4b", p4, o4, 0.0, 0.0))
        _, p3, o3 = tq3.attend(Q, st_tq3, gate=G, sm_scale=SM_SCALE)
        rows.append(("turboquant_3b", p3, o3, 0.0, 0.0))

        for tk in tiers:
            c = meb_codecs[tk]
            st = st_meb[tk]
            _, pd, od, _ = c.attend(Q, st, gate=G, use_meb_gate=False, sm_scale=SM_SCALE)
            _, pm, _, mm = c.attend(Q, st, gate=G, use_meb_gate=True, eps_l1_target=eps_l1_target, sm_scale=SM_SCALE)
            rows.append(
                (
                    f"meb_e8_{tk}",
                    pd,
                    od,
                    float(mm["blocks_skipped_pct"]),
                    float(np.max(np.sum(np.abs(pm - pd), axis=-1))),
                )
            )

        for key, p_hat, o_hat, skip_pct, meb_l1 in rows:
            acc[key]["out_ref"].append(o_ref)
            acc[key]["out_est"].append(o_hat)
            acc[key]["l1"].extend(np.sum(np.abs(p_hat - p_ref), axis=-1).tolist())
            if p_star >= 0:
                acc[key]["niah"].append(float(np.mean(np.argmax(p_hat, axis=-1) == p_star)))
            acc[key]["meb_skip"].append(skip_pct)
            acc[key]["meb_l1"].append(meb_l1)

    methods: Dict[str, Dict[str, Any]] = {}
    for key in keys:
        d = acc[key]
        o_ref_all = np.concatenate(d["out_ref"], axis=0)
        o_est_all = np.concatenate(d["out_est"], axis=0)
        sqnr = round(sqnr_db(o_ref_all, o_est_all), 2)
        if key == "turboquant_4b":
            b_elem = 4.25
            b_tok = 544.0
            label = "TurboQuant-4bit (3b PQ + 1b QJL)"
        elif key == "turboquant_3b":
            b_elem = 3.25
            b_tok = 416.0
            label = "TurboQuant-3bit (2b PQ + 1b QJL)"
        else:
            tk = key.removeprefix("meb_e8_")
            cfg = meb_codecs[tk].config
            b_elem = float(st_meb[tk]["rate_telemetry"]["empirical_all_in_b_elem"])
            b_tok = cfg.total_bytes_per_token(H_KV)
            label = f"MEB-E8-{tk} (K{cfg.resolved_k_bits:.2f}/V{cfg.resolved_v_bits:.2f})"

        vram_1m_gib = (N_FA_LAYERS * 1_048_576 * b_tok) / (1024.0 ** 3)
        max_meb_l1 = float(np.max(d["meb_l1"]))
        methods[key] = {
            "label": label,
            "all_in_bits": round(b_elem, 3),
            "vram_1m_10l_gib": round(vram_1m_gib, 2),
            "sqnr_db": sqnr,
            "db_per_bit": round(sqnr / max(b_elem, 1e-6), 2),
            "cosine": round(cosine_sim(o_ref_all, o_est_all), 5),
            "softmax_l1": round(float(np.mean(d["l1"])), 4),
            "niah_pct": round(100.0 * float(np.mean(d["niah"])), 1) if d["niah"] else None,
            "meb_max_l1": max_meb_l1,
            "meb_certified": bool(max_meb_l1 <= eps_l1_target + 1e-12),
        }

    return {
        "seq_len": int(K_eval.shape[1]),
        "n_queries": n_q,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "methods": methods,
    }


def run_topical_meb_skip_check(seq_len: int = 2048, seed: int = 155) -> Dict[str, Any]:
    """Measure active MEB block skipping and L1 certification on a topical retrieval sequence."""
    rng = np.random.default_rng(seed + 4096)
    nb = seq_len // LB
    blk_mu = rng.standard_normal((H_KV, nb, 1, D_HEAD)).astype(np.float32) * 0.90
    tok_ep = rng.standard_normal((H_KV, nb, LB, D_HEAD)).astype(np.float32) * 0.12
    K_meb = (blk_mu + tok_ep).reshape(H_KV, seq_len, D_HEAD)
    V_meb = rng.standard_normal((H_KV, seq_len, D_V)).astype(np.float32)
    p_nd = (nb // 2) * LB + 41

    Q_meb = np.empty((H_Q, D_HEAD), dtype=np.float32)
    G_meb = rng.standard_normal((H_Q, D_V)).astype(np.float32)
    for hkv in range(H_KV):
        h0, h1 = hkv * GQA_RATIO, (hkv + 1) * GQA_RATIO
        qg = rng.standard_normal(D_HEAD).astype(np.float32)
        qg = qg / max(float(np.linalg.norm(qg)), 1e-6) * 14.0
        K_meb[hkv, p_nd] = qg * 2.5
        for hq in range(h0, h1):
            Q_meb[hq] = (qg + rng.standard_normal(D_HEAD).astype(np.float32) * 0.25).astype(np.float32)

    codec = MEBE8Codec(MEBE8Config.from_tier("2.0b-sym", head_dim=D_HEAD, block_size=LB, seed=seed))
    state = codec.compress(K_meb, V_meb)
    _, pd, od, _ = codec.attend(Q_meb, state, gate=G_meb, use_meb_gate=False, sm_scale=SM_SCALE)
    _, pm, om, mm = codec.attend(Q_meb, state, gate=G_meb, use_meb_gate=True, eps_l1_target=1e-4, sm_scale=SM_SCALE)
    max_l1 = float(np.max(np.sum(np.abs(pm - pd), axis=-1)))
    return {
        "seq_len": seq_len,
        "blocks_skipped_pct": round(float(mm["blocks_skipped_pct"]), 2),
        "max_l1": max_l1,
        "certified_le_1e4": bool(max_l1 <= 1e-4 + 1e-12),
        "niah_recall_pct": round(100.0 * float(np.mean(np.argmax(pm, axis=-1) == p_nd)), 1),
        "meb_vs_dense_sqnr_db": round(sqnr_db(od, om), 1),
    }


def print_table(title: str, res: Mapping[str, Any]) -> None:
    print("=" * 108)
    print(f"{title}  (S={res['seq_len']}, Q={res['n_queries']}x{H_Q}H, elapsed={res['elapsed_sec']:.2f}s)")
    print("=" * 108)
    hdr = (
        f"  {'Codec':<34} | {'All-In b':>8} | {'1M (10L)':>9} | "
        f"{'SQNR(dB)':>8} | {'dB/bit':>6} | {'Cosine':>7} | {'SoftL1':>6} | {'NIAH':>6} | {'MEB-L1':>8}"
    )
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for k, m in res["methods"].items():
        niah_s = f"{m['niah_pct']:5.1f}%" if m["niah_pct"] is not None else "  n/a "
        meb_s = f"{m['meb_max_l1']:.1e}" if k.startswith("meb_") else "  n/a   "
        print(
            f"  {m['label']:<34} | {m['all_in_bits']:8.3f} | {m['vram_1m_10l_gib']:5.2f} GiB | "
            f"{m['sqnr_db']:8.2f} | {m['db_per_bit']:6.2f} | {m['cosine']:7.5f} | "
            f"{m['softmax_l1']:6.4f} | {niah_s:>6} | {meb_s:>8}"
        )
    print("=" * 108)


def main(argv: List[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Synthetic Pareto benchmark: MEB-E8-KV vs TurboQuant-3b/4b")
    p.add_argument("--quick", action="store_true", help="Fast smoke preset (S=1024, Q=4)")
    p.add_argument("--seq-len", type=int, default=2048, help="Context length (multiple of 128)")
    p.add_argument("--n-queries", type=int, default=8, help="Evaluation query count")
    p.add_argument("--seed", type=int, default=155, help="Deterministic RNG seed")
    p.add_argument("--json-out", type=str, default=None, help="Optional JSON output file")
    args = p.parse_args(argv)

    seq_len = 1024 if args.quick else int(args.seq_len)
    n_queries = 4 if args.quick else int(args.n_queries)
    meb_seq = 2048 if args.quick else 4096

    reg_a = generate_fullrank_kv_regime(seq_len=seq_len, n_queries=n_queries, isotropic_ood=False, seed=args.seed)
    res_a = evaluate_pareto(
        reg_a["K_eval"], reg_a["V_eval"], reg_a["Q_eval"], reg_a["gate_eval"],
        needle_positions=reg_a["needle_positions"], seed=args.seed,
    )
    print_table("Regime A: Full-Rank GQA-8 KV Spectrum", res_a)

    reg_b = generate_fullrank_kv_regime(seq_len=seq_len, n_queries=n_queries, isotropic_ood=True, seed=args.seed + 77)
    res_b = evaluate_pareto(
        reg_b["K_eval"], reg_b["V_eval"], reg_b["Q_eval"], reg_b["gate_eval"],
        needle_positions=reg_b["needle_positions"], seed=args.seed + 77,
    )
    print_table("Regime B: Adversarial 100% Isotropic Full-Rank OOD", res_b)

    meb_check = run_topical_meb_skip_check(seq_len=meb_seq, seed=args.seed)
    print(
        f"Topical MEB Gate (S={meb_check['seq_len']}): "
        f"skip={meb_check['blocks_skipped_pct']:.1f}%, "
        f"max_L1={meb_check['max_l1']:.2e} (certified={meb_check['certified_le_1e4']}), "
        f"NIAH={meb_check['niah_recall_pct']:.1f}%, "
        f"meb_vs_dense={meb_check['meb_vs_dense_sqnr_db']:.1f} dB"
    )

    if args.json_out:
        payload = {"regime_a": res_a, "regime_b": res_b, "topical_meb": meb_check}
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    ok = (
        all(m["meb_certified"] for k, m in res_a["methods"].items() if k.startswith("meb_"))
        and all(m["meb_certified"] for k, m in res_b["methods"].items() if k.startswith("meb_"))
        and meb_check["certified_le_1e4"]
        and meb_check["blocks_skipped_pct"] >= 60.0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
