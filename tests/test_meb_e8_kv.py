"""Unit test suite for standalone meb-e8-kv package."""

from __future__ import annotations

import ast
import math
import unittest
from pathlib import Path
from typing import Any

import numpy as np

from meb_e8_kv import (
    CompressedKVCache,
    MEBE8Codec,
    MEBE8Config,
    MEBE8CudaRunner,
    MEBE8DynamicCache,
    MEBE8KVCache,
    attention_decode,
    certified_meb_attention,
    compress,
    decode_kv_block,
    encode_kv_block,
    meb_mean_topk_attention,
    select_meb_mean_topk_blocks,
)
from meb_e8_kv.codec import (
    TurboQuantKVCodec,
    cosine_sim,
    exact_fp32_attend,
    get_e8_catalog,
    is_valid_e8,
    nearest_e8,
    softmax_f64,
    sqnr_db,
)
from meb_e8_kv.cuda_backend import (
    D_HEAD,
    GQA_RATIO,
    H_KV,
    H_Q,
    LB,
    MEB_E8_CUDA_TIERS,
    SM_SCALE,
    _unpack_8x4b_e8_u32,
    build_e8_8b_lut_u32,
    build_e8_12b_lut_u32,
    decode_e8_voronoi_np,
    pack_meb_e8_cuda_layout,
    pack_turboquant_cuda_layout,
    ref_meb_e8_stage1_gate_np,
    ref_meb_e8_stage23_and_reduce_np,
    ref_tq_dense_decode_np,
    unpack_meb_e8_cuda_layout,
    verify_meb_e8_abi_parity,
)


class _MockTorchTensor:
    """Minimal duck-typed tensor to verify MEBE8DynamicCache preserves caller tensor types."""

    def __init__(self, data: np.ndarray, device: str = "cpu") -> None:
        self._data = np.asarray(data)
        self.dtype = self._data.dtype
        self.device = device
        self.shape = self._data.shape

    def detach(self) -> "_MockTorchTensor":
        return self

    def cpu(self) -> "_MockTorchTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._data


class TestFWHTAndE8Lattice(unittest.TestCase):
    def test_fwht_orthogonality_exact_and_padded(self) -> None:
        rng = np.random.default_rng(155)
        for dim in (64, 96, 128, 192, 256):
            codec = MEBE8Codec(MEBE8Config(bits=2.0, head_dim=dim, seed=155))
            a = rng.standard_normal((12, dim)).astype(np.float32)
            b = rng.standard_normal((24, dim)).astype(np.float32)
            dot_orig = a @ b.T
            dot_rot = codec.rotate_k(a) @ codec.rotate_k(b).T
            v_rt = codec.irotate_v(codec.rotate_v(a))
            k_rt = codec.irotate_k(codec.rotate_k(a))
            self.assertLess(float(np.max(np.abs(dot_orig - dot_rot))), 1e-4, f"dim={dim}")
            self.assertLess(float(np.max(np.abs(a - v_rt))), 1e-4, f"dim={dim}")
            self.assertLess(float(np.max(np.abs(a - k_rt))), 1e-4, f"dim={dim}")

    def test_e8_membership_and_bijective_leader_pack(self) -> None:
        rng = np.random.default_rng(2025)
        cat = get_e8_catalog(max_m=6)
        z8 = rng.standard_normal((256, 8)).astype(np.float64) * 0.85
        q8 = nearest_e8(z8)
        self.assertTrue(is_valid_e8(q8))
        checked = 0
        for row in q8:
            m_val = int(round(float(np.sum(row * row)) / 2.0))
            if m_val <= 6:
                sm, idx = cat.pack_point(row)
                rec = cat.unpack_point(sm, idx)
                self.assertTrue(np.allclose(row, rec, atol=1e-9))
                checked += 1
        self.assertGreaterEqual(checked, 200)

    def test_e8_voronoi_fp32_and_smem_luts_bitexact(self) -> None:
        lut8_u32, pts8_f32 = build_e8_8b_lut_u32()
        lut12_u32, pts12_f32 = build_e8_12b_lut_u32()
        self.assertEqual(float(np.max(np.abs(pts8_f32 - _unpack_8x4b_e8_u32(lut8_u32)))), 0.0)
        self.assertEqual(float(np.max(np.abs(pts12_f32 - _unpack_8x4b_e8_u32(lut12_u32)))), 0.0)

        rng = np.random.default_rng(314)
        for r in (3, 4, 5, 6, 7):
            codes = np.arange(4096, dtype=np.uint32) if r == 3 else rng.integers(
                0, 1 << (4 * r), size=1024, dtype=np.uint32
            )
            q_f64 = decode_e8_voronoi_np(codes, r, use_fp32_mirror=False)
            q_f32 = decode_e8_voronoi_np(codes, r, use_fp32_mirror=True)
            self.assertEqual(float(np.max(np.abs(q_f64 - q_f32))), 0.0)
            self.assertTrue(is_valid_e8(q_f32.astype(np.float64)))


class TestUnbiasedRadialKeyScaling(unittest.TestCase):
    def test_unbiased_alpha_k_eliminates_mmse_shrinkage(self) -> None:
        rng = np.random.default_rng(77)
        K = rng.standard_normal((2, 512, 256)).astype(np.float32)
        V = rng.standard_normal((2, 512, 256)).astype(np.float32)
        Q = rng.standard_normal((32, 256)).astype(np.float32)

        c_unb = MEBE8Codec(MEBE8Config(bits=1.5, k_bits=1.5, v_bits=1.5, k_scale_mode="unbiased", use_block_mean=False, seed=77))
        c_mmse = MEBE8Codec(MEBE8Config(bits=1.5, k_bits=1.5, v_bits=1.5, k_scale_mode="mmse", use_block_mean=False, seed=77))

        st_unb = c_unb.compress(K, V)
        st_mmse = c_mmse.compress(K, V)
        k_hat_unb, _ = c_unb.decode(st_unb)
        k_hat_mmse, _ = c_mmse.decode(st_mmse)

        # Measure linear regression slope <q, k_hat> / <q, k> over random queries:
        # MMSE shrinks inner products by factor ~ (1 - D/sigma^2) < 0.90 at 1.5b;
        # unbiased radial scaling alpha_K = ||dk||^2 / <dk, q_E8> restores slope ~ 1.00.
        dots_true = (K.reshape(-1, 256) @ Q.T).reshape(-1)
        dots_unb = (k_hat_unb.reshape(-1, 256) @ Q.T).reshape(-1)
        dots_mmse = (k_hat_mmse.reshape(-1, 256) @ Q.T).reshape(-1)

        slope_unb = float(np.dot(dots_true, dots_unb) / np.dot(dots_true, dots_true))
        slope_mmse = float(np.dot(dots_true, dots_mmse) / np.dot(dots_true, dots_true))

        self.assertLess(abs(slope_unb - 1.0), 0.02, f"Unbiased slope={slope_unb:.4f} should be ~1.0")
        self.assertLess(slope_mmse, 0.92, f"MMSE slope={slope_mmse:.4f} should show shrinkage")
        self.assertLess(abs(slope_unb - 1.0), abs(slope_mmse - 1.0) * 0.25)


class TestCertifiedMEBAttention(unittest.TestCase):
    def test_meb_certified_sharp_and_diffuse_heads(self) -> None:
        rng = np.random.default_rng(4096)
        seq_len = 4096
        nb = seq_len // LB
        blk_mu = rng.standard_normal((H_KV, nb, 1, D_HEAD)).astype(np.float32) * 0.90
        tok_ep = rng.standard_normal((H_KV, nb, LB, D_HEAD)).astype(np.float32) * 0.12
        K = (blk_mu + tok_ep).reshape(H_KV, seq_len, D_HEAD)
        V = rng.standard_normal((H_KV, seq_len, D_HEAD)).astype(np.float32)
        p_nd = 17 * LB + 41

        Q = np.empty((H_Q, D_HEAD), dtype=np.float32)
        G = rng.standard_normal((H_Q, D_HEAD)).astype(np.float32)
        for hkv in range(H_KV):
            h0, h1 = hkv * GQA_RATIO, (hkv + 1) * GQA_RATIO
            qg = rng.standard_normal(D_HEAD).astype(np.float32)
            qg = qg / max(float(np.linalg.norm(qg)), 1e-6) * 14.0
            K[hkv, p_nd] = qg * 2.5
            for hq in range(h0, h1):
                if hq == h1 - 1:
                    # Diffuse head -> forces automatic dense fallback
                    qd = rng.standard_normal(D_HEAD).astype(np.float32)
                    Q[hq] = qd / max(float(np.linalg.norm(qd)), 1e-6) * 1.2
                else:
                    Q[hq] = (qg + rng.standard_normal(D_HEAD).astype(np.float32) * 0.25).astype(np.float32)

        cfg = MEBE8Config.from_tier("2.0b-sym", head_dim=D_HEAD, block_size=LB, seed=4096)
        codec = MEBE8Codec(cfg)
        state = encode_kv_block(K, V, codec)
        _, p_dense, o_dense, _ = certified_meb_attention(Q, state, codec, gate=G, use_meb_gate=False)
        _, p_meb, o_meb, meta = certified_meb_attention(Q, state, codec, gate=G, use_meb_gate=True, eps_l1_target=1e-4)

        l1_per_head = np.sum(np.abs(p_meb - p_dense), axis=-1)
        self.assertLessEqual(float(np.max(l1_per_head)), 1e-4 + 1e-12)
        self.assertGreaterEqual(meta["blocks_skipped_pct"], 60.0)
        self.assertGreater(meta["dense_fallback_heads_pct"], 0.0)
        # Diffuse heads (indices 7 and 15) should fall back to exact dense (L1 == 0)
        self.assertEqual(float(l1_per_head[7]), 0.0)
        self.assertEqual(float(l1_per_head[15]), 0.0)
        # Sharp heads should recover the distant needle 100%
        sharp_heads = [h for h in range(H_Q) if h % GQA_RATIO != GQA_RATIO - 1]
        niah_acc = float(np.mean(np.argmax(p_meb[sharp_heads], axis=-1) == p_nd))
        self.assertEqual(niah_acc, 1.0)
        self.assertGreaterEqual(sqnr_db(o_dense, o_meb), 80.0)


class TestModeBMEBMeanTopK(unittest.TestCase):
    def test_zero_extra_header_bytes_and_exact_parity(self) -> None:
        rng = np.random.default_rng(1101)
        h_kv, h_q, d, lb = 4, 28, 128, 128
        n_blocks = 32
        seq_len = n_blocks * lb

        cfg_a = MEBE8Config.from_tier("3.0b", head_dim=d, block_size=lb, gate_mode="certified", seed=1101)
        cfg_b = MEBE8Config.from_tier("3.0b", head_dim=d, block_size=lb, gate_mode="meb_mean_topk", topk_keep_frac=0.20, seed=1101)

        # Zero extra header bytes vs Mode A v1.0 wire header
        self.assertEqual(cfg_a.block_meta_bytes_per_head(), cfg_b.block_meta_bytes_per_head())
        self.assertEqual(cfg_a.meta_bytes_per_token(h_kv), cfg_b.meta_bytes_per_token(h_kv))
        self.assertEqual(cfg_a.total_bytes_per_token(h_kv), cfg_b.total_bytes_per_token(h_kv))
        self.assertEqual(cfg_a.all_in_bits_per_scalar(h_kv), cfg_b.all_in_bits_per_scalar(h_kv))

        K = rng.standard_normal((h_kv, seq_len, d)).astype(np.float32) * 0.6
        V = rng.standard_normal((h_kv, seq_len, d)).astype(np.float32) * 0.6
        Q = rng.standard_normal((h_q, d)).astype(np.float32)

        codec_a = MEBE8Codec(cfg_a)
        codec_b = MEBE8Codec(cfg_b)
        st_a = codec_a.compress(K, V, materialize_rot=True)
        st_b_mat = codec_b.compress(K, V, materialize_rot=True)
        st_b_wire = codec_b.compress(K, V, materialize_rot=False)

        # Compressed state wire bytes and header arrays are bit-identical (0 extra bytes)
        self.assertEqual(st_a["wire_bytes"], st_b_mat["wire_bytes"])
        self.assertEqual(st_a["wire_bytes"], st_b_wire["wire_bytes"])
        self.assertTrue(np.array_equal(st_a["mu_k_i8"], st_b_wire["mu_k_i8"]))
        self.assertTrue(np.array_equal(st_a["sc_mu_k_f16"], st_b_wire["sc_mu_k_f16"]))
        self.assertTrue(np.array_equal(st_a["meb_c_q"], st_b_wire["meb_c_q"]))
        self.assertNotIn("mu_k_q", st_b_wire)

        # keep_frac=1.0 must match dense attention bit-for-bit (both wire and materialized paths)
        _, p_dn_mat, o_dn_mat, _ = codec_b.attend(Q, st_b_mat, use_meb_gate=False)
        _, p_full_mat, o_full_mat, meta_full_mat = codec_b.attend(
            Q, st_b_mat, use_meb_gate=True, gate_mode="meb_mean_topk", topk_keep_frac=1.0
        )
        self.assertEqual(meta_full_mat["blocks_skipped_pct"], 0.0)
        self.assertEqual(float(np.max(np.abs(p_full_mat - p_dn_mat))), 0.0)
        self.assertEqual(float(np.max(np.abs(o_full_mat - o_dn_mat))), 0.0)

        _, p_dn_wire, o_dn_wire, _ = codec_b.attend(Q, st_b_wire, use_meb_gate=False)
        _, p_full_wire, o_full_wire, meta_full_wire = codec_b.attend(
            Q, st_b_wire, use_meb_gate=True, gate_mode="meb_mean_topk", topk_keep_frac=1.0
        )
        self.assertEqual(meta_full_wire["blocks_skipped_pct"], 0.0)
        self.assertEqual(float(np.max(np.abs(p_full_wire - p_dn_wire))), 0.0)
        self.assertEqual(float(np.max(np.abs(o_full_wire - o_dn_wire))), 0.0)

        # Wire-reconstructed mu_K matches materialized mu_k_q bit-for-bit (0 extra bytes)
        self.assertTrue(np.array_equal(codec_b._reconstruct_mu_k_rot(st_b_wire), st_b_mat["mu_k_q"]))

        # Verify exact parity against manual reference over selected blocks for both gqa_aligned modes
        eff_scale = 1.0 / math.sqrt(float(d))
        q_rot = (codec_b.rotate_k(Q) * eff_scale).astype(np.float32)
        mu_k_wire = st_b_wire["mu_k_i8"].astype(np.float32) * st_b_wire["sc_mu_k_f16"].astype(np.float32)[..., None]
        k_hat_rot = st_b_mat["k_hat_rot"]
        v_hat_rot = st_b_mat["v_hat_rot"]
        gqa_ratio = h_q // h_kv

        for gqa_aligned in (True, False):
            for keep_frac in (0.20, 0.10):
                mask_ref, scores_ref = select_meb_mean_topk_blocks(
                    q_rot, mu_k_wire, keep_frac=keep_frac, gqa_aligned=gqa_aligned, pin_sink=True, pin_tail=True
                )
                l_wire, p_wire, o_wire, m_wire = codec_b.attend(
                    Q,
                    st_b_wire,
                    use_meb_gate=True,
                    gate_mode="meb_mean_topk",
                    topk_keep_frac=keep_frac,
                    gqa_aligned=gqa_aligned,
                )
                l_mat, p_mat, o_mat, m_mat = meb_mean_topk_attention(
                    Q,
                    st_b_mat,
                    codec_b,
                    topk_keep_frac=keep_frac,
                    gqa_aligned=gqa_aligned,
                )
                # Materialized and wire-header-reconstructed paths select identical blocks and match within FP32 rounding
                self.assertTrue(np.array_equal(l_wire > -1e8, l_mat > -1e8))
                self.assertLessEqual(float(np.max(np.abs(p_wire - p_mat))), 1e-6)
                self.assertLessEqual(float(np.max(np.abs(o_wire - o_mat))), 1e-5)
                self.assertEqual(m_wire["blocks_skipped_pct"], m_mat["blocks_skipped_pct"])
                self.assertEqual(m_wire["dense_fallback_heads_pct"], 0.0)

                # Manual exact attention over mask_ref must match bit-for-bit on st_b_mat
                o_rot_ref = np.empty((h_q, d), dtype=np.float64)
                for hq in range(h_q):
                    hkv = hq // gqa_ratio
                    # Confirm exact score = q_rot . mu_K
                    self.assertLess(
                        float(np.max(np.abs(scores_ref[hq] - (mu_k_wire[hkv].astype(np.float64) @ q_rot[hq].astype(np.float64))))),
                        1e-12,
                    )
                    act_blks = np.flatnonzero(mask_ref[hq])
                    act_toks = np.concatenate([np.arange(b * lb, (b + 1) * lb) for b in act_blks])
                    sc = (k_hat_rot[hkv, act_toks] @ q_rot[hq]).astype(np.float32)
                    p_sel = softmax_f64(sc, axis=-1)
                    self.assertLess(float(np.max(np.abs(p_mat[hq, act_toks] - p_sel))), 1e-12)
                    o_rot_ref[hq] = p_sel @ v_hat_rot[hkv, act_toks].astype(np.float64)
                o_ref = codec_b.irotate_v(o_rot_ref)
                self.assertLessEqual(float(np.max(np.abs(o_mat - o_ref))), 1e-6)
                self.assertGreaterEqual(cosine_sim(o_mat, o_ref), 0.9999999)

        # Verify exact 16K block-count skip ratios (128 blocks -> 79.7% / 89.8% / 95.3%)
        q128 = rng.standard_normal((h_q, d)).astype(np.float32)
        mu128 = rng.standard_normal((h_kv, 128, d)).astype(np.float32)
        for keep_frac, exp_kept in ((0.20, 26), (0.10, 13), (0.05, 6)):
            m128, _ = select_meb_mean_topk_blocks(q128, mu128, keep_frac=keep_frac, gqa_aligned=True)
            self.assertTrue(np.all(np.sum(m128, axis=1) == exp_kept))

    def test_sink_tail_protection_and_gqa_alignment(self) -> None:
        rng = np.random.default_rng(1102)
        h_kv, h_q, d, lb = 4, 28, 128, 128
        gqa_ratio = h_q // h_kv
        n_blocks = 16
        seq_blk = n_blocks * lb
        tail_extra = 37

        # Construct adversarial sink (block 0) and tail (block n_blocks-1) with strongly negative q . mu_K
        q_dir = rng.standard_normal(d).astype(np.float32)
        q_dir /= max(float(np.linalg.norm(q_dir)), 1e-6)
        K = rng.standard_normal((h_kv, seq_blk + tail_extra, d)).astype(np.float32) * 0.15
        V = rng.standard_normal((h_kv, seq_blk + tail_extra, d)).astype(np.float32) * 0.5
        # Make block 0 and block n_blocks-1 anti-aligned with q_dir (worst possible scores)
        K[:, 0:lb, :] -= 8.0 * q_dir[None, None, :]
        K[:, (n_blocks - 1) * lb : seq_blk, :] -= 8.0 * q_dir[None, None, :]
        # Plant a strong retrieval target block at interior block 7 for KV head 1
        target_blk = 7
        K[1, target_blk * lb : (target_blk + 1) * lb, :] += 10.0 * q_dir[None, :]

        # Build queries: inside KV head 1's GQA group (heads 7..13), head 7 queries q_dir sharply,
        # while heads 8..13 point to a distinct orthogonal direction on block 3.
        q_alt = rng.standard_normal(d).astype(np.float32)
        q_alt -= np.dot(q_alt, q_dir) * q_dir
        q_alt /= max(float(np.linalg.norm(q_alt)), 1e-6)
        K[1, 3 * lb : 4 * lb, :] += 6.0 * q_alt[None, :]

        Q = rng.standard_normal((h_q, d)).astype(np.float32) * 0.2
        Q[0:gqa_ratio] = q_dir[None, :] * 4.0
        Q[gqa_ratio] = q_dir * 5.0  # single sharp retrieval head inside KV head 1
        Q[gqa_ratio + 1 : 2 * gqa_ratio] = q_alt[None, :] * 2.5

        # Stream into MEBE8KVCache with 16 compressed blocks + 37 exact sliding tail tokens
        cache = MEBE8KVCache(
            bits=2.0,
            symmetric=True,
            head_dim=d,
            block_size=lb,
            gate_mode="meb_mean_topk",
            topk_blocks=3,
            gqa_aligned=True,
            seed=1102,
        )
        cache.append(K, V)
        self.assertEqual(cache.num_compressed_blocks, n_blocks)
        self.assertEqual(cache.tail_len, tail_extra)

        logits_gqa, probs_gqa, out_gqa, meta_gqa = cache.attend(Q, gate_mode="meb_mean_topk", topk_blocks=3, gqa_aligned=True)
        self.assertAlmostEqual(meta_gqa["blocks_skipped_pct"], 100.0 * (n_blocks - 3) / n_blocks, places=6)

        # Verify sink block 0, last compressed block n_blocks-1, AND all 37 tail tokens are NEVER masked out
        for hq in range(h_q):
            self.assertTrue(np.all(logits_gqa[hq, 0:lb] > -1e8), f"Sink block 0 masked for head {hq}")
            self.assertTrue(np.all(logits_gqa[hq, (n_blocks - 1) * lb : seq_blk] > -1e8), f"Tail block masked for head {hq}")
            self.assertTrue(np.all(logits_gqa[hq, seq_blk:] > -1e8), f"Sliding tail masked for head {hq}")
            self.assertAlmostEqual(float(np.sum(probs_gqa[hq])), 1.0, places=9)

        # Verify GQA alignment: every query head sharing a KV head has the EXACT same active token mask
        active_tok_mask = logits_gqa[:, :seq_blk] > -1e8
        for hkv in range(h_kv):
            grp_mask = active_tok_mask[hkv * gqa_ratio : (hkv + 1) * gqa_ratio]
            for j in range(1, gqa_ratio):
                self.assertTrue(np.array_equal(grp_mask[0], grp_mask[j]), f"GQA mask diverged in KV head {hkv}")

        # Verify single retrieval head's target block (block 7) survived inside KV head 1's GQA group
        self.assertTrue(
            np.all(logits_gqa[gqa_ratio, target_blk * lb : (target_blk + 1) * lb] > -1e8),
            "Single-head retrieval block should be preserved by shift-invariant GQA max aggregation",
        )

        # Verify gqa_aligned=False allows distinct per-head active subsets in the same GQA group
        logits_ind, _, _, _ = cache.attend(Q, gate_mode="meb_mean_topk", topk_blocks=3, gqa_aligned=False)
        self.assertTrue(np.all(logits_ind[gqa_ratio, target_blk * lb : (target_blk + 1) * lb] > -1e8))
        self.assertTrue(np.all(logits_ind[gqa_ratio + 1, 3 * lb : 4 * lb] > -1e8))
        self.assertFalse(
            np.array_equal(logits_ind[gqa_ratio, :seq_blk] > -1e8, logits_ind[gqa_ratio + 1, :seq_blk] > -1e8)
        )

        # Top-level API and HuggingFace DynamicCache Mode-B integration
        top_cache = compress(K, V, bits=2.0, symmetric=True, block_size=lb, seed=1102)
        out_api, stats_api = attention_decode(Q, top_cache, gate_mode="meb_mean_topk", topk_blocks=3, gqa_aligned=True)
        self.assertEqual(stats_api["gate_mode"], "meb_mean_topk")
        self.assertAlmostEqual(stats_api["blocks_skipped_pct"], round(100.0 * (n_blocks - 3) / n_blocks, 2), places=2)
        self.assertLessEqual(float(np.max(np.abs(out_api - out_gqa))), 1e-6)

        hf_cache = MEBE8DynamicCache(bits=2.0, symmetric=True, gate_mode="meb_mean_topk", topk_blocks=3, gqa_aligned=True, seed=1102)
        hf_cache.update(K[None], V[None], layer_idx=0)
        out_hf, meta_hf = hf_cache.attend(Q[None, :, None, :], layer_idx=0)
        self.assertEqual(out_hf.shape, (1, h_q, 1, d))
        self.assertAlmostEqual(meta_hf["blocks_skipped_pct"], 100.0 * (n_blocks - 3) / n_blocks, places=6)


class TestStandaloneAndHFCache(unittest.TestCase):
    def test_standalone_kv_cache_streaming_and_functional_roundtrip(self) -> None:
        rng = np.random.default_rng(123)
        h_kv, h_q, d = 4, 16, 128
        cache = MEBE8KVCache(bits=2.0, symmetric=True, head_dim=d, seed=123)
        chunks = [50, 100, 200, 37]  # total 387 = 3 * 128 + 3 tail
        ks_all, vs_all = [], []
        for s_c in chunks:
            k_c = rng.standard_normal((h_kv, s_c, d)).astype(np.float32)
            v_c = rng.standard_normal((h_kv, s_c, d)).astype(np.float32)
            ks_all.append(k_c)
            vs_all.append(v_c)
            cache.append(k_c, v_c)

        self.assertEqual(cache.seq_len, 387)
        self.assertEqual(cache.num_compressed_blocks, 3)
        self.assertEqual(cache.tail_len, 3)
        self.assertGreater(cache.compression_ratio(), 5.0)

        k_true = np.concatenate(ks_all, axis=1)
        v_true = np.concatenate(vs_all, axis=1)
        k_hat, v_hat = cache.decode()
        self.assertEqual(k_hat.shape, k_true.shape)
        # Tail tokens (< 128) must be bit-exact
        self.assertTrue(np.array_equal(k_hat[:, -3:, :], k_true[:, -3:, :]))
        self.assertTrue(np.array_equal(v_hat[:, -3:, :], v_true[:, -3:, :]))
        self.assertGreater(cosine_sim(k_true, k_hat), 0.90)
        self.assertGreater(cosine_sim(v_true, v_hat), 0.90)

        # Check direct cache.attend() matches exact attention on decoded (K_hat, V_hat)
        Q = rng.standard_normal((h_q, d)).astype(np.float32)
        _, p_cache, o_cache, _ = cache.attend(Q, use_meb_gate=False)
        _, p_dec, o_dec = exact_fp32_attend(Q, k_hat, v_hat)
        self.assertLess(float(np.max(np.abs(p_cache - p_dec))), 1e-4)
        self.assertGreater(cosine_sim(o_cache, o_dec), 0.99999)

        # Functional block round-trip
        st = encode_kv_block(k_true[:, :256, :], v_true[:, :256, :], bits=2.5, head_dim=d)
        kb, vb = decode_kv_block(st, bits=2.5, head_dim=d)
        self.assertEqual(kb.shape, (h_kv, 256, d))
        self.assertGreater(cosine_sim(k_true[:, :256, :], kb), 0.92)
        self.assertGreater(cosine_sim(v_true[:, :256, :], vb), 0.96)

    def test_hf_dynamic_cache_multistep_all_tiers_and_padded_dims(self) -> None:
        rng = np.random.default_rng(999)
        for bits in (1.5, 2.0, 2.5, 3.0):
            cache = MEBE8DynamicCache(bits=bits, symmetric=(bits == 2.0), seed=999)
            B, h_kv, d = 2, 4, 256
            steps = [17, 111, 1, 128, 35]  # 17 -> 128 (commit 1) -> 129 -> 257 (commit 2) -> 292 (tail 36)
            k_hist: dict[int, list[np.ndarray]] = {0: [], 1: []}
            v_hist: dict[int, list[np.ndarray]] = {0: [], 1: []}
            tot = 0
            for s_new in steps:
                tot += s_new
                for layer_idx in (0, 1):
                    k_in = rng.standard_normal((B, h_kv, s_new, d)).astype(np.float32)
                    v_in = rng.standard_normal((B, h_kv, s_new, d)).astype(np.float32)
                    k_hist[layer_idx].append(k_in)
                    v_hist[layer_idx].append(v_in)
                    k_out, v_out = cache.update(k_in, v_in, layer_idx=layer_idx)
                    self.assertEqual(k_out.shape, (B, h_kv, tot, d))
                    self.assertEqual(v_out.shape, (B, h_kv, tot, d))
                self.assertEqual(cache.get_seq_length(0), tot)
                self.assertEqual(cache.get_seq_length(1), tot)
                self.assertEqual(cache.num_compressed_blocks(0), tot // 128)
                self.assertEqual(cache.tail_length(0), tot % 128)

            self.assertEqual(len(cache), 2)
            self.assertIsNone(cache.get_max_cache_shape())
            self.assertEqual(cache.get_usable_length(1, layer_idx=0), 292)
            self.assertGreater(cache.compression_ratio(), 3.0)

            k_ref0 = np.concatenate(k_hist[0], axis=2)
            v_ref0 = np.concatenate(v_hist[0], axis=2)
            k_got0, v_got0 = cache[0]
            # Exact tail preservation
            self.assertTrue(np.array_equal(k_got0[:, :, -36:, :], k_ref0[:, :, -36:, :]))
            self.assertTrue(np.array_equal(v_got0[:, :, -36:, :], v_ref0[:, :, -36:, :]))
            self.assertGreater(cosine_sim(k_ref0, k_got0), 0.85)
            self.assertGreater(cosine_sim(v_ref0, v_got0), 0.90)

            # Direct zero-materialization attend()
            q = rng.standard_normal((B, 8, 1, d)).astype(np.float32)
            o_att, meta = cache.attend(q, layer_idx=0, use_meb_gate=True)
            self.assertEqual(o_att.shape, (B, 8, 1, d))
            self.assertIn("blocks_skipped_pct", meta)

        # Non-power-of-2 padded head_dim (D=96, D=192) + duck-typed tensor + crop + reorder
        for padded_d in (96, 192):
            cache_p = MEBE8DynamicCache(bits=2.0, seed=42)
            k_in = _MockTorchTensor(rng.standard_normal((2, 3, 150, padded_d)).astype(np.float32), device="cuda:0")
            v_in = _MockTorchTensor(rng.standard_normal((2, 3, 150, padded_d)).astype(np.float32), device="cuda:0")
            k_out, v_out = cache_p.update(k_in, v_in, layer_idx=0)
            self.assertIsInstance(k_out, _MockTorchTensor)
            self.assertEqual(k_out.device, "cuda:0")
            self.assertEqual(k_out.shape, (2, 3, 150, padded_d))
            self.assertEqual(v_out.shape, (2, 3, 150, padded_d))
            self.assertEqual(cache_p.num_compressed_blocks(0), 1)
            self.assertEqual(cache_p.tail_length(0), 22)

            cache_p.reorder_cache([1, 0])
            cache_p.crop(130)
            self.assertEqual(cache_p.get_seq_length(0), 130)
            self.assertEqual(cache_p.num_compressed_blocks(0), 1)
            self.assertEqual(cache_p.tail_length(0), 2)
            cache_p.batch_repeat_interleave(2)
            k_rep, _ = cache_p[0]
            self.assertEqual(k_rep.shape, (4, 3, 130, padded_d))


class TestCudaBackendStaticAndParity(unittest.TestCase):
    def test_cuda_c_abi_and_smem_static_audit(self) -> None:
        abi = verify_meb_e8_abi_parity()
        self.assertTrue(abi.ok, f"ABI mismatches: {abi.mismatches}")
        self.assertTrue(abi.header_present)
        self.assertTrue(abi.includes_dual_arch)
        self.assertTrue(abi.zero_torch_headers)
        self.assertTrue(abi.smem_asserts_ok)
        self.assertTrue(abi.streaming_v4_present)
        self.assertEqual(
            set(abi.verified_symbols),
            {
                "v155_meb_e8_stage1_gate",
                "v155_meb_e8_stage23_decode",
                "v155_meb_e8_reduce",
                "v155_tq_ref_dense_decode",
            },
        )
        # Ensure MEBE8CudaRunner symbol is importable without torch/GPU
        self.assertTrue(callable(MEBE8CudaRunner))

    def test_all_cuda_tiers_bijective_wire_pack_and_mirror_parity(self) -> None:
        rng = np.random.default_rng(155)
        K_s = rng.standard_normal((H_KV, 256, D_HEAD)).astype(np.float32) * 0.7
        V_s = rng.standard_normal((H_KV, 256, D_HEAD)).astype(np.float32) * 0.7

        for tkey in MEB_E8_CUDA_TIERS:
            pk = pack_meb_e8_cuda_layout(K_s, V_s, tier_key=tkey, seed=155)
            unp = unpack_meb_e8_cuda_layout(pk)
            self.assertLessEqual(float(np.max(np.abs(pk["codec_state"]["k_hat_rot"] - unp["k_hat_rot"]))), 1e-6)
            self.assertLessEqual(float(np.max(np.abs(pk["codec_state"]["v_hat_rot"] - unp["v_hat_rot"]))), 1e-6)
            self.assertLessEqual(float(np.max(np.abs(pk["codec_state"]["meb_c_q"] - unp["meb_c_q"]))), 1e-6)
            self.assertGreaterEqual(cosine_sim(pk["codec_state"]["k_hat_rot"], unp["k_hat_rot"]), 0.9999999)

        # Stage1 + Stage23 + Reduce parity on sharp + diffuse heads (S=2048)
        s_meb = 2048
        nb = s_meb // LB
        blk_mu = rng.standard_normal((H_KV, nb, 1, D_HEAD)).astype(np.float32) * 0.90
        tok_ep = rng.standard_normal((H_KV, nb, LB, D_HEAD)).astype(np.float32) * 0.12
        K_meb = (blk_mu + tok_ep).reshape(H_KV, s_meb, D_HEAD)
        V_meb = rng.standard_normal((H_KV, s_meb, D_HEAD)).astype(np.float32)
        p_nd = 9 * LB + 41
        Q_meb = np.empty((H_Q, D_HEAD), dtype=np.float32)
        G_meb = rng.standard_normal((H_Q, D_HEAD)).astype(np.float32)
        for hkv in range(H_KV):
            h0, h1 = hkv * GQA_RATIO, (hkv + 1) * GQA_RATIO
            qg = rng.standard_normal(D_HEAD).astype(np.float32)
            qg = qg / max(float(np.linalg.norm(qg)), 1e-6) * 14.0
            K_meb[hkv, p_nd] = qg * 2.5
            for hq in range(h0, h1):
                if hq == h1 - 1:
                    qd = rng.standard_normal(D_HEAD).astype(np.float32)
                    Q_meb[hq] = qd / max(float(np.linalg.norm(qd)), 1e-6) * 1.5
                else:
                    Q_meb[hq] = (qg + rng.standard_normal(D_HEAD).astype(np.float32) * 0.25).astype(np.float32)

        pk_meb = pack_meb_e8_cuda_layout(K_meb, V_meb, tier_key="meb_e8_2p0b", seed=155)
        codec = pk_meb["codec"]
        q_rot = (codec.rotate_k(Q_meb) * SM_SCALE).astype(np.float32)[None, :, :]
        _, _, o_dense_ref, _ = codec.attend(Q_meb, pk_meb["codec_state"], gate=G_meb, use_meb_gate=False)

        s1_dense = ref_meb_e8_stage1_gate_np(q_rot, pk_meb, eps_l1_target=-1.0)
        _, o_cuda_dense = ref_meb_e8_stage23_and_reduce_np(
            q_rot, pk_meb, s1_dense, split_k=4, v_s1=pk_meb["v_s1"], v_s2=pk_meb["v_s2"], gate=G_meb[None]
        )
        s1_meb = ref_meb_e8_stage1_gate_np(q_rot, pk_meb, eps_l1_target=1e-4)
        _, o_cuda_meb = ref_meb_e8_stage23_and_reduce_np(
            q_rot, pk_meb, s1_meb, split_k=4, v_s1=pk_meb["v_s1"], v_s2=pk_meb["v_s2"], gate=G_meb[None]
        )

        self.assertGreaterEqual(cosine_sim(o_dense_ref, o_cuda_dense[0]), 0.999999)
        self.assertLessEqual(float(np.max(np.abs(o_dense_ref - o_cuda_dense[0]))), 1e-4)
        self.assertGreaterEqual(cosine_sim(o_dense_ref, o_cuda_meb[0]), 0.999999)
        self.assertLessEqual(float(np.max(np.abs(o_dense_ref - o_cuda_meb[0]))), 1e-4)

        # Verify L1 <= 1e-4 on sharp heads & auto-dense on diffuse heads
        k_hat = pk_meb["codec_state"]["k_hat_rot"]
        diffuse_dense = 0
        for hq in range(H_Q):
            hkv = hq // GQA_RATIO
            if (hq % GQA_RATIO) == (GQA_RATIO - 1):
                diffuse_dense += int(s1_meb["direct_dense_flag"][0, hq])
                continue
            cnt = int(s1_meb["active_blk_cnt"][0, hq])
            ids = s1_meb["active_blk_ids"][0, hq, :cnt]
            keep_tok = np.zeros(s_meb, dtype=np.bool_)
            for bi in ids:
                keep_tok[int(bi) * LB : (int(bi) + 1) * LB] = True
            sc = (k_hat[hkv] @ q_rot[0, hq]).astype(np.float64)
            p_d = softmax_f64(sc)
            p_m = softmax_f64(np.where(keep_tok, sc, -1e30))
            self.assertLessEqual(float(np.sum(np.abs(p_m - p_d))), 1e-4 + 1e-12)
        self.assertEqual(diffuse_dense, H_KV)

        # TurboQuant-3b/4b wire parity
        for tqb in (3, 4):
            tq_codec = TurboQuantKVCodec(bits=tqb, d=D_HEAD, seed=2025)
            tq_ref = tq_codec.compress(K_s, V_s)
            Q_t = rng.standard_normal((H_Q, D_HEAD)).astype(np.float32) * 0.5
            G_t = rng.standard_normal((H_Q, D_HEAD)).astype(np.float32)
            _, _, o_tq_ref = tq_codec.attend(Q_t, tq_ref, gate=G_t, sm_scale=SM_SCALE)
            tq_pk = pack_turboquant_cuda_layout(K_s, V_s, tq_bits=tqb, codec=tq_codec)
            q_k_rot = ((Q_t @ tq_codec.pi_k.T) * SM_SCALE).astype(np.float32)[None]
            qjl_const = math.sqrt(math.pi / 2.0) / float(D_HEAD)
            q_qjl = ((Q_t @ tq_codec.s_qjl.T) * (qjl_const * SM_SCALE)).astype(np.float32)[None]
            o_v_rot = ref_tq_dense_decode_np(q_k_rot, q_qjl, tq_pk)[0]
            o_tq_cuda = ((1.0 / (1.0 + np.exp(-np.clip(G_t, -40.0, 40.0)))) * (o_v_rot @ tq_codec.pi_v)).astype(
                np.float32
            )
            self.assertGreaterEqual(cosine_sim(o_tq_ref, o_tq_cuda), 0.99999)
            self.assertLessEqual(float(np.max(np.abs(o_tq_ref - o_tq_cuda))), 5e-3)


class TestTopLevelAPIAndBenchmarkSmoke(unittest.TestCase):
    def test_compress_and_attention_decode_3d_4d_and_append(self) -> None:
        rng = np.random.default_rng(2026)

        # (a) 3D unbatched NumPy [H_kv, S, D] with non-multiple-of-128 tail + exact parity vs dense
        k3 = rng.standard_normal((2, 300, 128)).astype(np.float32)
        v3 = rng.standard_normal((2, 300, 128)).astype(np.float32)
        q2 = rng.standard_normal((8, 128)).astype(np.float32)
        cache3 = compress(k3, v3, bits=2.0, symmetric=True, seed=2026)
        self.assertIsInstance(cache3, CompressedKVCache)
        self.assertEqual(cache3.backend, "cpu")
        self.assertEqual(cache3.seq_len, 300)
        self.assertEqual(cache3.num_compressed_blocks, 2)
        self.assertGreater(cache3.compression_ratio(), 3.5)  # 256 compressed + 44 exact FP16 tail tokens

        out_meb, stats_meb = attention_decode(q2, cache3, eps_l1=1e-4)
        out_dn, stats_dn = attention_decode(q2, cache3, use_meb_gate=False)
        self.assertEqual(out_meb.shape, (8, 128))
        self.assertEqual(out_meb.dtype, np.float32)
        self.assertEqual(stats_meb["backend"], "cpu")
        self.assertEqual(stats_meb["seq_len"], 300)
        self.assertEqual(stats_dn["blocks_skipped_pct"], 0.0)
        self.assertGreater(cosine_sim(out_meb, out_dn), 0.99999)

        # Streaming append + decode round-trip
        k_more = rng.standard_normal((2, 84, 128)).astype(np.float32)
        v_more = rng.standard_normal((2, 84, 128)).astype(np.float32)
        new_len = cache3.append(k_more, v_more)
        self.assertEqual(new_len, 384)
        self.assertEqual(cache3.num_compressed_blocks, 3)
        self.assertGreater(cache3.compression_ratio(), 6.5)  # 384/384 compressed, 0 tail tokens
        k_hat, v_hat = cache3.decode()
        self.assertEqual(k_hat.shape, (2, 384, 128))
        self.assertEqual(v_hat.shape, (2, 384, 128))

        # (b) 4D batched [B, H_kv, S, D] with [B, H_q, 1, D] query & topical MEB skipping
        seq_len = 2048
        nb = seq_len // LB
        blk_mu = rng.standard_normal((2, nb, 1, 256)).astype(np.float32) * 0.90
        tok_ep = rng.standard_normal((2, nb, LB, 256)).astype(np.float32) * 0.12
        k_top = (blk_mu + tok_ep).reshape(2, seq_len, 256)
        v_top = rng.standard_normal((2, seq_len, 256)).astype(np.float32)
        q_top = np.empty((16, 256), dtype=np.float32)
        p_nd = 7 * LB + 41
        for hkv in range(2):
            qg = rng.standard_normal(256).astype(np.float32)
            qg = qg / max(float(np.linalg.norm(qg)), 1e-6) * 14.0
            k_top[hkv, p_nd] = qg * 2.5
            for hq in range(hkv * 8, (hkv + 1) * 8):
                q_top[hq] = (qg + rng.standard_normal(256).astype(np.float32) * 0.25).astype(np.float32)

        cache4 = compress(k_top[None], v_top[None], bits=2.0, symmetric=True, seed=155)
        out4, stats4 = attention_decode(q_top[None, :, None, :], cache4, eps_l1=1e-4)
        out4_dn, _ = attention_decode(q_top[None, :, None, :], cache4, eps_l1=0.0)
        self.assertEqual(out4.shape, (1, 16, 1, 256))
        self.assertGreaterEqual(stats4["blocks_skipped_pct"], 60.0)
        self.assertGreater(cosine_sim(out4, out4_dn), 0.999999)

    def test_one_command_benchmark_cpu_smoke(self) -> None:
        import subprocess
        import sys

        repo_root = Path(__file__).resolve().parents[1]
        bench_script = repo_root / "benchmarks" / "bench_meb_e8_vs_tq4.py"
        self.assertTrue(bench_script.is_file())
        proc = subprocess.run(
            [sys.executable, str(bench_script), "--cpu-smoke"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"bench --cpu-smoke failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn("Stage 1", proc.stdout)
        self.assertIn("Stage 2", proc.stdout)
        self.assertIn("Stage 3", proc.stdout)
        self.assertIn("**Parity Gate**: `PASS`", proc.stdout)


class TestRepositoryDecoupling(unittest.TestCase):
    def test_zero_external_parent_repo_imports_or_references(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        forbidden_tokens = ("quinary" + "lut", "q" + "lut_")
        for path in repo_root.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(repo_root)
            if rel.parts[0] in (".git", "paper", "__pycache__", "assets"):
                continue
            if path.suffix not in (".py", ".cu", ".cuh", ".md", ".toml"):
                continue
            text = path.read_text(encoding="utf-8")
            low = text.lower()
            for tok in forbidden_tokens:
                self.assertNotIn(tok, low, f"Forbidden token {tok!r} found in {rel}")
            if path.suffix == ".py":
                tree = ast.parse(text, filename=str(rel))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertFalse(alias.name.startswith("quinary" + "lut"), f"Import in {rel}")
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        self.assertFalse(node.module.startswith("quinary" + "lut"), f"ImportFrom in {rel}")


if __name__ == "__main__":
    unittest.main()
