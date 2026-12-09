#!/usr/bin/env python3
"""Generate publication-grade 2-panel figure comparing MEB-E8-KV v1.1 Mode-B
Zero-Extra-Byte Budgeted Top-K (`MEB-Mean`) vs. Quest Min/Max Box at S=16,384
on real Qwen/Qwen2.5-7B-Instruct (28/28 full-RoPE dense layers).

Output: assets/meb_e8_v11_16k_e2e_vs_quest.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_PNG = ROOT / "assets" / "meb_e8_v11_16k_e2e_vs_quest.png"


def build_figure() -> Path:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0f172a",
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
        }
    )

    # Exact verified real-silicon measurements (Qwen/Qwen2.5-7B-Instruct, S=16,384, L_b=128, Tesla T4)
    skip_labels_a = ["80% Skip\n(26/128 blks)", "90% Skip\n(13/128 blks)", "95% Skip\n(6/128 blks)"]
    skip_labels_b = [
        "80% Skip\n(79.7% · 3.23x CUDA)",
        "90% Skip\n(89.8% · 5.93x CUDA)",
        "95% Skip\n(95.3% · 10.15x CUDA)",
    ]
    x = np.arange(3, dtype=np.float64)

    # Panel A-top: 16K Attention SQNR vs FP16 (dB), 5 spread layers L00/L07/L14/L21/L27
    nat_dense = 8.46
    fact_dense = 7.46
    sqnr_nat_mean = np.array([7.25, 6.32, 4.97])
    sqnr_nat_quest = np.array([6.98, 5.88, 4.51])
    sqnr_fact_mean = np.array([6.54, 5.80, 4.61])
    sqnr_fact_quest = np.array([6.52, 5.53, 4.30])

    # Panel A-bottom: 50%-Depth Fact-Block Retention (%) on real_fact_retrieval_50pct
    fact_kept_mean = np.array([74.4, 68.8, 60.2])
    fact_kept_quest = np.array([73.4, 63.6, 50.9])
    fact_kept_centroid = np.array([69.3, 57.1, 43.2])

    # Panel B: Live 28-Layer 16K End-to-End Greedy Generation (MEB-E8-3.0b, 3 tasks x 20 tokens)
    e2e_dense_top1 = 56.7
    e2e_dense_prefix = 9.0
    e2e_top1_mean = np.array([76.7, 45.0, 48.3])
    e2e_top1_quest = np.array([58.3, 73.3, 33.3])
    e2e_pref_mean = np.array([15.3, 9.0, 9.7])
    e2e_pref_quest = np.array([9.3, 12.3, 6.7])

    # Colorblind-friendly publication palette matching existing repo figures
    c_blue = "#1d4ed8"
    c_emerald = "#059669"
    c_red = "#dc2626"
    c_orange = "#ea580c"
    c_slate = "#475569"
    c_muted = "#94a3b8"

    fig = plt.figure(figsize=(15.4, 8.2), dpi=240)
    outer = gridspec.GridSpec(
        1,
        2,
        figure=fig,
        left=0.055,
        right=0.975,
        top=0.815,
        bottom=0.105,
        wspace=0.19,
    )
    left_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.05, 1.0], hspace=0.22)
    right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[1.05, 1.0], hspace=0.22)

    ax_a1 = fig.add_subplot(left_gs[0])
    ax_a2 = fig.add_subplot(left_gs[1], sharex=ax_a1)
    ax_b1 = fig.add_subplot(right_gs[0])
    ax_b2 = fig.add_subplot(right_gs[1], sharex=ax_b1)

    # Top header banner matching existing repo figure typography
    fig.text(
        0.055,
        0.955,
        "REAL SILICON v1.1  |  QWEN2.5-7B-INSTRUCT (28/28 FULL-ROPE LAYERS, S=16,384, L_b=128)  |  ZERO EXTRA HEADER BYTES",
        fontsize=8.6,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#a7f3d0", linewidth=0.9),
    )
    fig.text(
        0.055,
        0.903,
        "MEB-E8-KV v1.1 Mode-B Gate: Zero-Extra-Byte MEB-Mean Top-K vs. Quest Box at 16K",
        fontsize=16.0,
        fontweight="bold",
        color="#0f172a",
    )
    fig.text(
        0.055,
        0.865,
        "Reuses exact 400 B v1.0 header (score = q · mu_K, sink block 0 + tail pinned, GQA-aligned)  ·  Half the header size of Quest Min/Max Box",
        fontsize=10.0,
        color="#475569",
    )

    def _style_ax(ax: plt.Axes) -> None:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45, color="#cbd5e1")
        ax.set_axisbelow(True)

    # -------------------------------------------------------------------------
    # PANEL A-TOP: 16K Attention SQNR vs FP16 (dB) as clean 4-bar groups
    # -------------------------------------------------------------------------
    _style_ax(ax_a1)
    ax_a1.set_title(
        "A. 16K Attention SQNR & 50%-Depth Fact Retention (5 Spread Layers)",
        loc="left",
        pad=10,
        fontsize=11.2,
        color="#0f172a",
    )

    ax_a1.axhline(nat_dense, color=c_blue, linestyle=":", linewidth=1.1, alpha=0.65)
    ax_a1.text(2.46, nat_dense + 0.14, f"Natural Dense 0%: {nat_dense:.2f} dB", ha="right", va="bottom", fontsize=7.8, color=c_blue, style="italic")
    ax_a1.axhline(fact_dense, color=c_emerald, linestyle=":", linewidth=1.1, alpha=0.65)
    ax_a1.text(2.46, fact_dense + 0.14, f"50% Fact Dense 0%: {fact_dense:.2f} dB", ha="right", va="bottom", fontsize=7.8, color=c_emerald, style="italic")

    w4 = 0.165
    offs = [-0.295, -0.115, 0.115, 0.295]
    b_nm = ax_a1.bar(x + offs[0], sqnr_nat_mean, width=w4, color=c_blue, edgecolor="#1e3a8a", linewidth=0.6, label="MEB-Mean (0B) · Natural")
    b_nq = ax_a1.bar(x + offs[1], sqnr_nat_quest, width=w4, color=c_red, edgecolor="#991b1b", linewidth=0.6, alpha=0.88, label="Quest Box (2x) · Natural")
    b_fm = ax_a1.bar(x + offs[2], sqnr_fact_mean, width=w4, color=c_emerald, edgecolor="#065f46", linewidth=0.6, label="MEB-Mean (0B) · 50% Fact")
    b_fq = ax_a1.bar(x + offs[3], sqnr_fact_quest, width=w4, color=c_orange, edgecolor="#9a3412", linewidth=0.6, alpha=0.88, label="Quest Box (2x) · 50% Fact")

    for bars, col, fw in (
        (b_nm, c_blue, "bold"),
        (b_nq, "#b91c1c", "normal"),
        (b_fm, "#047857", "bold"),
        (b_fq, "#c2410c", "normal"),
    ):
        for bar in bars:
            h = bar.get_height()
            ax_a1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.14,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight=fw,
                color=col,
                bbox=dict(facecolor="#ffffff", edgecolor="none", pad=0.35, alpha=0.82),
                zorder=5,
            )

    ax_a1.text(
        2.46,
        10.55,
        "MEB-Mean > Quest at all 3 skip tiers\n+0.27 to +0.46 dB (Nat) · +0.02 to +0.31 dB (Fact)",
        ha="right",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color="#1e40af",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#eff6ff", edgecolor="#bfdbfe", linewidth=0.8),
    )

    ax_a1.set_ylabel("Attn SQNR vs. FP16 (dB, ↑)")
    ax_a1.set_ylim(0.0, 11.9)
    ax_a1.set_xlim(-0.52, 2.52)
    ax_a1.tick_params(axis="x", labelbottom=False)
    ax_a1.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.96, edgecolor="#e2e8f0", ncol=2, columnspacing=0.9)

    # -------------------------------------------------------------------------
    # PANEL A-BOTTOM: 50%-Depth Fact-Block Retention (%)
    # -------------------------------------------------------------------------
    _style_ax(ax_a2)
    w3 = 0.25
    b_m = ax_a2.bar(x - w3, fact_kept_mean, width=w3 * 0.92, color=c_blue, edgecolor="#1e3a8a", linewidth=0.6, label="MEB-Mean q·mu_K (0B extra)")
    b_q = ax_a2.bar(x, fact_kept_quest, width=w3 * 0.92, color=c_red, edgecolor="#991b1b", linewidth=0.6, alpha=0.88, label="Quest Box Min/Max (2x hdr)")
    b_c = ax_a2.bar(x + w3, fact_kept_centroid, width=w3 * 0.92, color=c_muted, edgecolor="#475569", linewidth=0.6, alpha=0.85, label="MEB-Centroid c_meb (ablation)")

    for bars, col, fw in ((b_m, c_blue, "bold"), (b_q, "#b91c1c", "normal"), (b_c, "#475569", "normal")):
        for bar in bars:
            h = bar.get_height()
            ax_a2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.8,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight=fw,
                color=col,
            )

    ax_a2.annotate(
        "+9.3 pts vs. Quest\n(+17.0 pts vs. c_meb)",
        xy=(x[2] - w3, fact_kept_mean[2] + 7.5),
        xytext=(1.76, 87.5),
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ecfdf5", edgecolor="#6ee7b7", linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.15, connectionstyle="arc3,rad=-0.12"),
    )

    ax_a2.set_ylabel("50%-Depth Fact Blk Kept (%)")
    ax_a2.set_ylim(0, 106)
    ax_a2.set_xticks(x)
    ax_a2.set_xticklabels(skip_labels_a, fontsize=8.8)
    ax_a2.legend(loc="lower left", fontsize=7.5, frameon=True, framealpha=0.95, edgecolor="#e2e8f0")

    # -------------------------------------------------------------------------
    # PANEL B-TOP: Live 28-Layer 16K E2E Mean Top-1 vs FP16 (%)
    # -------------------------------------------------------------------------
    _style_ax(ax_b1)
    ax_b1.set_title(
        "B. Live 28-Layer 16K End-to-End Generation (MEB-E8-3.0b, 3 Tasks)",
        loc="left",
        pad=10,
        fontsize=11.2,
        color="#0f172a",
    )

    w2 = 0.31
    bm1 = ax_b1.bar(x - w2 / 2.0, e2e_top1_mean, width=w2 * 0.90, color=c_blue, edgecolor="#1e3a8a", linewidth=0.7, label="MEB-E8-3.0b + MEB-Mean (0B extra)")
    bq1 = ax_b1.bar(x + w2 / 2.0, e2e_top1_quest, width=w2 * 0.90, color=c_red, edgecolor="#991b1b", linewidth=0.7, alpha=0.88, label="MEB-E8-3.0b + Quest Box (2x hdr)")

    ax_b1.axhline(e2e_dense_top1, color=c_slate, linestyle="--", linewidth=1.25, zorder=4)
    ax_b1.text(2.47, e2e_dense_top1 + 1.8, f"Dense 0%: {e2e_dense_top1:.1f}%", ha="right", va="bottom", fontsize=7.9, color="#334155", fontweight="bold")

    for bars, col, fw in ((bm1, c_blue, "bold"), (bq1, "#b91c1c", "normal")):
        for bar in bars:
            h = bar.get_height()
            ax_b1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.8,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight=fw,
                color=col,
            )

    ax_b1.annotate(
        "+18.4 pts vs. Quest\n20/20 on Fact & Summary",
        xy=(x[0] - w2 / 2.0, e2e_top1_mean[0] + 8.0),
        xytext=(0.14, 98.5),
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ecfdf5", edgecolor="#6ee7b7", linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.15),
    )
    ax_b1.annotate(
        "+15.0 pts vs. Quest\n20/20 on 50% Fact",
        xy=(x[2] - w2 / 2.0, e2e_top1_mean[2] + 8.0),
        xytext=(1.78, 81.0),
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="bold",
        color="#047857",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ecfdf5", edgecolor="#6ee7b7", linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.15),
    )

    ax_b1.set_ylabel("Mean Top-1 vs. FP16 (%)")
    ax_b1.set_ylim(0, 114)
    ax_b1.set_xlim(-0.52, 2.52)
    ax_b1.tick_params(axis="x", labelbottom=False)
    ax_b1.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.95, edgecolor="#e2e8f0")

    # -------------------------------------------------------------------------
    # PANEL B-BOTTOM: Live 28-Layer 16K E2E Mean Exact Prefix (/20 tokens)
    # -------------------------------------------------------------------------
    _style_ax(ax_b2)
    bm2 = ax_b2.bar(x - w2 / 2.0, e2e_pref_mean, width=w2 * 0.90, color=c_emerald, edgecolor="#065f46", linewidth=0.7, label="MEB-Mean Exact Prefix (/20)")
    bq2 = ax_b2.bar(x + w2 / 2.0, e2e_pref_quest, width=w2 * 0.90, color=c_red, edgecolor="#991b1b", linewidth=0.7, alpha=0.88, label="Quest Box Exact Prefix (/20)")

    ax_b2.axhline(e2e_dense_prefix, color=c_slate, linestyle="--", linewidth=1.25, zorder=4)
    ax_b2.text(2.49, e2e_dense_prefix + 0.55, f"Dense 0%: {e2e_dense_prefix:.1f}", ha="right", va="bottom", fontsize=7.9, color="#334155", fontweight="bold")

    for bars, col, fw in ((bm2, "#047857", "bold"), (bq2, "#b91c1c", "normal")):
        for bar in bars:
            h = bar.get_height()
            ax_b2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.48,
                f"{h:.1f}/20",
                ha="center",
                va="bottom",
                fontsize=8.4,
                fontweight=fw,
                color=col,
            )

    ax_b2.text(
        1.0,
        19.1,
        "MEB-Mean keeps 20/20 on 50% fact at 80%/90%/95% skip; Quest drops to 11/20 at 80% & 95%",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#065f46",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#ecfdf5", edgecolor="#a7f3d0", linewidth=0.8),
    )

    ax_b2.set_ylabel("Mean Exact Prefix (/20 tok)")
    ax_b2.set_ylim(0, 21.8)
    ax_b2.set_xticks(x)
    ax_b2.set_xticklabels(skip_labels_b, fontsize=8.6)
    ax_b2.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.95, edgecolor="#e2e8f0")

    # Clean standalone provenance footer
    fig.text(
        0.055,
        0.018,
        "Source: Measured Tesla T4 runs on Qwen/Qwen2.5-7B-Instruct (28/28 dense layers, H_q=28, H_kv=4, GQA-7x, d=128, S=16,384, L_b=128, 100% data-free). "
        "All E2E configs recall 2/3 needles (matching FP16).",
        fontsize=8.1,
        color="#64748b",
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=240)
    plt.close(fig)
    return OUT_PNG


if __name__ == "__main__":
    out = build_figure()
    print(f"[plot_v11_16k_results] Wrote {out} ({out.stat().st_size / 1024.0:.1f} KiB)")
