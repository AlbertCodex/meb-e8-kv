#!/usr/bin/env python3
"""Generate crisp 1280x640 GitHub Social Preview card for MEB-E8-KV v1.1."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def build_social_preview(out_path: Path) -> None:
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor="#0B1020")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="#0B1020")
    ax.set_xlim(0, 1280)
    ax.set_ylim(0, 640)
    ax.axis("off")

    # Top accent bar + main dark card frame
    ax.add_patch(FancyBboxPatch((0, 632), 1280, 8, boxstyle="square,pad=0", facecolor="#38BDF8", edgecolor="none"))
    ax.add_patch(
        FancyBboxPatch(
            (32, 28), 1216, 578,
            boxstyle="round,pad=0,rounding_size=18",
            facecolor="#111827", edgecolor="#1F2937", linewidth=1.6,
        )
    )

    # Header
    ax.text(64, 546, "MEB-E8-KV", color="#F8FAFC", fontsize=36, fontweight="bold", family="DejaVu Sans")
    ax.add_patch(
        FancyBboxPatch(
            (402, 550), 76, 30,
            boxstyle="round,pad=0,rounding_size=8",
            facecolor="#0EA5E9", edgecolor="none",
        )
    )
    ax.text(440, 565, "v1.1", color="#0B1020", fontsize=13.5, fontweight="bold", ha="center", va="center", family="DejaVu Sans")
    ax.text(
        64, 512,
        "Data-Free 8D E8 Lattice KV-Cache Compression & Dual-Mode MEB Pruning (CUDA sm_75 - sm_90)",
        color="#94A3B8", fontsize=13.5, family="DejaVu Sans",
    )

    # Left 2x2 KPI cards (clean 2-line subtitles, generous internal padding)
    cards = [
        (64, 326, "2.68 GiB", "1M Context KV Cache", "Qwen4-35B-A3B (2.0b-Sym)\nvs 5.31 GiB TQ4 / 20 GiB BF16", "#38BDF8"),
        (366, 326, "15.39x", "Faster @ 1M Context", "5.35 ms Mode-A vs 82.30 ms\nTQ4 Dense on 1x Tesla T4", "#22C55E"),
        (64, 150, "97.3%", "Live Top-1 vs FP16", "28/28 layers Qwen2.5-7B\n(3.0b, zero offline calibration)", "#A855F7"),
        (366, 150, "0 B", "Extra Top-K Metadata", "Mode-A + Mode-B share one\n400 B per-block header", "#F59E0B"),
    ]
    for x, y, val, title, sub, accent in cards:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), 282, 154,
                boxstyle="round,pad=0,rounding_size=14",
                facecolor="#0F172A", edgecolor="#243249", linewidth=1.4,
            )
        )
        ax.add_patch(FancyBboxPatch((x, y + 148), 282, 6, boxstyle="square,pad=0", facecolor=accent, edgecolor="none"))
        ax.text(x + 20, y + 98, val, color=accent, fontsize=28, fontweight="bold", family="DejaVu Sans")
        ax.text(x + 20, y + 63, title, color="#F1F5F9", fontsize=12.5, fontweight="bold", family="DejaVu Sans")
        ax.text(x + 20, y + 20, sub, color="#94A3B8", fontsize=9.2, linespacing=1.35, family="DejaVu Sans")

    # Right panel: Real 1M Context CUDA Latency Bar Chart (Tesla T4 sm_75)
    ax.add_patch(
        FancyBboxPatch(
            (674, 150), 542, 330,
            boxstyle="round,pad=0,rounding_size=14",
            facecolor="#0F172A", edgecolor="#243249", linewidth=1.4,
        )
    )
    ax.text(698, 448, "1M Context CUDA Decode Latency (10L, 1x Tesla T4)", color="#F1F5F9", fontsize=11.8, fontweight="bold", family="DejaVu Sans")
    ax.text(698, 424, "Lower is better  |  Real sm_75 Tensor-Core measurements", color="#94A3B8", fontsize=9.6, family="DejaVu Sans")

    bars = [
        ("TurboQuant-4bit Dense\n(5.31 GiB KV)", 82.30, "#64748B", "82.30 ms  (1.0x)"),
        ("MEB-E8-2.0b Mode-B 90%\n(2.68 GiB, 0 B extra)", 17.42, "#3B82F6", "17.42 ms  (4.72x)"),
        ("MEB-E8-2.0b Mode-B 95%\n(2.68 GiB, 0 B extra)", 9.55, "#06B6D4", "9.55 ms  (8.62x)"),
        ("MEB-E8-2.0b Mode-A Cert\n(2.68 GiB, L1 <= 1e-4)", 5.35, "#22C55E", "5.35 ms  (15.39x)"),
    ]
    bar_y0 = 360
    bar_step = 63
    max_val = 82.30
    bar_x = 904
    max_w = 290

    for idx, (label, ms, color, tag) in enumerate(bars):
        by = bar_y0 - idx * bar_step
        ax.text(698, by + 16, label, color="#E2E8F0", fontsize=9.4, va="center", linespacing=1.25, family="DejaVu Sans")
        w = max(14.0, (ms / max_val) * max_w)
        ax.add_patch(
            FancyBboxPatch(
                (bar_x, by + 2), max_w, 28,
                boxstyle="round,pad=0,rounding_size=6",
                facecolor="#1E293B", edgecolor="none",
            )
        )
        ax.add_patch(
            FancyBboxPatch(
                (bar_x, by + 2), w, 28,
                boxstyle="round,pad=0,rounding_size=6",
                facecolor=color, edgecolor="none",
            )
        )
        tx = bar_x + w + 10 if w < 175 else bar_x + 12
        tcol = "#F8FAFC" if w < 175 else "#0B1020"
        ax.text(tx, by + 16, tag, color=tcol, fontsize=9.8, fontweight="bold", va="center", family="DejaVu Sans")

    # Footer bar (cleanly spaced left + right)
    ax.plot([64, 1216], [112, 112], color="#1F2937", linewidth=1.2)
    ax.text(
        64, 72,
        "github.com/AlbertCodex/meb-e8-kv   |   DOI: 10.5281/zenodo.24950594   |   Apache-2.0",
        color="#CBD5E1", fontsize=10.6, fontweight="bold", family="DejaVu Sans",
    )
    ax.text(
        1216, 72,
        "Drop-in HF Cache + 1-Click Colab T4",
        color="#38BDF8", fontsize=10.6, fontweight="bold", ha="right", family="DejaVu Sans",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100, facecolor="#0B1020")
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    build_social_preview(Path(__file__).resolve().parents[1] / "assets" / "social_preview_1280x640.png")
