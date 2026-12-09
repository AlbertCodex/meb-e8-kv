#!/usr/bin/env python3
"""Generate clean minimal white publication-style 1280x640 Social Preview for MEB-E8-KV."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_social_preview(out_path: Path) -> None:
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor="#FFFFFF")

    ax = fig.add_axes([0, 0, 1, 1], facecolor="#FFFFFF")
    ax.set_xlim(0, 1280)
    ax.set_ylim(0, 640)
    ax.axis("off")

    # Top thin academic rule
    ax.plot([56, 1224], [596, 596], color="#0F172A", linewidth=2.2)

    # Title + subtitle
    ax.text(56, 540, "MEB-E8-KV", color="#0F172A", fontsize=34, fontweight="bold", family="DejaVu Sans")
    ax.text(384, 543, "v1.1", color="#64748B", fontsize=17, fontweight="bold", family="DejaVu Sans")
    ax.text(
        56, 502,
        "Data-free 8D E8 lattice KV-cache compression and dual-mode MEB block pruning (CUDA sm_75 - sm_90)",
        color="#334155", fontsize=13.0, family="DejaVu Sans",
    )
    ax.plot([56, 1224], [482, 482], color="#CBD5E1", linewidth=1.0)

    # Left column: crisp booktabs-style key results table (x = 56..560)
    ax.text(56, 444, "KEY MEASURED RESULTS (1x TESLA T4, ZERO CALIBRATION)", color="#475569", fontsize=10.0, fontweight="bold", family="DejaVu Sans")
    ax.plot([56, 565], [432, 432], color="#0F172A", linewidth=1.2)

    rows = [
        ("2.68 GiB", "1M-context KV cache (2.0b-Sym, 10L)\nvs 5.31 GiB TQ4 / 20.0 GiB BF16"),
        ("15.39x", "Faster CUDA decode at 1M context\n5.35 ms Mode-A vs 82.30 ms TQ4"),
        ("97.3%", "Live Top-1 match vs FP16 (28/28 layers)\nQwen2.5-7B at 3.0b (93.1% at 2.0b-Sym)"),
        ("0 bytes", "Extra metadata for v1.1 Mode-B Top-K\nShared 400 B header per 128-tok block"),
    ]
    y_pos = 382
    for i, (num, desc) in enumerate(rows):
        ax.text(56, y_pos + 6, num, color="#1D4ED8" if i < 2 else "#0F172A", fontsize=21, fontweight="bold", va="center", family="DejaVu Sans")
        ax.text(206, y_pos + 6, desc, color="#334155", fontsize=10.0, va="center", linespacing=1.38, family="DejaVu Sans")
        if i < len(rows) - 1:
            ax.plot([56, 565], [y_pos - 36, y_pos - 36], color="#E2E8F0", linewidth=0.9)
        y_pos -= 78

    ax.plot([56, 565], [110, 110], color="#0F172A", linewidth=1.2)

    # Right column: publication horizontal bar chart with generous gutter from left table
    ax_bar = fig.add_axes([0.578, 0.215, 0.378, 0.455], facecolor="#FFFFFF")
    labels = [
        "MEB-E8-2.0b\nMode-A Cert",
        "MEB-E8-2.0b\nMode-B 95%",
        "MEB-E8-2.0b\nMode-B 90%",
        "TurboQuant-4b\nDense (ref)",
    ]
    values = [5.35, 9.55, 17.42, 82.30]
    colors = ["#0F766E", "#1D4ED8", "#3B82F6", "#94A3B8"]
    tags = ["5.35 ms (15.4x)", "9.55 ms (8.6x)", "17.42 ms (4.7x)", "82.30 ms (1.0x)"]

    y_idx = [0, 1, 2, 3]
    bars = ax_bar.barh(y_idx, values, height=0.55, color=colors, edgecolor="none", zorder=3)
    ax_bar.set_yticks(y_idx)
    ax_bar.set_yticklabels(labels, fontsize=9.8, color="#1E293B", family="DejaVu Sans")
    ax_bar.set_xlim(0, 118)
    ax_bar.set_xticks([0, 20, 40, 60, 80])
    ax_bar.set_xticklabels(["0", "20", "40", "60", "80 ms"], fontsize=9.5, color="#475569", family="DejaVu Sans")
    ax_bar.xaxis.grid(True, linestyle="--", linewidth=0.7, color="#E2E8F0", zorder=0)
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["left"].set_color("#94A3B8")
    ax_bar.spines["bottom"].set_color("#94A3B8")
    ax_bar.tick_params(axis="y", length=0, pad=8)
    ax_bar.tick_params(axis="x", colors="#475569", length=3)

    ax.text(632, 444, "1M CONTEXT DECODE LATENCY (10L, 1x TESLA T4)", color="#475569", fontsize=10.0, fontweight="bold", family="DejaVu Sans")

    for bar, tag in zip(bars, tags):
        w = bar.get_width()
        yc = bar.get_y() + bar.get_height() / 2.0
        ax_bar.text(w + 2.2, yc, tag, color="#0F172A", fontsize=9.4, fontweight="bold", va="center", family="DejaVu Sans")

    # Footer
    ax.plot([56, 1224], [78, 78], color="#CBD5E1", linewidth=1.0)
    ax.text(
        56, 46,
        "github.com/AlbertCodex/meb-e8-kv    |    DOI: 10.5281/zenodo.24950594    |    Apache-2.0",
        color="#334155", fontsize=11.0, family="DejaVu Sans",
    )
    ax.text(
        1224, 46,
        "PyTorch / HuggingFace Drop-in Cache",
        color="#1D4ED8", fontsize=11.0, fontweight="bold", ha="right", family="DejaVu Sans",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    build_social_preview(Path(__file__).resolve().parents[1] / "assets" / "social_preview_1280x640.png")
