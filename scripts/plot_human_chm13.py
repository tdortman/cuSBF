"""Standalone plots: cuSBF vs cuco GBBF on Human T2T-CHM13v2.0 (3.11B 31-mers).

Data:
  - results/benchmark_human_chm13_monster3.csv (RTX 5090, 32 GiB GDDR7)
  - results/benchmark_human_chm13_gh200.csv    (GH200, 96 GiB HBM3)
"""
import csv
import sys
from pathlib import Path

import matplotlib.colors as mc
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "presentation/plots"))
import slide_style as st  # noqa: E402

CSV_5090 = REPO / "results/benchmark_human_chm13_monster3.csv"
CSV_GH200 = REPO / "results/benchmark_human_chm13_gh200.csv"
BUILD = REPO / "build"
DOCS = REPO / "docs"


def load_rows(path):
    data = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            key = (row["filter"], int(row["exp"]))
            data[key] = {
                "bpk": float(row["bpk"]),
                "mem_mib": float(row["mem_mib"]),
                "ins": float(row["insert_gs"]),
                "pos": float(row["pos_query_gs"]),
                "neg": float(row["neg_query_gs"]),
                "neg_cnt": float(row.get("neg_count_gs", 0.0)),
                "fp": int(row["fp_count"]),
                "fpr_pct": float(row["fpr_pct"]),
            }
    return data


def tint(c, f=0.58):
    r, g, b = mc.to_rgb(c)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def fmt_val(v):
    return f"{v:.1f}" if v < 10 else f"{v:.0f}"


def fmt_fpr(pct):
    if pct >= 0.1:
        return f"{pct:.2f}%"
    if pct >= 0.01:
        return f"{pct:.3f}%"
    if pct >= 0.001:
        return f"{pct:.4f}%"
    if pct >= 0.0001:
        return f"{pct:.5f}%"
    return f"{pct:.6f}%"


def draw_grouped_throughput(ax, rows_spec, data, title, ylim, show_legend=False):
    xs = np.arange(len(rows_spec))
    bw = 0.25
    offsets = [(-bw, "ins"), (0.0, "pos"), (bw, "neg")]
    for i, (key, lbl, col, hi) in enumerate(rows_spec):
        row = data[key]
        for off, metric in offsets:
            v = row[metric]
            x = xs[i] + off
            if metric == "ins":
                ax.bar(x, v, bw * 0.9, color=col, edgecolor=col, lw=1.0, zorder=3)
            elif metric == "pos":
                ax.bar(x, v, bw * 0.9, color=tint(col, 0.55), edgecolor=col, lw=1.7, zorder=3)
            else:
                ax.bar(x, v, bw * 0.9, color=tint(col, 0.82), edgecolor=col, lw=1.3, hatch="//", zorder=3)
            ax.text(
                x,
                v + ylim * 0.016,
                fmt_val(v),
                ha="center",
                va="bottom",
                fontsize=9.5,
                color=st.TEXT,
                fontweight="bold" if hi else "normal",
            )
    ax.set_xticks(xs)
    ax.set_xticklabels([r[1] for r in rows_spec], fontsize=9.8, linespacing=1.05)
    ax.set_ylim(0, ylim)
    ax.set_xlim(-0.55, len(rows_spec) - 0.45)
    ax.tick_params(axis="x", length=0, pad=5)
    ax.tick_params(axis="y", labelsize=10.5)
    ax.grid(True, axis="y", color=st.GRID, lw=0.8, zorder=0)
    ax.set_title(title, fontsize=12, fontweight="bold", color=st.TEXT, pad=8)
    if show_legend:
        ax.legend(
            handles=[
                Patch(facecolor=st.TEXT, edgecolor=st.TEXT, label="Insert"),
                Patch(facecolor=tint(st.TEXT, 0.55), edgecolor=st.TEXT, lw=1.7, label="Pos query"),
                Patch(facecolor=tint(st.TEXT, 0.82), edgecolor=st.TEXT, lw=1.3, hatch="//", label="Neg query"),
            ],
            loc="upper right",
            fontsize=9.5,
            frameon=True,
            facecolor="white",
            edgecolor=st.GRID,
        )


def make_human_figures(d5090, dgh):
    BUILD.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)
    st.setup()
    plt.rcParams.update({
        "savefig.transparent": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    # 1. Human CHM13 Iso-FPR (2 GiB cuSBF vs 8 GiB GBBF)
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(13.5, 4.7), gridspec_kw={"width_ratios": [1.35, 1.35, 1.0]}, layout="constrained"
    )
    f_h1 = d5090[("cusbf_s23_h1", 34)]["fpr_pct"]
    f_h2 = d5090[("cusbf_s23_h2", 34)]["fpr_pct"]
    f_gb = d5090[("cucobloom", 36)]["fpr_pct"]
    iso_spec = [
        (("cusbf_s23_h1", 34), f"cuSBF s=23, H=1\n2 GiB ({fmt_fpr(f_h1)})", st.BLUE, True),
        (("cusbf_s23_h2", 34), f"cuSBF s=23, H=2\n2 GiB ({fmt_fpr(f_h2)})", "#1E607E", True),
        (("cucobloom", 36), f"GBBF (cuco)\n8 GiB ({fmt_fpr(f_gb)})", st.RED, False),
    ]
    max_5090 = max(max(d5090[k][m] for m in ("ins", "pos", "neg")) for k, _, _, _ in iso_spec)
    max_gh = max(max(dgh[k][m] for m in ("ins", "pos", "neg")) for k, _, _, _ in iso_spec)
    ylim_both = max(max_5090, max_gh) * 1.18
    draw_grouped_throughput(ax1, iso_spec, d5090, "RTX 5090 (1.8 TB/s GDDR7)", ylim=ylim_both, show_legend=True)
    draw_grouped_throughput(ax2, iso_spec, dgh, "GH200 (4.0 TB/s HBM3)", ylim=ylim_both, show_legend=False)
    ax1.set_ylabel("Throughput (GKmer/s)", fontsize=11.5, fontweight="bold")

    xs = np.arange(len(iso_spec))
    mems_gib = [d5090[k]["mem_mib"] / 1024.0 for k, _, _, _ in iso_spec]
    bpks = [d5090[k]["bpk"] for k, _, _, _ in iso_spec]
    cols = [c for _, _, c, _ in iso_spec]
    ax3.bar(xs, mems_gib, width=0.52, color=cols, zorder=3)
    ax3.set_ylim(0, 10.0)
    ax3.set_xticks(xs)
    ax3.set_xticklabels(["cuSBF\nH=1", "cuSBF\nH=2", "GBBF\n(cuco)"], fontsize=10)
    ax3.tick_params(axis="x", length=0, pad=5)
    ax3.tick_params(axis="y", labelsize=10.5)
    ax3.grid(True, axis="y", color=st.GRID, lw=0.8, zorder=0)
    ax3.set_ylabel("Filter memory (GiB) — lower is better", fontsize=11, fontweight="bold")
    ax3.set_title("Memory for ~0.01% FPR", fontsize=12, fontweight="bold", color=st.TEXT, pad=8)
    for i, (m, b) in enumerate(zip(mems_gib, bpks)):
        if m <= 3.0:
            ax3.text(xs[i], m / 2, f"{m:.0f} GiB\n({b:.1f} bpk)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="white", zorder=4)
        else:
            ax3.text(xs[i], m + 0.2, f"{m:.0f} GiB\n({b:.1f} bpk)", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=st.TEXT)
    ax3.annotate(
        "4× smaller",
        xy=(0.5, 2.5),
        xytext=(0.5, 6.4),
        arrowprops=dict(arrowstyle="->", color=st.TEXT, lw=1.4),
        fontsize=11,
        fontweight="bold",
        color=st.BLUE,
        ha="center",
    )

    fig.suptitle(
        "Human T2T-CHM13v2.0 (3.11B 31-mers, raw DNA): Iso-FPR comparison (2 GiB vs 8 GiB, 1B queries)",
        fontsize=13,
        fontweight="bold",
        color=st.TEXT,
    )
    for ext in ("pdf", "png"):
        fig.savefig(BUILD / f"human_chm13_iso_fpr.{ext}", dpi=300)
    fig.savefig(DOCS / "human_chm13_iso_fpr.png", dpi=300)
    plt.close(fig)

    # 2. Human CHM13 Iso-Space (4 GiB = 11.0 bpk)
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(13.5, 4.7), gridspec_kw={"width_ratios": [1.4, 1.4, 1.0]}, layout="constrained"
    )
    space_spec = [
        (("cusbf_s25_h2", 35), "cuSBF\ns=25, H=2", st.BLUE, True),
        (("cusbf_s23_h2", 35), "cuSBF\ns=23, H=2", "#1E607E", True),
        (("cusbf_s25_h4", 35), "cuSBF\ns=25, H=4", "#5CA4C4", True),
        (("cucobloom", 35), "GBBF\n(cuco)", st.RED, False),
    ]
    max_s5090 = max(max(d5090[k][m] for m in ("ins", "pos", "neg")) for k, _, _, _ in space_spec)
    max_sgh = max(max(dgh[k][m] for m in ("ins", "pos", "neg")) for k, _, _, _ in space_spec)
    ylim_space = max(max_s5090, max_sgh) * 1.18
    draw_grouped_throughput(ax1, space_spec, d5090, "RTX 5090 (4 GiB)", ylim=ylim_space, show_legend=True)
    draw_grouped_throughput(ax2, space_spec, dgh, "GH200 (4 GiB)", ylim=ylim_space, show_legend=False)
    ax1.set_ylabel("Throughput (GKmer/s)", fontsize=11.5, fontweight="bold")

    xs = np.arange(len(space_spec))
    fprs = [d5090[k]["fpr_pct"] for k, _, _, _ in space_spec]
    cols = [c for _, _, c, _ in space_spec]
    ax3.bar(xs, fprs, width=0.55, color=cols, zorder=3)
    ax3.set_yscale("log")
    min_fpr = min(v for v in fprs if v > 0)
    ax3.set_ylim(10 ** (np.floor(np.log10(min_fpr)) - 0.5), 3.0)
    ax3.set_xticks(xs)
    ax3.set_xticklabels([lbl for _, lbl, _, _ in space_spec], fontsize=9.5)
    ax3.tick_params(axis="x", length=0, pad=5)
    ax3.tick_params(axis="y", labelsize=10.5)
    ax3.grid(True, axis="y", color=st.GRID, lw=0.8, zorder=0)
    ax3.set_ylabel("Random FPR (%) — lower is better", fontsize=11, fontweight="bold")
    ax3.set_title("Random FPR (1B queries)", fontsize=12, fontweight="bold", color=st.TEXT, pad=8)
    for i, v in enumerate(fprs):
        ax3.text(xs[i], v * 1.28, fmt_fpr(v), ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=st.TEXT)
    ratio = fprs[3] / fprs[1]
    ax3.annotate(
        f"{ratio:,.0f}× lower",
        xy=(1, fprs[1] * 2.5),
        xytext=(1.65, 0.035),
        arrowprops=dict(arrowstyle="->", color=st.TEXT, lw=1.3),
        fontsize=10.5,
        fontweight="bold",
        color="#1E607E",
        ha="center",
    )

    fig.suptitle(
        "Human T2T-CHM13v2.0 (3.11B 31-mers, raw DNA): Iso-space comparison (4 GiB = 11.0 bpk, 1B queries)",
        fontsize=13,
        fontweight="bold",
        color=st.TEXT,
    )
    for ext in ("pdf", "png"):
        fig.savefig(BUILD / f"human_chm13_iso_space.{ext}", dpi=300)
    fig.savefig(DOCS / "human_chm13_iso_space.png", dpi=300)
    plt.close(fig)
    print(f"Saved human CHM13 plots -> {DOCS}/human_chm13_iso_*.png and {BUILD}/human_chm13_iso_*.pdf")


if __name__ == "__main__":
    d5090 = load_rows(CSV_5090)
    dgh = load_rows(CSV_GH200)
    make_human_figures(d5090, dgh)
