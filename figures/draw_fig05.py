"""Fig. 5: Fashion-MNIST CPU batch-128 inference time per sample (including uncompressed Identity).
Data source: data/CPU_B128_SUMMARY.csv.
Merged two-panel figure (Linear SVM & MLP) with shared y-axis, Identity reference row,
and STP hero highlight matched to Fig. 4, Fig. 6, and Fig. 7.
Double-column figure width: 514.07 pt (181.35 mm).
"""

from __future__ import annotations

import csv
import os
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "1797897600")
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment = None

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR.parent / "build"
DATA = OUTPUT_DIR.parent / "data" / "CPU_B128_SUMMARY.csv"
DEST = OUTPUT_DIR / "Fig04_CPU_Latency"
QA_DIR = OUTPUT_DIR / "qa"

I = "Identity"
METHODS = [
    I,
    "Gaussian RP",
    "SRP",
    "SRHT",
    "Gaussian TRP",
    "STP-Gaussian",
    "Dense-T",
    "STP-Trainable",
]
HERO_METHODS = {"STP-Gaussian", "STP-Trainable"}
HEADS = [("SVM", "(a) Linear SVM"), ("MLP", "(b) MLP")]

# Double-column figure width = 514.07 pt; 8 rows (Identity + 7 projections)
W_PT, H_PT = 514.07, 206.0
LEFT_PT, GUTTER_PT, RIGHT_PT = 58.0, 14.0, 4.0
PLOT_W = (W_PT - LEFT_PT - GUTTER_PT - RIGHT_PT) / 2.0  # 219.035 pt
Y0, AX_H = 36.5, 149.0

INK = "#22272D"
HERO_INK = "#114D46"
HERO_BAND = "#EDF6F4"
GRID = "#E7ECEF"
GROUP_RULE = "#C2CCD6"
PALE_BLUE, BLUE_EDGE = "#C4D7EA", "#3B638C"
HERO_TEAL, TEAL_EDGE = "#166B61", "#0F4C45"
REF_GREY, REF_EDGE = "#D2D8DE", "#6D7782"

STYLE = {
    "font.family": "Times New Roman",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.58,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "stp-fig04-v4-id",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def load_data() -> dict[tuple[str, str, str], Decimal]:
    result: dict[tuple[str, str, str], Decimal] = {}
    with DATA.open(encoding="utf-8-sig", newline="") as fp:
        for r in csv.DictReader(fp):
            if int(r["batch"]) != 128:
                continue
            h, m, s = r["head"], r["method"], r["scope"]
            if h not in ("SVM", "MLP") or m not in METHODS or s not in ("projection", "end_to_end"):
                continue
            us = Decimal(r["ms_sample_median"]) * Decimal(1000)
            key = (h, m, s)
            assert key not in result
            result[key] = us
    for h, _ in HEADS:
        assert result[h, I, "projection"] == 0 and result[h, I, "end_to_end"] > 0
        for m in METHODS[1:]:
            assert result[h, m, "projection"] > 0 and result[h, m, "end_to_end"] > 0
    return result


def fmt_val(value: Decimal) -> str:
    return str(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def draw(vals: dict[tuple[str, str, str], Decimal]) -> None:
    fig = plt.figure(figsize=(W_PT / 72.0, H_PT / 72.0), facecolor="white")
    bar_styles = {
        "projection": dict(facecolor=PALE_BLUE, edgecolor=BLUE_EDGE, linewidth=0.45),
        "end_to_end": dict(facecolor=HERO_TEAL, edgecolor=TEAL_EDGE, linewidth=0.40),
        "identity": dict(facecolor=REF_GREY, edgecolor=REF_EDGE, linewidth=0.45),
    }

    axes_list = []
    labels = []
    objs = []
    bars = []

    for j, (head, title) in enumerate(HEADS):
        x0 = LEFT_PT + j * (PLOT_W + GUTTER_PT)
        ax = fig.add_axes([x0 / W_PT, Y0 / H_PT, PLOT_W / W_PT, AX_H / H_PT])
        ax.set_gid(chr(97 + j))
        axes_list.append(ax)

        ax.set_xlim(0.0, 26.2)
        ax.set_ylim(len(METHODS) - 0.5, -0.5)
        ax.set_xticks(range(0, 26, 5))
        ax.set_yticks(range(len(METHODS)))

        if j == 0:
            ax.set_yticklabels(METHODS)
            for tick_lbl, m in zip(ax.get_yticklabels(), METHODS):
                if m in HERO_METHODS:
                    tick_lbl.set_fontweight("bold")
                    tick_lbl.set_color(HERO_INK)
            objs.extend(ax.get_yticklabels())
        else:
            ax.set_yticklabels([])

        ax.tick_params(axis="y", length=0, pad=3.8, labelsize=7.3)
        ax.tick_params(axis="x", width=0.55, length=2.4, pad=2.1, labelsize=7.2)
        ax.set_xlabel("Time per sample (µs)", labelpad=2.0, fontsize=7.8)
        objs.extend(ax.get_xticklabels())

        for i, m in enumerate(METHODS):
            if m in HERO_METHODS:
                ax.axhspan(i - 0.5, i + 0.5, facecolor=HERO_BAND, edgecolor="none", zorder=0.05)
            if i < len(METHODS) - 1:
                is_sep = i in (0, 5)
                ax.axhline(
                    i + 0.5,
                    color=GROUP_RULE if is_sep else GRID,
                    linewidth=0.55 if is_sep else 0.40,
                    linestyle=(0, (2.6, 1.8)) if is_sep else "-",
                    zorder=0.15,
                )

        for i, m in enumerate(METHODS):
            if m == I:
                v = vals[head, I, "end_to_end"]
                bar = ax.barh(i, float(v), height=0.46, zorder=2.0, **bar_styles["identity"])[0]
                bar.set_gid(f"{head}-Identity-end_to_end")
                bars.append(bar)
                lab = ax.annotate(
                    fmt_val(v),
                    xy=(float(v), i),
                    xytext=(2.6, 0.0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=6.75,
                    color=INK,
                    zorder=4.0,
                )
                labels.append((lab, ax))
                continue

            is_hero = m in HERO_METHODS
            for s, y in [("projection", i - 0.215), ("end_to_end", i + 0.215)]:
                v = vals[head, m, s]
                bar = ax.barh(y, float(v), height=0.34, zorder=2.0, **bar_styles[s])[0]
                bar.set_gid(f"{head}-{m.replace(' ', '_')}-{s}")
                bars.append(bar)
                lab = ax.annotate(
                    fmt_val(v),
                    xy=(float(v), y),
                    xytext=(2.6, 0.0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=6.75,
                    fontweight="bold" if is_hero else "normal",
                    color=HERO_INK if is_hero else INK,
                    zorder=4.0,
                )
                labels.append((lab, ax))

        objs.append(
            fig.text(
                (x0 + PLOT_W / 2.0) / W_PT,
                6.5 / H_PT,
                title,
                ha="center",
                va="center",
                fontsize=8.2,
            )
        )

    center_x = (LEFT_PT + (W_PT - RIGHT_PT)) / 2.0 / W_PT
    handles = [
        Patch(label="Projection only", **bar_styles["projection"]),
        Patch(label="Full model", **bar_styles["end_to_end"]),
        Patch(label="Identity (uncompressed)", **bar_styles["identity"]),
    ]
    lg = fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(center_x, 196.5 / H_PT),
        frameon=False,
        ncol=3,
        columnspacing=1.55,
        fontsize=7.5,
        handlelength=1.50,
        handleheight=0.75,
        borderaxespad=0.0,
        borderpad=0.0,
        handletextpad=0.45,
    )
    objs.append(lg)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for lab, ax in labels:
        box = lab.get_window_extent(renderer)
        assert ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1), lab.get_text()
        assert not any(box.overlaps(b) for b in boxes), lab.get_text()
        assert not any(box.overlaps(bar.get_window_extent(renderer)) for bar in bars), (
            lab.get_text()
        )
        boxes.append(box)
    assert len(boxes) == 30
    for obj in objs:
        r = obj.get_window_extent(renderer)
        assert fig.bbox.contains(r.x0, r.y0) and fig.bbox.contains(r.x1, r.y1), str(obj)

    QA_DIR.mkdir(parents=True, exist_ok=True)
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(
            fig,
            axes=axes_list,
            panel_ids=["a", "b"],
            row_groups=[["a", "b"]],
            json_out=QA_DIR / "Fig04_CPU_Latency.alignment.json",
            overlay_svg=QA_DIR / "Fig04_CPU_Latency.alignment.svg",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
        )

    fig.savefig(DEST.with_suffix(".pdf"))
    fig.savefig(DEST.with_suffix(".svg"))
    fig.savefig(DEST.with_suffix(".png"), dpi=600)
    plt.close(fig)
    print("Exported", DEST)


if __name__ == "__main__":
    with mpl.rc_context(STYLE):
        draw(load_data())
