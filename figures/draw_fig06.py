"""Fig. 6: Measured single-sample latency on STM32 (including uncompressed Identity & MLP).
Data sources: data/STM32_RESULTS.csv + data/STM32_deployment.csv.
Three equal-width panels sharing one y-axis:
  (a) Projection only (STM32H7S78-DK & NUCLEO-H743ZI2)
  (b) Linear SVM full model (STM32H7S78-DK & NUCLEO-H743ZI2, with Identity)
  (c) MLP full model (STM32H7S78-DK, with Identity — STP beats Identity by 28.1%)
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
DATA_93 = OUTPUT_DIR.parent / "data" / "STM32_RESULTS.csv"
DATA_28 = OUTPUT_DIR.parent / "data" / "STM32_deployment.csv"
DEST = OUTPUT_DIR / "Fig05_STM32_Latency"
QA_DIR = OUTPUT_DIR / "qa"

I = "Identity"
METHODS = (
    I,
    "Gaussian RP",
    "SRP",
    "SRHT",
    "Gaussian TRP",
    "STP-Gaussian",
    "Dense-T",
    "STP-Trainable",
)
HERO_METHODS = {"STP-Gaussian", "STP-Trainable"}
BOARDS = ("STM32H7S78-DK", "NUCLEO-H743ZI2")
PANELS = (
    ("Projection", "(a) Projection only", BOARDS),
    ("SVM", "(b) Linear SVM", BOARDS),
    ("MLP", "(c) MLP (H7S78-DK)", ("STM32H7S78-DK",)),
)

# Double-column figure width = 514.07 pt; 1x3 equal-width grid matched to Fig. 7
W_PT, H_PT = 514.07, 194.0
LEFT_PT, GUTTER_PT, RIGHT_PT = 58.0, 11.0, 4.0
COL_W = (W_PT - LEFT_PT - 2.0 * GUTTER_PT - RIGHT_PT) / 3.0  # 143.357 pt
Y0, AX_H = 35.5, 138.0
LIMIT = 8.0

INK = "#22272D"
MUTED = "#7E8790"
HERO_INK = "#114D46"
HERO_BAND = "#EDF6F4"
GRID = "#E7ECEF"
GROUP_RULE = "#C2CCD6"
# Harmonized two-board palette (a, b) + semantic single-board palette (c, matched to Fig. 7c)
BOARD_COLORS = {
    "STM32H7S78-DK": ("#DFB880", "#8A6129"),
    "NUCLEO-H743ZI2": ("#2E5B84", "#1D3E5C"),
}
MLP_HERO_BAR = ("#166B61", "#0F4C45")
MLP_BASE_BAR = ("#C4D7EA", "#3B638C")
MLP_REF_BAR = ("#D2D8DE", "#6D7782")

STYLE = {
    "font.family": "Times New Roman",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "text.color": INK,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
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
    "svg.hashsalt": "stp-fig05-v4-3panel",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.grid": False,
    "axes.axisbelow": True,
}


def load_data() -> dict[tuple[str, str, str], Decimal]:
    values: dict[tuple[str, str, str], Decimal] = {}
    with DATA_93.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["head"], r["method"], r["board"])
            assert key not in values
            ms = Decimal(r["latency_ms"])
            assert ms.is_finite() and ms > 0
            values[key] = ms
    with DATA_28.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["head"], r["method"], r["board"])
            ms = Decimal(r["latency_ms"])
            if key in values:
                assert abs(values[key] - ms) < Decimal("1e-9"), (key, values[key], ms)
            else:
                values[key] = ms

    for head, _title, bds in PANELS:
        for m in METHODS:
            if head == "Projection" and m == I:
                continue
            for b in bds:
                assert (head, m, b) in values, (head, m, b)
    return values


def draw(values: dict[tuple[str, str, str], Decimal]) -> None:
    fig = plt.figure(figsize=(W_PT / 72.0, H_PT / 72.0), facecolor="white")
    axes_list = []
    labels = []
    objs = []
    bars = []

    for j, (head, title, bds) in enumerate(PANELS):
        x0 = LEFT_PT + j * (COL_W + GUTTER_PT)
        ax = fig.add_axes([x0 / W_PT, Y0 / H_PT, COL_W / W_PT, AX_H / H_PT])
        ax.set_gid(chr(97 + j))
        axes_list.append(ax)

        ax.set_xlim(0.0, LIMIT)
        ax.set_ylim(len(METHODS) - 0.5, -0.5)
        ax.set_xticks([0, 2, 4, 6, 8])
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
        ax.tick_params(axis="x", length=2.4, width=0.55, pad=2.1, labelsize=7.2)
        ax.set_xlabel("Latency per sample (ms)", fontsize=7.8, labelpad=2.0)
        objs.extend(ax.get_xticklabels())

        for n, m in enumerate(METHODS):
            if m in HERO_METHODS:
                ax.axhspan(n - 0.5, n + 0.5, facecolor=HERO_BAND, edgecolor="none", zorder=0.05)
            if n < len(METHODS) - 1:
                is_sep = n in (0, 5)
                ax.axhline(
                    n + 0.5,
                    color=GROUP_RULE if is_sep else GRID,
                    linewidth=0.55 if is_sep else 0.40,
                    linestyle=(0, (2.6, 1.8)) if is_sep else "-",
                    zorder=0.15,
                )

        for n, method in enumerate(METHODS):
            if head == "Projection" and method == I:
                dash = ax.annotate(
                    "—",
                    (0.0, n),
                    xytext=(4.0, 0.0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=7.2,
                    color=MUTED,
                    zorder=4.0,
                )
                labels.append((dash, ax))
                continue

            is_hero = method in HERO_METHODS
            if len(bds) == 2:
                offsets = [(-0.215, bds[0]), (0.215, bds[1])]
                bh = 0.34
            else:
                offsets = [(0.0, bds[0])]
                bh = 0.48

            for dy, board in offsets:
                v = values[head, method, board]
                y = n + dy
                if head == "MLP":
                    if is_hero:
                        color, edge = MLP_HERO_BAR
                    elif method == I:
                        color, edge = MLP_REF_BAR
                    else:
                        color, edge = MLP_BASE_BAR
                else:
                    color, edge = BOARD_COLORS[board]
                bar = ax.barh(
                    y,
                    float(v),
                    height=bh,
                    facecolor=color,
                    edgecolor=edge,
                    linewidth=0.42,
                    zorder=2.0,
                )[0]
                bar.set_gid(f"{head}-{method.replace(' ', '_')}-{board}")
                bars.append(bar)
                txt = str(v.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
                lab = ax.annotate(
                    txt,
                    (float(v), y),
                    xytext=(2.5, 0.0),
                    textcoords="offset points",
                    fontsize=6.65,
                    fontweight="bold" if is_hero else "normal",
                    va="center",
                    ha="left",
                    color=HERO_INK if is_hero else INK,
                    zorder=4.0,
                )
                labels.append((lab, ax))

        objs.append(
            fig.text(
                (x0 + COL_W / 2.0) / W_PT,
                6.5 / H_PT,
                title,
                ha="center",
                va="center",
                fontsize=8.2,
            )
        )

    center_x = (LEFT_PT + (W_PT - RIGHT_PT)) / 2.0 / W_PT
    handles = [
        Patch(
            facecolor=BOARD_COLORS[BOARDS[0]][0],
            edgecolor=BOARD_COLORS[BOARDS[0]][1],
            linewidth=0.45,
            label="STM32H7S78-DK (a, b)",
        ),
        Patch(
            facecolor=BOARD_COLORS[BOARDS[1]][0],
            edgecolor=BOARD_COLORS[BOARDS[1]][1],
            linewidth=0.45,
            label="NUCLEO-H743ZI2 (a, b)",
        ),
        Patch(
            facecolor=MLP_HERO_BAR[0], edgecolor=MLP_HERO_BAR[1], linewidth=0.45, label="STP (c)"
        ),
        Patch(
            facecolor=MLP_BASE_BAR[0],
            edgecolor=MLP_BASE_BAR[1],
            linewidth=0.45,
            label="Other projections (c)",
        ),
        Patch(
            facecolor=MLP_REF_BAR[0], edgecolor=MLP_REF_BAR[1], linewidth=0.45, label="Identity (c)"
        ),
    ]
    lg = fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(center_x, 184.5 / H_PT),
        frameon=False,
        ncol=5,
        columnspacing=1.05,
        handlelength=1.25,
        handletextpad=0.38,
        handleheight=0.72,
        borderpad=0.0,
        borderaxespad=0.0,
        fontsize=6.9,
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
    for obj in objs:
        rect = obj.get_window_extent(renderer)
        assert fig.bbox.contains(rect.x0, rect.y0) and fig.bbox.contains(rect.x1, rect.y1), str(obj)

    QA_DIR.mkdir(parents=True, exist_ok=True)
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(
            fig,
            axes=axes_list,
            panel_ids=["a", "b", "c"],
            row_groups=[["a", "b", "c"]],
            json_out=QA_DIR / "Fig05_STM32_Latency.alignment.json",
            overlay_svg=QA_DIR / "Fig05_STM32_Latency.alignment.svg",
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
