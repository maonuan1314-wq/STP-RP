"""Fig. 3: Block-length sensitivity combining model storage bars (lower half, right axis)
and accuracy stability curves (upper half, uniform 4% left axis) across three datasets.
Data sources: data/BLOCK_SUMMARY.csv and data/BLOCK_RESOURCES.csv (no SD bars).
Double-column figure width: 514.07 pt (181.35 mm), 1x3 equal-width aligned grid.
"""

from __future__ import annotations

import csv
import os
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "1797897600")
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment = None

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR.parent / "build"
DATA_ACC = OUTPUT_DIR.parent / "data" / "BLOCK_SUMMARY.csv"
DATA_RES = OUTPUT_DIR.parent / "data" / "BLOCK_RESOURCES.csv"
DEST = OUTPUT_DIR / "Fig03_Block_Length"
QA_DIR = OUTPUT_DIR / "qa"

# Double-column figure width = 514.07 pt (181.35 mm); equal-width 1x3 dual-axis layout
W_PT, H_PT = 514.07, 174.0
LEFT_PT, RIGHT_PT, GUTTER_PT = 32.0, 32.0, 44.0
COL_W = (W_PT - LEFT_PT - RIGHT_PT - 2.0 * GUTTER_PT) / 3.0  # 120.69 pt
Y0, AX_H = 38.0, 110.0

NAMES = ["STP-Gaussian", "STP-Trainable"]
COLORS = ["#C23B22", "#14665C"]
INK = "#22272D"
GRID = "#E7ECEF"
BAR_FILL, BAR_EDGE, BAR_INK = "#D4EAE6", "#5D9990", "#1F5D55"

# Uniform 4.0% accuracy span across all three datasets; right axis scaled so bars sit cleanly
# in the lower half (<48% height) while accuracy lines sit cleanly in the upper half (>56% height).
PANELS = [
    (
        "Fashion-MNIST",
        784,
        392,
        [14, 28, 56],
        (80.5, 84.5),
        [81, 82, 83, 84],
        (0.0, 60.0),
        [0, 20, 40, 60],
    ),
    (
        "AudioMNIST",
        3200,
        1600,
        [16, 32, 64],
        (92.2, 96.2),
        [93, 94, 95, 96],
        (0.0, 400.0),
        [0, 100, 200, 300, 400],
    ),
    (
        "UCI HAR",
        561,
        357,
        [3, 17, 51],
        (93.2, 97.2),
        [94, 95, 96, 97],
        (0.0, 240.0),
        [0, 60, 120, 180, 240],
    ),
]

STYLE = {
    "font.family": "Times New Roman",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.60,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.major.width": 0.56,
    "ytick.major.width": 0.56,
    "xtick.major.pad": 2.1,
    "ytick.major.pad": 2.1,
    "legend.frameon": False,
    "axes.grid": False,
    "svg.fonttype": "none",
    "svg.hashsalt": "stp-fig03-v4-dual",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def extract() -> tuple[dict, dict]:
    with DATA_ACC.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    result = {(r["dataset"], r["method"], int(r["b"])): r for r in rows}
    assert len(result) == len(rows) == 18
    means = {}
    for ds, dim, d, bs, *_ in PANELS:
        for m in NAMES:
            for b in bs:
                k = (ds, m, b)
                r = result[k]
                assert (int(r["D"]), int(r["d"]), int(r["n_models"]), int(r["n_units"])) == (
                    dim,
                    d,
                    25 if ds == "AudioMNIST" else 5,
                    5,
                )
                means[k] = D(r["test_acc_pct"])

    with DATA_RES.open(encoding="utf-8-sig", newline="") as f:
        rrows = list(csv.DictReader(f))
    rmap = {(r["dataset"], r["method"], int(r["b"])): int(r["total_B"]) for r in rrows}
    assert len(rmap) == 18
    kibs = {}
    for ds, _dim, _d, bs, *_ in PANELS:
        for b in bs:
            b_g = rmap[ds, "STP-Gaussian", b]
            b_t = rmap[ds, "STP-Trainable", b]
            assert b_g == b_t and b_g > 0
            kibs[ds, b] = D(b_g) / D(1024)
    return means, kibs


def series(j: int) -> dict:
    if j == 0:
        return dict(
            color=COLORS[0],
            linewidth=1.28,
            linestyle=(0, (3.4, 1.3)),
            marker="o",
            markerfacecolor="white",
            markeredgewidth=1.12,
            markeredgecolor=COLORS[0],
            markersize=4.75,
            label=NAMES[0],
        )
    return dict(
        color=COLORS[1],
        linewidth=1.40,
        linestyle="-",
        marker="D",
        markerfacecolor=COLORS[1],
        markeredgewidth=0.45,
        markeredgecolor=COLORS[1],
        markersize=3.20,
        label=NAMES[1],
    )


def acc_label_offset(ds: str, j: int, idx: int) -> tuple[float, float, str, str]:
    """Place accuracy labels cleanly above/below curves without crossing lines or bars."""
    if ds == "UCI HAR":
        # Both curves sit tightly around 96.15-96.33; Gaussian slightly above Trainable
        if j == 0:
            return (0.0, 5.2, "center", "bottom")
        return (0.0, -5.8, "center", "top")
    if j == 1:
        return (0.0, 5.0, "center", "bottom")
    return (0.0, -5.6, "center", "top")


def draw() -> None:
    means, kibs = extract()
    fig = plt.figure(figsize=(W_PT / 72.0, H_PT / 72.0), facecolor="white")
    primary_axes = []
    twin_axes = []
    labs = []
    objs = []
    bars_all = []

    for i, (ds, _, _d, bs, ylim_l, yticks_l, ylim_r, yticks_r) in enumerate(PANELS):
        x0 = LEFT_PT + i * (COL_W + GUTTER_PT)
        ax = fig.add_axes([x0 / W_PT, Y0 / H_PT, COL_W / W_PT, AX_H / H_PT])
        ax.set_gid(chr(97 + i))
        primary_axes.append(ax)

        ax_r = ax.twinx()
        twin_axes.append(ax_r)
        ax_r.spines["top"].set_visible(False)
        ax_r.spines["left"].set_visible(False)
        ax_r.spines["bottom"].set_visible(False)
        ax_r.spines["right"].set_visible(True)
        ax_r.spines["right"].set_color(BAR_INK)
        ax_r.spines["right"].set_linewidth(0.56)

        # Keep primary accuracy axis visually on top of background storage bars
        ax.set_zorder(ax_r.get_zorder() + 1)
        ax.patch.set_visible(False)

        xs = [0, 1, 2]
        ax.set_xlim(-0.55, 2.55)
        ax.set_xticks(xs, [str(b) for b in bs])
        ax.set_ylim(*ylim_l)
        ax.set_yticks(yticks_l, [f"{y:.0f}" for y in yticks_l])
        ax.tick_params(axis="both", labelsize=7.2)

        ax_r.set_ylim(*ylim_r)
        ax_r.set_yticks(yticks_r, [str(t) for t in yticks_r])
        ax_r.tick_params(axis="y", labelsize=6.9, colors=BAR_INK, length=2.2, width=0.52, pad=2.0)

        objs.extend(ax.get_xticklabels() + ax.get_yticklabels() + ax_r.get_yticklabels())
        objs.append(ax.set_xlabel(r"Block length $b$", fontsize=7.8, labelpad=2.0))

        if i == 0:
            fig.text(
                9.0 / W_PT,
                (Y0 + AX_H / 2.0) / H_PT,
                "Accuracy (%)",
                rotation=90,
                rotation_mode="anchor",
                ha="center",
                va="center",
                fontsize=7.8,
            )
        if i == 2:
            fig.text(
                (W_PT - 8.5) / W_PT,
                (Y0 + AX_H / 2.0) / H_PT,
                "Model storage (KiB)",
                rotation=90,
                rotation_mode="anchor",
                ha="center",
                va="center",
                fontsize=7.6,
                color=BAR_INK,
            )

        # Background storage bars (lower half) + direct values above each bar
        for idx, b in enumerate(bs):
            kv = kibs[ds, b]
            bar = ax_r.bar(
                idx,
                float(kv),
                width=0.44,
                facecolor=BAR_FILL,
                edgecolor=BAR_EDGE,
                linewidth=0.50,
                zorder=1.0,
            )[0]
            bar.set_gid(f"bar-{i + 1}-b{b}")
            bars_all.append(bar)
            b_txt = str(kv.quantize(D("0.1"), rounding=ROUND_HALF_UP))
            blab = ax_r.annotate(
                b_txt,
                (idx, float(kv)),
                xytext=(0.0, 2.4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.6,
                color=BAR_INK,
                zorder=2.5,
            )
            labs.append((ax, blab))

        # Foreground accuracy curves (upper half)
        for j, m in enumerate(NAMES):
            vals = [means[ds, m, b] for b in bs]
            (ln,) = ax.plot(xs, [float(y) for y in vals], **series(j), zorder=4 + j)
            ln.set_gid(f"panel-{i + 1}-{m}")
            for idx, (b, y) in enumerate(zip(bs, vals)):
                val_str = str(y.quantize(D("0.01"), rounding=ROUND_HALF_UP))
                dx, dy, ha, va = acc_label_offset(ds, j, idx)
                txt = ax.annotate(
                    val_str,
                    (idx, float(y)),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    fontsize=6.7,
                    color=COLORS[j],
                    zorder=7,
                )
                txt.set_gid(f"value-{i + 1}-{m}-{b}")
                labs.append((ax, txt))

        objs.append(
            fig.text(
                (x0 + COL_W / 2.0) / W_PT,
                7.2 / H_PT,
                f"({chr(97 + i)}) {ds}",
                ha="center",
                va="center",
                fontsize=8.2,
            )
        )

    center_x = (LEFT_PT + (W_PT - RIGHT_PT)) / 2.0 / W_PT
    handles = [
        Line2D([], [], **series(1)),
        Line2D([], [], **series(0)),
        Patch(facecolor=BAR_FILL, edgecolor=BAR_EDGE, linewidth=0.55, label="Model storage (KiB)"),
    ]
    lg = fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(center_x, 162.5 / H_PT),
        ncol=3,
        borderaxespad=0.0,
        borderpad=0.0,
        handlelength=2.1,
        columnspacing=1.65,
        handletextpad=0.50,
        fontsize=7.5,
    )
    objs.append(lg)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for ax, obj in labs:
        rect = obj.get_window_extent(renderer)
        assert ax.bbox.contains(rect.x0, rect.y0) and ax.bbox.contains(rect.x1, rect.y1), (
            obj.get_text()
        )
        assert not any(rect.overlaps(bx) for bx in boxes), obj.get_text()
        boxes.append(rect)
    for obj in objs:
        r = obj.get_window_extent(renderer)
        assert fig.bbox.contains(r.x0, r.y0) and fig.bbox.contains(r.x1, r.y1), str(obj)

    QA_DIR.mkdir(parents=True, exist_ok=True)
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(
            fig,
            axes=primary_axes,
            exclude_axes=twin_axes,
            panel_ids=["a", "b", "c"],
            row_groups=[["a", "b", "c"]],
            json_out=QA_DIR / "Fig03_Block_Length.alignment.json",
            overlay_svg=QA_DIR / "Fig03_Block_Length.alignment.svg",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            strict=True,
        )

    fig.savefig(DEST.with_suffix(".pdf"))
    fig.savefig(QA_DIR / (DEST.name + ".svg"))
    fig.savefig(QA_DIR / (DEST.name + ".png"), dpi=600)
    plt.close(fig)
    print("Exported", DEST)


if __name__ == "__main__":
    with mpl.rc_context(STYLE):
        draw()
