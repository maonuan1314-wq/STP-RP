"""Fig. 2: Accuracy vs. static model storage Pareto curves with zoomed insets for low-storage clusters.
Data source: data/SVM_COMPRESSION_RESULTS.csv (5 seeds per split; AudioMNIST: unweighted mean of 5 folds).
Both rows share exact log-scale Model storage (KiB) x-axis and uniform y-scale per dataset.
Inset segments are mathematically clipped to each zoom box (zero off-axis PDF strokes) and
connectors attach cleanly without crossing tick labels or curves.
Double-column figure width: 514.07 pt (181.35 mm), no SD bars.
"""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "1797897600")
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment = None

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR.parent / "build"
DATA = OUTPUT_DIR.parent / "data" / "SVM_COMPRESSION_RESULTS.csv"
DEST = OUTPUT_DIR / "Fig02_Ratio"
QA_DIR = OUTPUT_DIR / "qa"

W_PT, H_PT = 514.07, 334.0
LEFT_PT, RIGHT_PT, GUTTER_PT = 34.0, 6.0, 28.0
COL_W = (W_PT - LEFT_PT - RIGHT_PT - 2.0 * GUTTER_PT) / 3.0  # 139.357 pt
Y0_TOP, H_TOP = 198.0, 114.0
Y0_BOT, H_BOT = 44.0, 102.0

I, G, T, R, D, S, H, K = (
    "Identity",
    "STP-Gaussian",
    "STP-Trainable",
    "Gaussian RP",
    "Dense-T",
    "SRP",
    "SRHT",
    "Gaussian TRP",
)
RANDOM = [G, H, S, K, R]
COMPARE = [T, D, G]

PANELS = [
    (
        "Fashion-MNIST",
        784,
        [196, 280, 392, 504, 588],
        (7.5, 2590.0),
        [10, 100, 1000],
        (79.7, 84.8),
        [80, 81, 82, 83, 84],
        "{:.0f}",
    ),
    (
        "AudioMNIST",
        3200,
        [800, 1120, 1600, 2016, 2400],
        (31.0, 42900.0),
        [100, 1000, 10000],
        (93.3, 95.8),
        [93.5, 94.0, 94.5, 95.0, 95.5],
        "{:.1f}",
    ),
    (
        "UCI HAR",
        561,
        [136, 204, 289, 357, 425],
        (4.0, 1350.0),
        [10, 100, 1000],
        (92.7, 96.7),
        [93, 94, 95, 96],
        "{:.0f}",
    ),
]

# Zoomed insets ONLY on panels where curves genuinely pack/overlap closely
# (AudioMNIST top & bottom are already well-separated, so kept clean without insets).
INSETS = {
    # Top (a) Fashion-MNIST: linear inset x-axis [20, 30, 40]
    (0, 0): (
        (13.8, 45.0),
        (82.95, 84.08),
        [0.48, 0.14, 0.49, 0.39],
        [20, 30, 40],
        [83.2, 83.6, 84.0],
        "{:.1f}",
        "left",
        "bottom",
        [((13.8, 82.95), (13.8, 84.08)), ((45.0, 84.08), (45.0, 84.08))],
    ),
    # Top (c) UCI HAR: linear inset x-axis [10, 15, 20]
    (0, 2): (
        (6.8, 21.5),
        (95.60, 96.45),
        [0.41, 0.14, 0.42, 0.36],
        [10, 15, 20],
        [95.8, 96.0, 96.2],
        "{:.1f}",
        "right",
        "bottom",
        [((6.8, 95.60), (6.8, 95.60)), ((21.5, 96.45), (6.8, 96.45))],
    ),
    # Bottom (a) Fashion-MNIST: linear inset x-axis [10, 20, 30, 40]
    (1, 0): (
        (8.0, 44.0),
        (83.52, 84.12),
        [0.46, 0.15, 0.51, 0.45],
        [10, 20, 30, 40],
        [83.6, 83.8, 84.0],
        "{:.1f}",
        "left",
        "bottom",
        [((44.0, 83.52), (8.0, 84.12)), ((44.0, 84.12), (44.0, 84.12))],
    ),
    # Bottom (c) UCI HAR: linear inset x-axis [5, 10, 15, 20]
    (1, 2): (
        (4.0, 21.5),
        (94.90, 96.48),
        [0.37, 0.15, 0.45, 0.44],
        [5, 10, 15, 20],
        [95.0, 95.5, 96.0],
        "{:.1f}",
        "right",
        "bottom",
        [((21.5, 96.48), (4.0, 96.48)), ((21.5, 94.90), (4.0, 94.90))],
    ),
}

INK = "#22272D"
REF_COLOR = "#7E8790"
ZOOM_EDGE = "#5E6B78"
CONN_COLOR = "#8E9AA6"

STYLES = {
    G: ("#C23B22", "o", (0, (3.4, 1.3)), 1.24, 4.55, "white", 1.08),
    T: ("#14665C", "D", "-", 1.38, 3.10, "#14665C", 0.45),
    D: ("#2B5B8C", "v", (0, (4.2, 1.5, 1.0, 1.5)), 1.02, 4.00, "white", 0.80),
    R: ("#4E79A7", "s", "-", 0.90, 3.55, "white", 0.74),
    S: ("#6A7582", "+", (0, (1.2, 1.2)), 0.92, 4.50, "none", 0.84),
    K: ("#B57C2A", "^", (0, (4.4, 1.7)), 0.90, 3.85, "white", 0.76),
    H: ("#8267A1", "x", (0, (3.6, 1.4, 0.9, 1.4)), 0.90, 4.25, "none", 0.80),
    I: ("#22272D", "*", "None", 0.0, 5.90, "#22272D", 0.40),
}

RC = {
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
    "xtick.minor.size": 1.4,
    "xtick.minor.width": 0.42,
    "xtick.major.width": 0.56,
    "ytick.major.width": 0.56,
    "xtick.major.pad": 2.1,
    "ytick.major.pad": 2.1,
    "legend.frameon": False,
    "axes.grid": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "stp-fig02-v6-clean",
    "savefig.facecolor": "white",
}


def style(method: str, scale: float = 1.0) -> dict:
    c, mk, ls, lw, ms, fc, ew = STYLES[method]
    return dict(
        color=c,
        marker=mk,
        linestyle=ls,
        linewidth=lw * scale,
        markersize=ms * scale,
        markeredgewidth=ew * scale,
        markerfacecolor=fc,
        markeredgecolor=c,
        label=method,
    )


def read_table() -> dict:
    with DATA.open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert (
        len(rows) == 108 and len(set((r["dataset"], r["method"], int(r["d"])) for r in rows)) == 108
    )
    out = {}
    for ds, n, dims, *_ in PANELS:
        for m in [I, *RANDOM, T, D]:
            group = sorted(
                (r for r in rows if r["dataset"] == ds and r["method"] == m),
                key=lambda r: int(r["d"]),
            )
            assert all(
                int(r["D"]) == n and abs(float(r["rho"]) - n / int(r["d"])) < 1e-10 for r in group
            )
            assert [int(r["d"]) for r in group] == ([n] if m == I else dims)
            out[ds, m] = [
                (int(r["d"]), float(r["total_static_KiB"]), float(r["test_acc_pct"])) for r in group
            ]
            assert all(x > 0 and 0 < a <= 100 for _, x, a in out[ds, m])
    return out


def points(values: list) -> list[tuple[float, float]]:
    return sorted((kib, acc) for _d, kib, acc in values)


def clip_segment_linear(
    p0: tuple[float, float],
    p1: tuple[float, float],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Liang-Barsky clipping in linear (x, y) space so off-inset strokes never enter PDF stream."""
    x0, y0 = p0
    x1, y1 = p1
    xmin, xmax = xlim
    ymin, ymax = ylim
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        if p == 0.0:
            if q < 0.0:
                return None
        else:
            t = q / p
            if p < 0.0:
                if t > t1:
                    return None
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return None
                if t < t1:
                    t1 = t
    return (x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy)


def plot_series(
    ax,
    table,
    ds: str,
    methods: list[str],
    row: int,
    scale: float = 1.0,
    clip_box: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> None:
    x0_id, y0_id = points(table[ds, I])[0]
    ref = dict(lw=0.65 * scale, color=REF_COLOR, ls=(0, (3.4, 2.0)), zorder=0.75)

    if clip_box is None:
        ax.axhline(y0_id, **ref)
        ax.axvline(x0_id, **ref)
    else:
        zx, zy = clip_box
        if zy[0] <= y0_id <= zy[1]:
            ax.plot([zx[0], zx[1]], [y0_id, y0_id], **ref)
        if zx[0] <= x0_id <= zx[1]:
            ax.plot([x0_id, x0_id], [zy[0], zy[1]], **ref)

    for layer, m in enumerate(reversed(methods)):
        pts = points(table[ds, m])
        fmt = style(m, scale=scale)
        if clip_box is None:
            xs, ys_val = zip(*pts)
            if row == 0:
                ax.plot(xs, ys_val, **fmt, zorder=2 + layer)
            else:
                ax.plot(
                    xs,
                    ys_val,
                    color=fmt["color"],
                    linestyle=fmt["linestyle"],
                    linewidth=fmt["linewidth"],
                    zorder=2 + layer,
                )
                z_mk = 8 if m == T else (7 if m == G else 6)
                ax.plot(xs, ys_val, **dict(fmt, linestyle="None"), zorder=z_mk)
        else:
            zx, zy = clip_box
            # Draw only clipped segments strictly inside (zx, zy)
            for a, b in zip(pts[:-1], pts[1:]):
                seg = clip_segment_linear(a, b, zx, zy)
                if seg is not None:
                    ax.plot(
                        [seg[0][0], seg[1][0]],
                        [seg[0][1], seg[1][1]],
                        color=fmt["color"],
                        linestyle=fmt["linestyle"],
                        linewidth=fmt["linewidth"],
                        zorder=2 + layer,
                    )
            # Draw only markers strictly inside (zx, zy)
            in_pts = [(x, y) for x, y in pts if zx[0] <= x <= zx[1] and zy[0] <= y <= zy[1]]
            if in_pts:
                ixs, iys = zip(*in_pts)
                z_mk = (8 if m == T else (7 if m == G else 6)) if row == 1 else (5 + layer)
                ax.plot(ixs, iys, **dict(fmt, linestyle="None"), zorder=z_mk)

    if clip_box is None or (
        clip_box[0][0] <= x0_id <= clip_box[0][1] and clip_box[1][0] <= y0_id <= clip_box[1][1]
    ):
        ax.plot([x0_id], [y0_id], **style(I, scale=scale), zorder=12)


def draw() -> None:
    table = read_table()
    fig = plt.figure(figsize=(W_PT / 72.0, H_PT / 72.0), facecolor="white")
    center_x = (LEFT_PT + (W_PT - RIGHT_PT)) / 2.0 / W_PT
    axes_list = []
    inset_axes = []
    panel_ids = []

    for row, methods in enumerate((RANDOM, COMPARE)):
        leg_y = 323.5 / H_PT if row == 0 else 158.0 / H_PT
        handles = [Line2D([], [], **style(m)) for m in methods + [I]]
        fig.legend(
            handles,
            methods + [I],
            ncol=len(methods) + 1,
            loc="center",
            bbox_to_anchor=(center_x, leg_y),
            handlelength=2.25,
            handletextpad=0.45,
            columnspacing=1.35,
            borderaxespad=0.0,
            borderpad=0.0,
            fontsize=7.6,
        )

        y0 = Y0_TOP if row == 0 else Y0_BOT
        h = H_TOP if row == 0 else H_BOT

        for col, (ds, n, dd, xx, xt, ylim, yticks, yfmt) in enumerate(PANELS):
            x0 = LEFT_PT + col * (COL_W + GUTTER_PT)
            ax = fig.add_axes([x0 / W_PT, y0 / H_PT, COL_W / W_PT, h / H_PT])
            pid = f"{chr(97 + col)}{row + 1}"
            ax.set_gid(pid)
            axes_list.append(ax)
            panel_ids.append(pid)

            ax.set_ylim(*ylim)
            ax.set_yticks(yticks, [yfmt.format(t) for t in yticks])
            ax.tick_params(axis="both", labelsize=7.2)

            assert xx[0] > 0 and all(t > 0 for t in xt)
            ax.set_xscale("log", base=10)
            ax.set_xlim(*xx)
            ax.xaxis.set_major_locator(FixedLocator(xt))
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(2, 3, 4, 5, 6, 7, 8, 9)))
            ax.set_xticks(xt, [rf"$10^{{{int(round(math.log10(t)))}}}$" for t in xt])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel("Model storage (KiB)", fontsize=7.8, labelpad=2.0)

            if col == 0:
                fig.text(
                    9.5 / W_PT,
                    (y0 + h / 2.0) / H_PT,
                    "Accuracy (%)",
                    rotation=90,
                    rotation_mode="anchor",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                )

            plot_series(ax, table, ds, methods, row, scale=1.0, clip_box=None)

            if (row, col) in INSETS:
                zx, zy, ibounds, ix_ticks, iy_ticks, iy_fmt, y_side, x_side, conns = INSETS[
                    row, col
                ]
                assert zx[0] > 0 and all(t > 0 for t in ix_ticks)
                rect = Rectangle(
                    (zx[0], zy[0]),
                    zx[1] - zx[0],
                    zy[1] - zy[0],
                    facecolor="none",
                    edgecolor=ZOOM_EDGE,
                    linewidth=0.55,
                    linestyle=(0, (2.2, 1.4)),
                    zorder=13,
                )
                ax.add_patch(rect)

                ax_in = ax.inset_axes(ibounds, zorder=15)
                inset_axes.append(ax_in)
                ax_in.set_facecolor("white")
                ax_in.set_xlim(*zx)
                ax_in.set_ylim(*zy)
                ax_in.xaxis.set_major_locator(FixedLocator(ix_ticks))
                ax_in.set_xticks(ix_ticks, [str(t) for t in ix_ticks])
                ax_in.xaxis.set_minor_locator(FixedLocator([]))
                ax_in.xaxis.set_minor_formatter(NullFormatter())
                ax_in.set_yticks(iy_ticks, [iy_fmt.format(t) for t in iy_ticks])
                if y_side == "right":
                    ax_in.yaxis.tick_right()
                if x_side == "top":
                    ax_in.xaxis.tick_top()
                ax_in.tick_params(
                    axis="both", labelsize=6.5, length=1.8, width=0.45, pad=1.5, colors=INK
                )
                for sp in ax_in.spines.values():
                    sp.set_visible(True)
                    sp.set_color(ZOOM_EDGE)
                    sp.set_linewidth(0.55)

                plot_series(ax_in, table, ds, methods, row, scale=0.86, clip_box=(zx, zy))

                for xy_a, xy_b in conns:
                    cp = ConnectionPatch(
                        xyA=xy_a,
                        coordsA=ax.transData,
                        xyB=xy_b,
                        coordsB=ax_in.transData,
                        color=CONN_COLOR,
                        linewidth=0.48,
                        linestyle="-",
                        zorder=1.2,
                    )
                    fig.add_artist(cp)

            if row == 1:
                col_mid = (x0 + COL_W / 2.0) / W_PT
                fig.text(
                    col_mid,
                    8.5 / H_PT,
                    f"({chr(97 + col)}) {ds}",
                    fontsize=8.2,
                    ha="center",
                    va="center",
                )

    fig.canvas.draw()
    QA_DIR.mkdir(parents=True, exist_ok=True)
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(
            fig,
            axes=axes_list,
            exclude_axes=inset_axes,
            panel_ids=panel_ids,
            row_groups=[["a1", "b1", "c1"], ["a2", "b2", "c2"]],
            column_groups=[["a1", "a2"], ["b1", "b2"], ["c1", "c2"]],
            json_out=QA_DIR / "Fig02_Ratio.alignment.json",
            overlay_svg=QA_DIR / "Fig02_Ratio.alignment.svg",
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
    with mpl.rc_context(RC):
        draw()
