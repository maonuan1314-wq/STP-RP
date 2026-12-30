"""Fig. 4 (MLP Compression): Pareto accuracy-storage curve with zoomed inset + d=392 resource bars.
Fashion-MNIST (D = 784, 5-seed means), 1x3 hybrid figure:
  (a) Classification accuracy (%) vs. full-model storage (KiB, log scale) with mathematically
      clipped zoomed inset magnifying the low-storage high-accuracy region (120-500 KiB)
  (b) Full-model static storage (KiB) at main setting d = 392
  (c) Total multiplications per sample (x10^3) at d = 392 (shared y-axis with (b))
Double-column figure width: 514.07 pt (181.35 mm), no SD error bars.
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
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment = None

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR.parent / "build"
DATA = OUTPUT_DIR.parent / "data" / "MLP_COMPRESSION_RESULTS.csv"
DEST = OUTPUT_DIR / "Fig_MLP_Compression"
QA_DIR = OUTPUT_DIR / "qa"

W_PT, H_PT = 514.07, 194.0
LEFT_PT = 32.0
W_A = 164.0
G_AB = 62.0
W_B = 114.0
G_BC = 20.0
W_C = 114.0
RIGHT_PT = 8.07
assert abs((LEFT_PT + W_A + G_AB + W_B + G_BC + W_C + RIGHT_PT) - W_PT) < 1e-9
Y0, AX_H = 42.0, 120.0

DIMS = [196, 280, 392, 504, 588]
D_IN = 784
MAIN_D = 392
X_LIM_A = (95.0, 3100.0)

I = "Identity"
G = "STP-Gaussian"
T = "STP-Trainable"
D = "Dense-T"
R = "Gaussian RP"
S = "SRP"
H = "SRHT"
K = "Gaussian TRP"

BAR_ORDER = [I, R, S, H, K, G, D, T]
COMPRESSED = [R, S, H, K, D, G, T]
HERO_METHODS = {G, T}

INK = "#22272D"
GRID = "#E7ECEF"
GROUP_RULE = "#C2CCD6"
REF_COLOR = "#7E8790"
ZOOM_EDGE = "#5E6B78"
CONN_COLOR = "#8E9AA6"

HERO_INK = "#114D46"
HERO_BAND = "#EDF6F4"
HERO_BAR = ("#166B61", "#0F4C45")
BASE_BAR = ("#C4D7EA", "#3B638C")
REF_BAR = ("#D2D8DE", "#6D7782")

CURVE_STYLES = {
    T: ("#14665C", "D", "-", 1.44, 3.20, "#14665C", 0.45, 1.00),
    G: ("#C23B22", "o", (0, (3.4, 1.3)), 1.28, 4.75, "white", 1.12, 1.00),
    D: ("#2B5B8C", "v", (0, (4.2, 1.5, 1.0, 1.5)), 1.04, 4.15, "white", 0.82, 0.96),
    R: ("#4E79A7", "s", "-", 0.88, 3.75, "white", 0.76, 0.88),
    S: ("#6A7582", "+", (0, (1.2, 1.2)), 0.92, 4.75, "none", 0.86, 0.90),
    H: ("#8267A1", "x", (0, (3.6, 1.4, 0.9, 1.4)), 0.88, 4.40, "none", 0.82, 0.90),
    K: ("#B57C2A", "^", (0, (4.4, 1.7)), 0.88, 4.00, "white", 0.78, 0.88),
    I: ("#22272D", "*", "None", 0.0, 6.20, "#22272D", 0.40, 1.00),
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
    "svg.hashsalt": "stp-mlp-fig04-v7-clean",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
}


def cstyle(method: str, scale: float = 1.0) -> dict:
    c, mk, ls, lw, ms, fc, ew, al = CURVE_STYLES[method]
    return dict(
        color=c,
        marker=mk,
        linestyle=ls,
        linewidth=lw * scale,
        markersize=ms * scale,
        markeredgewidth=ew * scale,
        markerfacecolor=fc,
        markeredgecolor=c,
        alpha=al,
        label=method,
    )


def fmt_1d(val: float, thousands: bool = True) -> str:
    q = Decimal(str(val)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{q:,.1f}" if thousands else f"{q:.1f}"


def clip_segment_linear(
    p0: tuple[float, float],
    p1: tuple[float, float],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Liang-Barsky clipping in linear (x, y) space for linear-scale zoomed insets."""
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


def load_data() -> tuple[dict[str, list[tuple[float, float]]], dict[str, tuple[float, float]]]:
    with DATA.open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 40

    pareto: dict[str, list[tuple[float, float]]] = {}
    main_res: dict[str, tuple[float, float]] = {}

    id_rows = [r for r in rows if r["method"] == I]
    assert len(id_rows) == 5
    id_set = {
        (
            float(r["test_acc_mean"]),
            float(r["system_B_mean"]) / 1024.0,
            float(r["total_mul_mean"]) / 1000.0,
        )
        for r in id_rows
    }
    assert len(id_set) == 1
    id_acc, id_kib, id_mul = next(iter(id_set))
    assert id_kib > 0 and id_mul > 0
    pareto[I] = [(id_kib, id_acc)]
    main_res[I] = (id_kib, id_mul)

    for m in COMPRESSED:
        grp = [r for r in rows if r["method"] == m]
        assert len(grp) == 5
        pts = []
        for r in grp:
            d = int(r["d"])
            acc = float(r["test_acc_mean"])
            kib = float(r["system_B_mean"]) / 1024.0
            mul_k = float(r["total_mul_mean"]) / 1000.0
            assert 0 < acc <= 100 and kib > 0 and mul_k > 0
            pts.append((d, kib, acc))
            if d == MAIN_D:
                main_res[m] = (kib, mul_k)
        pts.sort(key=lambda t: t[0])
        assert [t[0] for t in pts] == sorted(DIMS)
        pareto[m] = [(t[1], t[2]) for t in pts]
        assert m in main_res

    return pareto, main_res


def plot_pareto_series(
    ax,
    pareto: dict,
    scale: float = 1.0,
    clip_box: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> None:
    id_x, id_y = pareto[I][0]
    ref_kw = dict(color=REF_COLOR, linewidth=0.68 * scale, linestyle=(0, (3.4, 2.0)), zorder=0.8)
    if clip_box is None:
        ax.axhline(id_y, **ref_kw)
        ax.axvline(id_x, **ref_kw)
    else:
        zx, zy = clip_box
        if zy[0] <= id_y <= zy[1]:
            ax.plot([zx[0], zx[1]], [id_y, id_y], **ref_kw)
        if zx[0] <= id_x <= zx[1]:
            ax.plot([id_x, id_x], [zy[0], zy[1]], **ref_kw)

    line_order = [R, K, S, H, D, G, T]
    marker_z = {R: 6.0, K: 6.2, S: 6.6, H: 6.8, D: 7.2, G: 8.0, T: 9.2}
    for idx, m in enumerate(line_order):
        pts = pareto[m]
        fmt = cstyle(m, scale=scale)
        if clip_box is None:
            xs, ys = zip(*pts)
            ax.plot(
                xs,
                ys,
                color=fmt["color"],
                linestyle=fmt["linestyle"],
                linewidth=fmt["linewidth"],
                alpha=fmt["alpha"],
                zorder=2.0 + 0.3 * idx,
            )
            ax.plot(xs, ys, **dict(fmt, linestyle="None"), zorder=marker_z[m])
        else:
            zx, zy = clip_box
            for a, b in zip(pts[:-1], pts[1:]):
                seg = clip_segment_linear(a, b, zx, zy)
                if seg is not None:
                    ax.plot(
                        [seg[0][0], seg[1][0]],
                        [seg[0][1], seg[1][1]],
                        color=fmt["color"],
                        linestyle=fmt["linestyle"],
                        linewidth=fmt["linewidth"],
                        alpha=fmt["alpha"],
                        zorder=2.0 + 0.3 * idx,
                    )
            in_pts = [(x, y) for x, y in pts if zx[0] <= x <= zx[1] and zy[0] <= y <= zy[1]]
            if in_pts:
                ixs, iys = zip(*in_pts)
                ax.plot(ixs, iys, **dict(fmt, linestyle="None"), zorder=marker_z[m])

    if clip_box is None or (
        clip_box[0][0] <= id_x <= clip_box[0][1] and clip_box[1][0] <= id_y <= clip_box[1][1]
    ):
        ax.plot([id_x], [id_y], **cstyle(I, scale=scale), zorder=11.0)


def draw() -> None:
    pareto, main_res = load_data()
    fig = plt.figure(figsize=(W_PT / 72.0, H_PT / 72.0), facecolor="white")
    objs = []

    ax_a = fig.add_axes([LEFT_PT / W_PT, Y0 / H_PT, W_A / W_PT, AX_H / H_PT])
    ax_a.set_gid("a")
    ylim_a = (85.8, 89.6)
    yticks_a = [86, 87, 88, 89]
    xticks_a = [100, 1000]
    assert X_LIM_A[0] > 0 and all(t > 0 for t in xticks_a)
    ax_a.set_xscale("log", base=10)
    ax_a.set_xlim(*X_LIM_A)
    ax_a.xaxis.set_major_locator(FixedLocator(xticks_a))
    ax_a.set_xticks(xticks_a, [r"$10^{2}$", r"$10^{3}$"])
    ax_a.xaxis.set_minor_locator(LogLocator(base=10, subs=(2, 3, 4, 5, 6, 7, 8, 9)))
    ax_a.xaxis.set_minor_formatter(NullFormatter())
    ax_a.set_xlabel("Model storage (KiB)", fontsize=7.8, labelpad=2.0)

    ax_a.set_ylim(*ylim_a)
    ax_a.set_yticks(yticks_a, [f"{t:.0f}" for t in yticks_a])
    ax_a.set_ylabel("Accuracy (%)", fontsize=7.8, labelpad=2.4)
    ax_a.tick_params(axis="both", labelsize=7.2)
    objs.extend(ax_a.get_xticklabels())
    objs.extend(ax_a.get_yticklabels())

    plot_pareto_series(ax_a, pareto, scale=1.0, clip_box=None)

    # Zoomed inset cleanly placed right of Identity vertical line & below Gaussian RP 87.90%
    zx = (115.0, 520.0)
    zy = (87.80, 89.16)
    assert zx[0] > 0
    zrect = Rectangle(
        (zx[0], zy[0]),
        zx[1] - zx[0],
        zy[1] - zy[0],
        facecolor="none",
        edgecolor=ZOOM_EDGE,
        linewidth=0.55,
        linestyle=(0, (2.2, 1.4)),
        zorder=13,
    )
    ax_a.add_patch(zrect)

    # Inset positioned in bottom-right with RIGHT y-ticks so left-edge connectors sit in pure white space
    # between zoom box (x=520) and inset left border (x~562), never crossing Gaussian RP / Dense-T points.
    ax_in = ax_a.inset_axes([0.50, 0.14, 0.37, 0.36], zorder=15)
    ax_in.set_facecolor("white")
    ax_in.set_xlim(*zx)
    ax_in.set_ylim(*zy)
    ix_ticks = [200, 300, 400, 500]
    iy_ticks = [88.0, 88.5, 89.0]
    ax_in.xaxis.set_major_locator(FixedLocator(ix_ticks))
    ax_in.set_xticks(ix_ticks, ["200", "300", "400", "500"])
    ax_in.xaxis.set_minor_locator(FixedLocator([]))
    ax_in.xaxis.set_minor_formatter(NullFormatter())
    ax_in.set_yticks(iy_ticks, ["88.0", "88.5", "89.0"])
    ax_in.yaxis.tick_right()
    ax_in.tick_params(axis="both", labelsize=6.5, length=1.8, width=0.45, pad=1.5, colors=INK)
    for sp in ax_in.spines.values():
        sp.set_visible(True)
        sp.set_color(ZOOM_EDGE)
        sp.set_linewidth(0.55)
    plot_pareto_series(ax_in, pareto, scale=0.84, clip_box=(zx, zy))

    # Connect zoom-box right edge cleanly to inset left edge (zero crossings of data points or ticks)
    for xy_a, xy_b in [((zx[1], zy[1]), (zx[0], zy[1])), ((zx[1], zy[0]), (zx[0], zy[0]))]:
        cp = ConnectionPatch(
            xyA=xy_a,
            coordsA=ax_a.transData,
            xyB=xy_b,
            coordsB=ax_in.transData,
            color=CONN_COLOR,
            linewidth=0.48,
            zorder=1.2,
        )
        fig.add_artist(cp)

    objs.append(
        fig.text(
            (LEFT_PT + W_A / 2.0) / W_PT,
            7.8 / H_PT,
            "(a) Accuracy vs. model storage",
            fontsize=8.2,
            ha="center",
            va="center",
        )
    )

    x_b = LEFT_PT + W_A + G_AB
    x_c = x_b + W_B + G_BC
    ax_b = fig.add_axes([x_b / W_PT, Y0 / H_PT, W_B / W_PT, AX_H / H_PT])
    ax_c = fig.add_axes([x_c / W_PT, Y0 / H_PT, W_C / W_PT, AX_H / H_PT])
    ax_b.set_gid("b")
    ax_c.set_gid("c")

    bar_specs = [
        (
            ax_b,
            "b",
            x_b,
            W_B,
            0,
            (0.0, 2000.0),
            [0, 500, 1000, 1500, 2000],
            ["0", "500", "1,000", "1,500", "2,000"],
            "Model storage (KiB)",
            r"(b) Model storage ($d=392$)",
            True,
        ),
        (
            ax_c,
            "c",
            x_c,
            W_C,
            1,
            (0.0, 500.0),
            [0, 100, 200, 300, 400, 500],
            ["0", "100", "200", "300", "400", "500"],
            r"Multiplications ($\times 10^{3}$)",
            r"(c) Multiplications ($d=392$)",
            False,
        ),
    ]

    bar_labels = []
    bars = []

    for (
        ax,
        pid,
        x0,
        w_panel,
        res_idx,
        xlim,
        xticks,
        xticklabs,
        xlabel,
        caption,
        show_y,
    ) in bar_specs:
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks, xticklabs)
        ax.set_ylim(len(BAR_ORDER) - 0.5, -0.5)
        ax.set_yticks(range(len(BAR_ORDER)))
        ax.tick_params(axis="x", width=0.56, length=2.4, pad=2.1, labelsize=7.2)
        ax.tick_params(axis="y", length=0, pad=3.8, labelsize=7.2)
        ax.set_xlabel(xlabel, fontsize=7.8, labelpad=2.0)
        objs.extend(ax.get_xticklabels())

        if show_y:
            ax.set_yticklabels(BAR_ORDER)
            for tick_lbl, m in zip(ax.get_yticklabels(), BAR_ORDER):
                if m in HERO_METHODS:
                    tick_lbl.set_fontweight("bold")
                    tick_lbl.set_color(HERO_INK)
            objs.extend(ax.get_yticklabels())
        else:
            ax.set_yticklabels([])

        for i, m in enumerate(BAR_ORDER):
            if m in HERO_METHODS:
                ax.axhspan(i - 0.5, i + 0.5, facecolor=HERO_BAND, edgecolor="none", zorder=0.05)
            if i < len(BAR_ORDER) - 1:
                is_group_sep = i in (0, 5)
                ax.axhline(
                    i + 0.5,
                    color=GROUP_RULE if is_group_sep else GRID,
                    linewidth=0.55 if is_group_sep else 0.40,
                    linestyle=(0, (2.6, 1.8)) if is_group_sep else "-",
                    zorder=0.18,
                )

        for i, m in enumerate(BAR_ORDER):
            val = main_res[m][res_idx]
            is_hero = m in HERO_METHODS
            if is_hero:
                fc, ec = HERO_BAR
            elif m == I:
                fc, ec = REF_BAR
            else:
                fc, ec = BASE_BAR
            bar = ax.barh(
                i,
                val,
                height=0.58,
                facecolor=fc,
                edgecolor=ec,
                linewidth=0.45,
                zorder=2.0,
            )[0]
            bar.set_gid(f"mlp_{pid}_{m.replace(' ', '_')}")
            bars.append(bar)

            lab = ax.annotate(
                fmt_1d(val, thousands=(res_idx == 0)),
                xy=(val, i),
                xytext=(2.5, 0.0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=6.8,
                fontweight="bold" if is_hero else "normal",
                color=HERO_INK if is_hero else INK,
                zorder=4.0,
            )
            bar_labels.append((lab, ax))

        objs.append(
            fig.text(
                (x0 + w_panel / 2.0) / W_PT,
                7.8 / H_PT,
                caption,
                fontsize=8.2,
                ha="center",
                va="center",
            )
        )

    leg_order = [T, R, G, S, D, H, I, K]
    handles = [Line2D([], [], **cstyle(m)) for m in leg_order]
    center_x = (LEFT_PT + (W_PT - RIGHT_PT)) / 2.0 / W_PT
    lg = fig.legend(
        handles,
        leg_order,
        ncol=4,
        loc="center",
        bbox_to_anchor=(center_x, 179.8 / H_PT),
        handlelength=2.25,
        handletextpad=0.45,
        columnspacing=1.55,
        labelspacing=0.38,
        borderaxespad=0.0,
        borderpad=0.0,
        fontsize=7.5,
    )
    objs.append(lg)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for lab, ax in bar_labels:
        box = lab.get_window_extent(renderer)
        assert ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1), lab.get_text()
        assert not any(box.overlaps(b) for b in boxes), lab.get_text()
        assert not any(box.overlaps(bar.get_window_extent(renderer)) for bar in bars), (
            lab.get_text()
        )
        boxes.append(box)
    assert len(boxes) == 16
    for obj in objs:
        rect = obj.get_window_extent(renderer)
        assert fig.bbox.contains(rect.x0, rect.y0) and fig.bbox.contains(rect.x1, rect.y1), str(obj)

    QA_DIR.mkdir(parents=True, exist_ok=True)
    if require_matplotlib_panel_alignment is not None:
        require_matplotlib_panel_alignment(
            fig,
            axes=[ax_a, ax_b, ax_c],
            exclude_axes=[ax_in],
            panel_ids=["a", "b", "c"],
            row_groups=[["a", "b", "c"]],
            exemptions=[
                {
                    "panels": ["a"],
                    "checks": ["panel-width"],
                    "reason": "Left Pareto panel (a) spans 5 dimensions with a zoomed inset and is intentionally wider than paired single-dimension bar panels (b)-(c).",
                },
                {
                    "panels": ["a", "b", "c"],
                    "checks": ["horizontal-gutter"],
                    "reason": "Gutter between (a) and (b) holds the shared method y-axis labels for paired bar panels (b)-(c), whereas (b) and (c) share one y-axis.",
                },
            ],
            json_out=QA_DIR / "Fig_MLP_Compression.alignment.json",
            overlay_svg=QA_DIR / "Fig_MLP_Compression.alignment.svg",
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
