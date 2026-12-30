#!/usr/bin/env python3
"""
Fig. 1: STP-RP blockwise projection and classification pipeline.
Double-column figure width: 181.35 mm (514.07 pt), height 61.5 mm.
Harmonized typography (8 pt caption hierarchy) and unified editorial palette.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "1797897600")
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    PathPatch,
    Polygon,
    Rectangle,
)
from matplotlib.path import Path as MPath

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "build"
QA_DIR = OUTPUT_DIR / "qa"
NAME = "Fig01_STP_Framework_Final"
W, H = 181.35, 61.5  # Double-column figure width = 181.35 mm (514.07 pt)
DX = (W - 180.0) / 2.0  # Center 180 mm artwork symmetrically inside 181.35 mm

mpl.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "stp-rp-fig01-v3",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "legend.frameon": False,
        "lines.solid_capstyle": "butt",
        "savefig.facecolor": "white",
    }
)

# Unified Paper Palette (Slate-Blue input + Hero Sage-Teal STP + Neutral Grey classifier)
PAL = {
    "ink": "#1E242B",
    "arrow": "#28313B",
    "in_edge": "#2B5B8C",
    "in_bus": "#35689B",
    "in_div": "#6F92B8",
    "in_fill": "#DCE8F5",
    "in_gap": "#F2F6FB",
    "blk_fills": ["#E6F0FA", "#D3E3F4", "#C0D6EE"],
    "stp_outer_bg": "#F4FAF8",
    "stp_outer_bd": "#14665C",
    "k_panel_bg": "#E4F1EE",
    "k_panel_bd": "#639991",
    "k_col_bd": "#0F4D46",
    "k_cells": ["#A7D4CC", "#8BC4BA", "#70B4A8", "#56A295"],
    "lane_bg": "#FFFFFF",
    "lane_bd": "#76A49D",
    "op_bg": "#ECF6F4",
    "op_bd": "#4C887F",
    "bus": "#256960",
    "out_fill": "#C8E3DE",
    "out_gap": "#EFF7F5",
    "out_div": "#5A9289",
    "cls_bg": "#F8F9FB",
    "cls_bd": "#333D49",
    "cls_div": "#C8D1DC",
    "mlp_wire": "#7D8CA1",
    "mlp_hid": "#DCE8F5",
    "mlp_out": "#B3CCE8",
    "gauss": "#C23B22",
    "train": "#14665C",
}


def build_figure() -> None:
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0), aspect="equal")
    ax.set_axis_off()

    def sx(x: float) -> float:
        return x + DX

    def text(
        x: float,
        y: float,
        s: str,
        size: float = 7.9,
        weight: str = "normal",
        align: str = "center",
        color: str = PAL["ink"],
    ):
        return ax.text(
            sx(x),
            y,
            s,
            fontsize=size,
            weight=weight,
            color=color,
            va="center",
            ha=align,
            linespacing=1.18,
            zorder=6,
        )

    def line(
        x: float,
        y: float,
        u: float,
        v: float,
        width: float = 0.56,
        color: str = PAL["ink"],
        ls: str = "-",
        z: int = 2,
    ) -> None:
        ax.plot([sx(x), sx(u)], [y, v], lw=width, color=color, ls=ls, zorder=z)

    def rect(
        x: float,
        y: float,
        w: float,
        h: float,
        lw: float = 0.52,
        edge: str = PAL["ink"],
        fill: str = "none",
        z: int = 1,
    ) -> None:
        ax.add_patch(
            Rectangle((sx(x), y), w, h, linewidth=lw, edgecolor=edge, facecolor=fill, zorder=z)
        )

    def pill(
        x: float,
        y: float,
        w: float,
        h: float,
        rad: float = 1.2,
        lw: float = 0.52,
        edge: str = PAL["op_bd"],
        fill: str = PAL["op_bg"],
        z: int = 3,
    ) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (sx(x), y),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={rad}",
                linewidth=lw,
                edgecolor=edge,
                facecolor=fill,
                zorder=z,
            )
        )

    def arrow(
        x: float,
        y: float,
        u: float,
        v: float,
        width: float = 0.65,
        color: str = PAL["arrow"],
        scale: float = 6.0,
        z: int = 4,
    ) -> None:
        ax.add_patch(
            FancyArrowPatch(
                (sx(x), y),
                (sx(u), v),
                arrowstyle="-|>",
                mutation_scale=scale,
                shrinkA=0,
                shrinkB=0,
                color=color,
                lw=width,
                zorder=z,
            )
        )

    def dot(
        x: float,
        y: float,
        rad: float = 0.68,
        fill: str = "white",
        edge: str = PAL["ink"],
        lw: float = 0.57,
        z: int = 5,
    ) -> None:
        ax.add_patch(Circle((sx(x), y), rad, facecolor=fill, edgecolor=edge, lw=lw, zorder=z))

    def grid(
        x: float,
        y: float,
        width: float,
        height: float,
        parts: list[int],
        ellipsis: bool = False,
        cell_fill: str = PAL["in_fill"],
        gap_fill: str = PAL["in_gap"],
        edge: str = PAL["in_edge"],
        div_color: str = PAL["in_div"],
        lw_outer: float = 0.70,
        z_base: int = 2,
    ) -> None:
        unit = width / sum(parts)
        cur = x
        for index, part in enumerate(parts):
            seg_w = part * unit
            is_gap = ellipsis and part == 2
            ax.add_patch(
                Rectangle(
                    (sx(cur), y),
                    seg_w,
                    height,
                    linewidth=0.0,
                    edgecolor="none",
                    facecolor=gap_fill if is_gap else cell_fill,
                    zorder=z_base,
                )
            )
            if is_gap:
                for off in (-0.82, 0.0, 0.82):
                    ax.add_patch(
                        Circle(
                            (sx(cur + unit + off), y + height / 2.0),
                            0.145,
                            color=PAL["ink"],
                            zorder=z_base + 2,
                        )
                    )
            cur += seg_w
            if index + 1 < len(parts):
                line(cur, y, cur, y + height, 0.42, color=div_color, z=z_base + 1)
        rect(x, y, width, height, lw_outer, edge=edge, fill="none", z=z_base + 1)

    def brace(x: float, y1: float, y2: float, color: str = PAL["in_edge"]) -> None:
        mid = (y1 + y2) / 2.0
        pts = [
            (sx(x), y1),
            (sx(x + 1.2), y1),
            (sx(x + 1.4), y1 + 0.6),
            (sx(x + 1.4), y1 + 1.8),
            (sx(x + 1.4), mid - 1.6),
            (sx(x + 1.4), mid - 0.5),
            (sx(x + 1.6), mid),
            (sx(x + 2.7), mid),
            (sx(x + 1.6), mid),
            (sx(x + 1.4), mid + 0.5),
            (sx(x + 1.4), mid + 1.6),
            (sx(x + 1.4), y2 - 1.8),
            (sx(x + 1.4), y2 - 0.6),
            (sx(x + 1.2), y2),
            (sx(x), y2),
        ]
        codes = [MPath.MOVETO, 4, 4, 4, 2, 4, 4, 4, 4, 4, 4, 2, 4, 4, 4]
        ax.add_patch(
            PathPatch(MPath(pts, codes), lw=0.64, edgecolor=color, facecolor="none", zorder=2)
        )

    y_bus = 37.6

    # Five Region Headings (8.5 pt bold, harmonized to 8 pt caption)
    for x, title in [
        (11.0, "Input Vector"),
        (33.5, "Contiguous\nPartition"),
        (83.5, "Shared STP Projection"),
        (132.5, "Concatenation"),
        (163.0, "Downstream\nClassifier"),
    ]:
        hdr_col = PAL["stp_outer_bd"] if x == 83.5 else PAL["ink"]
        text(
            x,
            {11.0: 28.4, 33.5: 13.0, 83.5: 5.2, 132.5: 28.4, 163.0: 5.2}[x],
            title,
            8.5,
            "bold",
            color=hdr_col,
        )

    # 1. Input Vector
    grid(0.8, y_bus - 1.85, 20.0, 3.7, [1, 1, 1, 2, 1, 1], ellipsis=True)
    text(10.8, 44.6, r"$\mathbfit{x}\in\mathbb{R}^{1\times br}$", 8.5)
    arrow(21.4, y_bus, 25.8, y_bus, color=PAL["in_edge"])

    # 2. Contiguous Partition
    for idx, (y_blk, tag) in enumerate([(22.9, "1"), (35.7, "2"), (48.5, "r")]):
        text(33.2, y_blk - 2.25, rf"$\mathbfit{{x}}^{{({tag})}}$", 8.4)
        grid(27.3, y_blk, 11.8, 3.8, [1, 1, 1, 1], cell_fill=PAL["blk_fills"][idx])
    for y_dot in (41.7, 42.6, 43.5):
        ax.add_patch(Circle((sx(33.2), y_dot), 0.17, color=PAL["ink"], zorder=3))
    brace(40.0, 22.9, 52.3, color=PAL["in_edge"])

    # 3. Shared STP Projection (Hero Module)
    rect(47.2, 9.6, 72.3, 49.4, 0.62, edge=PAL["stp_outer_bd"], fill=PAL["stp_outer_bg"], z=0)

    # (3a) Top Panel: Shared Projection Matrix K \in R^{r x s}
    rect(48.8, 11.0, 69.1, 16.0, 0.48, edge=PAL["k_panel_bd"], fill=PAL["k_panel_bg"], z=1)
    text(83.35, 13.2, "Shared Projection Matrix", 7.9)
    text(56.6, 19.6, r"$\mathbfit{K}\in\mathbb{R}^{r\times s}$", 8.45, color=PAL["k_col_bd"])

    centers = [63.8, 84.2, 106.4]
    pin_dx = 2.45
    tags = ["1", "2", "s"]
    for xx, tag in zip(centers, tags):
        kx = xx + pin_dx
        cell_h = 1.55
        for r_i in range(4):
            ax.add_patch(
                Rectangle(
                    (sx(kx - 1.5), 16.4 + r_i * cell_h),
                    3.0,
                    cell_h,
                    linewidth=0.0,
                    edgecolor="none",
                    facecolor=PAL["k_cells"][r_i],
                    zorder=2,
                )
            )
        for yy in (17.95, 19.5, 21.05):
            line(kx - 1.5, yy, kx + 1.5, yy, 0.38, color=PAL["k_col_bd"], z=3)
        rect(kx - 1.5, 16.4, 3.0, 6.2, 0.62, edge=PAL["k_col_bd"], fill="none", z=3)
        text(kx, 24.75, rf"$\mathbfit{{k}}_{{{tag}}}$", 8.0, color=PAL["k_col_bd"])
    text(97.6, 19.5, r"$\cdots$", 9.0)

    # (3b) Parallel Projection Lanes
    lane_hw = 8.6
    cap_y = 37.6
    cap_hw, cap_hh = 5.9, 2.25
    y_rail = 29.9
    rail_turn_x = 51.2
    in_pin_last = centers[2] - pin_dx

    line(42.7, y_bus, rail_turn_x, y_bus, width=0.64, color=PAL["in_bus"], z=3)
    line(rail_turn_x, y_bus, rail_turn_x, y_rail, width=0.64, color=PAL["in_bus"], z=3)
    line(rail_turn_x, y_rail, in_pin_last, y_rail, width=0.64, color=PAL["in_bus"], z=3)

    for idx, (xx, tag) in enumerate(zip(centers, tags)):
        in_x = xx - pin_dx
        kx = xx + pin_dx
        rect(
            xx - lane_hw,
            32.6,
            2 * lane_hw,
            19.4,
            0.50,
            edge=PAL["lane_bd"],
            fill=PAL["lane_bg"],
            z=1,
        )
        if idx < 2:
            ax.add_patch(Circle((sx(in_x), y_rail), 0.38, color=PAL["in_bus"], zorder=5))
        arrow(in_x, y_rail, in_x, cap_y - cap_hh - 0.15, width=0.62, color=PAL["in_bus"], scale=5.6)
        arrow(kx, 27.1, kx, cap_y - cap_hh - 0.15, width=0.62, color=PAL["stp_outer_bd"], scale=5.6)
        pill(
            xx - cap_hw,
            cap_y - cap_hh,
            2 * cap_hw,
            2 * cap_hh,
            rad=1.15,
            lw=0.54,
            edge=PAL["op_bd"],
            fill=PAL["op_bg"],
            z=3,
        )
        text(xx, cap_y, rf"$\mathbfit{{x}}\ltimes\mathbfit{{k}}_{{{tag}}}$", 8.15)
        arrow(xx, cap_y + cap_hh + 0.15, xx, 42.8, width=0.56, color=PAL["stp_outer_bd"], scale=5.4)
        grid(
            xx - 5.1,
            43.0,
            10.2,
            2.9,
            [1, 1, 1, 1],
            cell_fill=PAL["out_fill"],
            edge=PAL["stp_outer_bd"],
            div_color=PAL["out_div"],
            lw_outer=0.60,
            z_base=2,
        )
        text(xx, 49.1, rf"$\mathbfit{{z}}^{{({tag})}}$", 8.5, color=PAL["k_col_bd"])

    text(95.3, 42.3, r"$\cdots$", 7.8)
    text(84.5, 56.25, "Weighted Sum of Input Blocks", 7.9)

    collector_y = 53.35
    outlet_x = 117.3
    for xx in centers:
        line(xx, 52.0, xx, collector_y, 0.50, PAL["bus"])
    line(centers[0], collector_y, outlet_x, collector_y, 0.50, PAL["bus"])
    line(outlet_x, collector_y, outlet_x, y_bus, 0.50, PAL["bus"])
    line(outlet_x, y_bus, 119.5, y_bus, 0.50, PAL["bus"])
    arrow(119.6, y_bus, 123.8, y_bus, color=PAL["stp_outer_bd"])

    # 4. Concatenation
    grid(
        124.2,
        y_bus - 1.85,
        16.0,
        3.7,
        [1, 1, 2, 1, 1],
        ellipsis=True,
        cell_fill=PAL["out_fill"],
        gap_fill=PAL["out_gap"],
        edge=PAL["stp_outer_bd"],
        div_color=PAL["out_div"],
    )
    text(132.2, 44.6, r"$\mathbfit{z}\in\mathbb{R}^{1\times bs}$", 8.5)
    line(140.65, y_bus, 143.4, y_bus, 0.62, color=PAL["arrow"])

    # 5. Downstream Classifier
    labels = ("MLP", "Linear SVM")
    left, top, width, height = 147.1, 19.6, 32.2, 35.8
    mid = top + height / 2.0
    mlp_y, svm_y = top + height / 4.0, top + 3.0 * height / 4.0

    # Supervised gradient feedback path for STP-Trainable (from Classifier back to Shared Projection Matrix K)
    fb_x = 154.0
    fb_y = 16.0
    ax.plot(
        [sx(fb_x), sx(fb_x)], [top, fb_y], lw=0.72, color=PAL["train"], ls=(0, (3.2, 1.8)), zorder=4
    )
    ax.plot(
        [sx(fb_x), sx(120.2)],
        [fb_y, fb_y],
        lw=0.72,
        color=PAL["train"],
        ls=(0, (3.2, 1.8)),
        zorder=4,
    )
    arrow(120.4, fb_y, 118.0, fb_y, width=0.72, color=PAL["train"], scale=6.0, z=5)
    text(136.0, 10.6, "Supervised Update", 6.9, "bold", color=PAL["train"])
    text(136.0, 13.4, "(STP-Trainable)", 6.6, color=PAL["train"])

    line(143.4, mlp_y, 143.4, svm_y, 0.62, color=PAL["arrow"])
    rect(left, top, width, height, 0.58, edge=PAL["cls_bd"], fill=PAL["cls_bg"], z=1)
    line(left, mid, left + width, mid, 0.44, PAL["cls_div"], z=2)
    for yy, label in zip((mlp_y, svm_y), labels):
        arrow(143.4, yy, left - 0.1, yy, 0.59, color=PAL["arrow"])
        text(160.5, yy, label, 7.9, align="left")

    layers = [
        [(149.3, mlp_y - 1.1), (149.3, mlp_y + 1.7)],
        [(153.0, mlp_y - 2.6), (153.0, mlp_y + 0.2), (153.0, mlp_y + 3.0)],
        [(156.8, mlp_y + 0.2)],
    ]
    for a, b in zip(layers, layers[1:]):
        for x_n, y_n in a:
            for u_n, v_n in b:
                line(x_n, y_n, u_n, v_n, 0.38, PAL["mlp_wire"], z=2)
    layer_styles = [
        (PAL["out_fill"], PAL["stp_outer_bd"]),
        (PAL["mlp_hid"], PAL["in_edge"]),
        (PAL["mlp_out"], PAL["in_edge"]),
    ]
    for layer, (n_fill, n_edge) in zip(layers, layer_styles):
        for x_n, y_n in layer:
            dot(x_n, y_n, 0.59, fill=n_fill, edge=n_edge, lw=0.56)

    line(149.0, svm_y - 1.8, 157.7, svm_y + 1.6, 0.62, color=PAL["cls_bd"], z=3)
    for x_c, dy in [(150.0, 0.4), (152.0, 1.7), (153.7, 2.6)]:
        dot(x_c, svm_y + dy, 0.47, fill=PAL["in_fill"], edge=PAL["in_edge"], lw=0.52)
    for x_t, dy in [(152.8, -2.6), (155.5, -2.0), (156.6, -0.7)]:
        y_t = svm_y + dy
        ax.add_patch(
            Polygon(
                [(sx(x_t), y_t - 0.61), (sx(x_t - 0.56), y_t + 0.46), (sx(x_t + 0.56), y_t + 0.46)],
                closed=True,
                edgecolor=PAL["stp_outer_bd"],
                facecolor=PAL["out_fill"],
                lw=0.54,
                zorder=5,
            )
        )

    QA_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(QA_DIR / f"{NAME}.svg")
    fig.savefig(OUTPUT_DIR / f"{NAME}.pdf")
    fig.savefig(QA_DIR / f"{NAME}.png", dpi=600)
    plt.close(fig)
    print("Exported", OUTPUT_DIR / f"{NAME}.pdf")


if __name__ == "__main__":
    build_figure()
