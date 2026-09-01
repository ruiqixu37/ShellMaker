"""
Visualize straight-skeleton decomposition and sub-roof regions.

Produces a multi-panel figure saved to disk showing:
  1. The floor-plan outline with the straight skeleton overlay.
  2. The sub-roof regions colour-coded with ridge lines.
  3. (Optional) Per-region labels with roof-type and area.

Usage (standalone)::

    python visualization_utils/visualize_skeleton.py \\
        -i data/floor_plan/rectangular/floor_plan_0.png \\
        -o results/debug/skeleton_debug.png \\
        --cell_size 2.0

Or call from Python::

    from visualization_utils.visualize_skeleton import visualize_skeleton
    visualize_skeleton(occupancy_grid, cell_size=2.0, save_path="debug.png")
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Dict, List, Optional

import numpy as np

# Allow running from the repo root (shellmaker package lives under src/)
_PARENT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (_PARENT, os.path.join(_PARENT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

_REGION_CMAP = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#fabed4",
    "#469990", "#dcbeff", "#9A6324", "#fffac8", "#800000",
    "#aaffc3", "#808000", "#ffd8b1", "#000075", "#a9a9a9",
]


def _colour(idx: int) -> str:
    return _REGION_CMAP[idx % len(_REGION_CMAP)]


# ---------------------------------------------------------------------------
# Main visualisation function
# ---------------------------------------------------------------------------

def visualize_skeleton(
    occupancy_grid: np.ndarray,
    cell_size: float = 1.0,
    save_path: Optional[str] = None,
    show: bool = False,
    dpi: int = 150,
    simplify_tolerance: Optional[float] = None,
    title: Optional[str] = None,
) -> Optional[str]:
    """Visualize skeleton decomposition and save/show the figure.

    Parameters
    ----------
    occupancy_grid : 2-D binary array (1 = occupied).
    cell_size : metres per grid cell.
    save_path : If given, save the figure to this path (png/pdf/svg).
    show : If True, call ``plt.show()`` (blocks).
    dpi : Resolution of saved figure.
    simplify_tolerance : Passed to ``compute_skeleton_and_regions``.
    title : Optional super-title.

    Returns
    -------
    The path the figure was saved to, or None.
    """
    import matplotlib
    if not show:
        matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPoly
    from matplotlib.collections import PatchCollection

    from shellmaker.roof.skeleton import compute_skeleton_and_regions

    # ---- Compute skeleton -------------------------------------------------
    skeleton_data = compute_skeleton_and_regions(
        occupancy_grid,
        cell_size=cell_size,
        simplify_tolerance=simplify_tolerance,
    )

    # ---- Create figure ----------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(16, 8), dpi=dpi)
    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold")

    # Axis limits from the grid
    rows, cols = occupancy_grid.shape
    x_max = cols * cell_size
    y_max = rows * cell_size
    pad = cell_size
    for ax in axes:
        ax.set_xlim(-pad, x_max + pad)
        ax.set_ylim(-pad, y_max + pad)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.15)

    # =====================================================================
    # Panel 1: Skeleton overlay on floor-plan outline
    # =====================================================================
    ax1 = axes[0]
    ax1.set_title("Straight Skeleton", fontsize=12)

    # Draw occupancy grid as light background
    ax1.imshow(
        occupancy_grid,
        extent=[0, x_max, y_max, 0],
        cmap="Greys",
        alpha=0.15,
        interpolation="nearest",
    )

    for poly_data in skeleton_data:
        outline = poly_data["outline"]
        nodes = poly_data["skeleton_nodes"]
        ridges = poly_data["ridges"]

        # Floor-plan outline
        ax1.plot(
            outline[:, 0], outline[:, 1],
            "k-", linewidth=2.0, label="Outline",
        )

        # Skeleton ridges
        for r in ridges:
            sx, sy = r["start"]
            ex, ey = r["end"]
            ax1.plot(
                [sx, ex], [sy, ey],
                "r-", linewidth=1.5, alpha=0.85,
            )

        # Skeleton nodes
        for n in nodes:
            px, py = n["point"]
            h = n["height"]
            is_skel = n.get("is_skeleton", h > 1e-6)
            if is_skel:
                ax1.plot(px, py, "ro", markersize=5, zorder=5)
                ax1.annotate(
                    f"{h:.1f}",
                    (px, py),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize=6,
                    color="red",
                )
            else:
                ax1.plot(px, py, "k.", markersize=3, zorder=4)

    # =====================================================================
    # Panel 2: Sub-roof regions colour-coded
    # =====================================================================
    ax2 = axes[1]
    ax2.set_title("Sub-Roof Regions", fontsize=12)

    ax2.imshow(
        occupancy_grid,
        extent=[0, x_max, y_max, 0],
        cmap="Greys",
        alpha=0.10,
        interpolation="nearest",
    )

    region_idx = 0
    for poly_data in skeleton_data:
        outline = poly_data["outline"]
        regions = poly_data["regions"]
        ridges = poly_data["ridges"]

        # Outline
        ax2.plot(outline[:, 0], outline[:, 1], "k-", linewidth=1.5)

        # Colour each region
        for region in regions:
            rpoly = np.asarray(region["polygon"])
            colour = _colour(region_idx)

            patch = MplPoly(
                rpoly, closed=True,
                facecolor=colour, edgecolor="k",
                alpha=0.35, linewidth=0.8,
            )
            ax2.add_patch(patch)

            # Label with index and area
            cx, cy = region["centroid"]
            area = region.get("area", 0)
            ax2.annotate(
                f"R{region_idx}\n{area:.1f}m²",
                (cx, cy),
                ha="center", va="center",
                fontsize=7, fontweight="bold",
                color="black",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7),
            )
            region_idx += 1

        # Ridge lines on top
        for r in ridges:
            sx, sy = r["start"]
            ex, ey = r["end"]
            ax2.plot(
                [sx, ex], [sy, ey],
                "r-", linewidth=2.0, alpha=0.9,
            )

    # ---- Legend / info ----------------------------------------------------
    info_lines = [
        f"Grid: {occupancy_grid.shape[0]}×{occupancy_grid.shape[1]}",
        f"Cell: {cell_size}m",
        f"Polygons: {len(skeleton_data)}",
        f"Regions: {region_idx}",
    ]
    fig.text(
        0.02, 0.02,
        "  |  ".join(info_lines),
        fontsize=8, color="grey",
        transform=fig.transFigure,
    )

    plt.tight_layout()

    # ---- Save / show ------------------------------------------------------
    saved_path = None
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        saved_path = save_path
        print(f"Skeleton debug figure saved to: {save_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Visualize straight-skeleton decomposition of a floor plan"
    )
    parser.add_argument(
        "-i", "--input", required=True,
        help="Path to PNG occupancy-grid image",
    )
    parser.add_argument(
        "-o", "--output", default="results/debug/skeleton_debug.png",
        help="Output image path (png/pdf/svg)",
    )
    parser.add_argument("--cell_size", type=float, default=2.0)
    parser.add_argument("--threshold", type=int, default=128)
    parser.add_argument("--invert", action="store_true")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--show", action="store_true", help="Show interactive window")
    parser.add_argument("--title", default=None)
    args = parser.parse_args()

    from PIL import Image

    img = Image.open(args.input).convert("L")
    arr = np.array(img)
    grid = (arr > args.threshold).astype(np.int32)
    if args.invert:
        grid = 1 - grid

    visualize_skeleton(
        grid,
        cell_size=args.cell_size,
        save_path=args.output,
        show=args.show,
        dpi=args.dpi,
        title=args.title or os.path.basename(args.input),
    )


if __name__ == "__main__":
    main()
