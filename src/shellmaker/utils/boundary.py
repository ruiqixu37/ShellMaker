"""
2-D boundary extraction from 3-D meshes.

Projects mesh vertices onto the local XY plane and computes a tight
silhouette-envelope boundary polygon.  Used by the assembly step to
create shape-conforming wall cutters instead of axis-aligned rectangular
boxes.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def compute_mesh_boundary_2d(
    mesh,  # trimesh.Trimesh
    *,
    margin: float = 0.01,
    n_bins: int = 64,
) -> Optional["shapely.geometry.Polygon"]:
    """Project mesh vertices onto XY and return a 2D silhouette boundary.

    Uses a binned silhouette envelope instead of a convex hull so that
    concave features (arches, curves) are preserved in the cutting
    polygon.  For each vertical bin along X the maximum and minimum Y
    coordinates are found; the upper edge (left-to-right) and lower edge
    (right-to-left) are concatenated to form the outline polygon.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Mesh in local space (X = width, Y = height, Z = depth/face
        direction).  All vertices are projected by dropping the Z
        coordinate.
    margin : float
        Buffer distance (metres) to expand the polygon outward.  Ensures
        a clean boolean cut that fully envelopes the part.
    n_bins : int
        Number of bins along the X axis for the silhouette envelope.

    Returns
    -------
    shapely.geometry.Polygon or None
        The 2D boundary polygon in the mesh's local XY frame, normalised
        so its lower-left corner sits at the origin.  Returns ``None``
        if the boundary could not be computed (degenerate mesh, < 3
        unique vertices, etc.).
    """
    from shapely.affinity import translate
    from shapely.geometry import Polygon
    from shapely.validation import make_valid

    verts = np.asarray(mesh.vertices)
    if len(verts) < 3:
        logger.warning("Mesh has fewer than 3 vertices; cannot compute boundary")
        return None

    # Project onto XY (drop Z).
    points_2d = verts[:, :2]

    x_min, x_max = float(points_2d[:, 0].min()), float(points_2d[:, 0].max())
    x_span = x_max - x_min
    if x_span < 1e-9:
        logger.warning("Mesh has near-zero X extent; falling back to rectangular cut")
        return None

    try:
        # For sparse meshes the binned approach produces degenerate
        # polygons; fall back to convex hull when vertex count is low.
        if len(verts) < n_bins * 2:
            from shapely.geometry import MultiPoint

            unique = np.unique(np.round(points_2d, decimals=6), axis=0)
            if len(unique) < 3:
                logger.warning("Fewer than 3 unique XY projections; falling back to rectangular cut")
                return None
            hull = MultiPoint(unique).convex_hull
            if hull.is_empty or not isinstance(hull, Polygon):
                return None
            if margin > 0:
                hull = hull.buffer(margin, join_style="mitre")
            if not hull.is_valid:
                hull = make_valid(hull)
            if not isinstance(hull, Polygon):
                return None
            minx, miny, _, _ = hull.bounds
            return translate(hull, xoff=-minx, yoff=-miny)

        # Bin vertices along X and find max/min Y per bin (vectorized).
        bin_width = x_span / n_bins
        bin_indices = np.clip(
            ((points_2d[:, 0] - x_min) / bin_width).astype(int),
            0, n_bins - 1,
        )

        upper = np.full(n_bins, -np.inf)
        lower = np.full(n_bins, np.inf)
        np.maximum.at(upper, bin_indices, points_2d[:, 1])
        np.minimum.at(lower, bin_indices, points_2d[:, 1])

        # Keep only bins that received at least one vertex.
        valid = np.isfinite(upper)
        if valid.sum() < 2:
            logger.warning("Fewer than 2 populated bins; falling back to rectangular cut")
            return None

        x_centers = x_min + (np.arange(n_bins) + 0.5) * bin_width
        x_v = x_centers[valid]
        upper_v = upper[valid]
        lower_v = lower[valid]

        # Upper edge left→right, then lower edge right→left.
        coords = (
            list(zip(x_v, upper_v))
            + list(zip(x_v[::-1], lower_v[::-1]))
        )
        silhouette = Polygon(coords)

        if silhouette.is_empty or not silhouette.is_valid:
            silhouette = make_valid(silhouette)
        if not isinstance(silhouette, Polygon) or silhouette.is_empty:
            logger.warning("Silhouette envelope degenerated; falling back to rectangular cut")
            return None

        # Simplify to reduce coordinate count while preserving shape.
        silhouette = silhouette.simplify(
            tolerance=margin * 0.5, preserve_topology=True,
        )

        # Apply margin buffer for a clean cut.
        if margin > 0:
            silhouette = silhouette.buffer(margin, join_style="mitre")

        # Ensure validity after buffer.
        if not silhouette.is_valid:
            silhouette = make_valid(silhouette)
        if not isinstance(silhouette, Polygon):
            return None

        # Normalise origin: translate so min corner is at (0, 0).
        minx, miny, _, _ = silhouette.bounds
        silhouette = translate(silhouette, xoff=-minx, yoff=-miny)

        return silhouette

    except Exception:
        logger.warning("Failed to compute mesh boundary", exc_info=True)
        return None


def is_body_rectangular(
    mesh,  # trimesh.Trimesh
    tolerance: float = 0.95,
) -> bool:
    """Check whether the mesh's main body projects to a rectangle in XY.

    Computes the silhouette-envelope area of the XY-projected vertices
    and compares it to the area of the axis-aligned bounding rectangle.
    A ratio >= *tolerance* means the body is "rectangular enough" to use
    a fast rectangular cut.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Body-only mesh (ornaments already trimmed).
    tolerance : float
        Minimum silhouette-area / bbox-area ratio to qualify as
        rectangular.  Default 0.95 (95 %).

    Returns
    -------
    bool
    """
    verts = np.asarray(mesh.vertices)
    if len(verts) < 3:
        return True  # degenerate → rectangular cut is fine

    points_2d = verts[:, :2]

    x_min, x_max = float(points_2d[:, 0].min()), float(points_2d[:, 0].max())
    y_min, y_max = float(points_2d[:, 1].min()), float(points_2d[:, 1].max())
    x_span = x_max - x_min
    y_span = y_max - y_min
    bbox_area = x_span * y_span
    if bbox_area < 1e-12:
        return True

    try:
        # Compute silhouette area via binned envelope.
        n_bins = 32  # fewer bins are sufficient for a rectangularity check

        # For sparse meshes (simple boxes, procedural placeholders) the
        # binned approach is unreliable — assume rectangular.
        if len(verts) < n_bins * 2:
            return True

        bin_width = x_span / n_bins
        bin_indices = np.clip(
            ((points_2d[:, 0] - x_min) / bin_width).astype(int),
            0, n_bins - 1,
        )

        upper = np.full(n_bins, -np.inf)
        lower = np.full(n_bins, np.inf)
        np.maximum.at(upper, bin_indices, points_2d[:, 1])
        np.minimum.at(lower, bin_indices, points_2d[:, 1])

        valid = np.isfinite(upper)
        if valid.sum() < 2:
            return True

        # Approximate silhouette area as sum of per-bin rectangles.
        silhouette_area = float(np.sum((upper[valid] - lower[valid])) * bin_width)

        ratio = silhouette_area / bbox_area
        logger.debug("Rectangularity ratio: %.3f (threshold %.2f)", ratio, tolerance)
        return ratio >= tolerance

    except Exception:
        logger.debug("Rectangularity check failed; assuming rectangular", exc_info=True)
        return True
