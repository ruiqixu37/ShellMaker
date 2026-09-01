"""
Polygon subdivision for per-region roof generation.

Decomposes complex (concave) floor-plan polygons into near-convex
sub-regions suitable for independent roof generation.  Two strategies are
provided:

1. **Skeleton-face decomposition** — uses the straight-skeleton cycle
   polygons directly.  Each skeleton face is already a convex (or
   near-convex) region tied to a boundary edge.

2. **Greedy convex merging** — after skeleton decomposition, adjacent
   faces are greedily merged as long as the union remains convex.  This
   reduces the number of sub-roofs and produces cleaner junctions.

The output is a list of sub-region dicts compatible with
``roof_types.generate_roof_for_region``.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from shapely.geometry import Polygon as ShapelyPolygon, MultiPolygon
from shapely.geometry import box as _shapely_box
from shapely.errors import GEOSException
from shapely.ops import unary_union

from ..utils.geometry import (
    ensure_ccw as _ensure_ccw,
    is_convex as _is_convex,
    polygon_edges as _polygon_edges,
    polygon_to_region as _poly_to_region,
    remove_collinear_vertices as _remove_collinear_vertices,
    shoelace_area as _shoelace_area,
)
from .skeleton import _compute_straight_skeleton


# ====================================================================
# Convexity helpers
# ====================================================================

# _is_convex is imported from ..utils.geometry


# _polygon_area is now _shoelace_area imported from ..utils.geometry


# ====================================================================
# Adjacency detection
# ====================================================================

def _shared_edge_length(a: ShapelyPolygon, b: ShapelyPolygon) -> float:
    """Return the length of the shared boundary between two Shapely polygons.

    A positive value means the polygons share a non-trivial edge.
    """
    try:
        shared = a.intersection(b)
        if shared.is_empty:
            return 0.0
        # The intersection of two adjacent polygons (sharing an edge) is
        # usually a LineString or MultiLineString.
        if shared.geom_type in ("LineString", "MultiLineString"):
            return shared.length
        if shared.geom_type == "GeometryCollection":
            return sum(g.length for g in shared.geoms
                       if g.geom_type in ("LineString", "MultiLineString"))
        return 0.0
    except GEOSException:
        return 0.0


def _build_adjacency(
    shapely_polys: List[ShapelyPolygon],
    min_edge_length: float = 0.01,
) -> Dict[int, List[int]]:
    """Build an adjacency dict: index → list of neighbour indices.

    Two polygons are adjacent if they share a boundary edge longer than
    *min_edge_length*.
    """
    n = len(shapely_polys)
    adj: Dict[int, List[int]] = {i: [] for i in range(n)}

    # Buffering polygons slightly for robust touching detection.
    for i in range(n):
        for j in range(i + 1, n):
            length = _shared_edge_length(
                shapely_polys[i].buffer(1e-6),
                shapely_polys[j].buffer(1e-6),
            )
            if length > min_edge_length:
                adj[i].append(j)
                adj[j].append(i)
    return adj


# ====================================================================
# Greedy convex merging
# ====================================================================

def _try_merge(
    a: ShapelyPolygon,
    b: ShapelyPolygon,
    convexity_tolerance: float = 0.02,
) -> Optional[ShapelyPolygon]:
    """Attempt to merge *a* and *b*.  Returns the merged polygon only if the
    result is convex (within *convexity_tolerance*).  Returns *None* otherwise.
    """
    merged = unary_union([a, b])
    if isinstance(merged, MultiPolygon):
        return None  # not contiguous
    if not merged.is_valid or merged.is_empty:
        return None

    coords = np.array(merged.exterior.coords)
    if _is_convex(coords, tolerance=convexity_tolerance):
        return merged
    return None


def _greedy_merge(
    shapely_polys: List[ShapelyPolygon],
    adjacency: Dict[int, List[int]],
    convexity_tolerance: float = 0.02,
) -> List[ShapelyPolygon]:
    """Greedily merge adjacent polygons while preserving convexity.

    At each step the pair with the *longest shared edge* is tried first.
    If the union is convex, they are merged into one polygon and the
    adjacency is updated.  Repeat until no more merges are possible.

    Returns
    -------
    List of merged Shapely polygons (fewer or equal to the input count).
    """
    # Working copies — mutable.
    polys = list(shapely_polys)
    alive = set(range(len(polys)))

    # Build a set of candidate pairs ranked by shared edge length.
    changed = True
    while changed:
        changed = False
        best_pair = None
        best_len = 0.0

        for i in sorted(alive):
            for j in adjacency.get(i, []):
                if j not in alive or j <= i:
                    continue
                sl = _shared_edge_length(polys[i], polys[j])
                if sl > best_len:
                    best_len = sl
                    best_pair = (i, j)

        if best_pair is None:
            break

        i, j = best_pair
        merged = _try_merge(polys[i], polys[j], convexity_tolerance)
        if merged is None:
            # Remove this pair from future consideration by removing j from
            # i's adjacency (and vice-versa) so we don't re-test.
            if j in adjacency.get(i, []):
                adjacency[i].remove(j)
            if i in adjacency.get(j, []):
                adjacency[j].remove(i)
            continue

        # Replace i with the merged polygon, retire j.
        polys[i] = merged
        alive.discard(j)

        # Update adjacency: i inherits j's neighbours.
        for nb in adjacency.get(j, []):
            if nb == i or nb not in alive:
                continue
            if nb not in adjacency[i]:
                adjacency[i].append(nb)
            # Replace j→nb with i→nb in nb's list.
            if j in adjacency.get(nb, []):
                adjacency[nb].remove(j)
            if i not in adjacency.get(nb, []):
                adjacency[nb].append(i)
        adjacency.pop(j, None)

        changed = True

    return [polys[i] for i in sorted(alive)]


# ====================================================================
# Public API
# ====================================================================

def subdivide_polygon(
    poly: np.ndarray,
    merge_convex: bool = True,
    convexity_tolerance: float = 0.02,
    tolerance: float = 1e-5,
    min_area: float = 0.5,
) -> List[Dict]:
    """Subdivide a floor-plan polygon into near-convex sub-regions.

    Parameters
    ----------
    poly : Nx2 array (closed, CCW).
        The floor-plan outline to decompose.
    merge_convex : bool
        If True, greedily merge adjacent skeleton faces that can be unioned
        without breaking convexity.  This reduces the number of sub-roofs.
    convexity_tolerance : float
        Area-ratio tolerance for the convexity test (0 = strict, 0.05 = lenient).
    tolerance : float
        Numerical tolerance for the straight-skeleton algorithm.
    min_area : float
        Sub-regions smaller than this (in m²) are absorbed into their
        largest neighbour rather than getting their own roof.

    Returns
    -------
    List of region dicts::

        {
            "polygon": np.ndarray,   # Nx2 closed polygon (sub-region boundary)
            "ridge": dict | None,
            "boundary_edge": tuple | None,
            "centroid": (x, y),
            "area": float,
        }
    """
    # ----- Step 1: straight-skeleton face decomposition --------------------
    nodes, ridges, face_polygons = _compute_straight_skeleton(
        poly, tolerance=tolerance,
    )

    if not face_polygons:
        # Fallback: return the whole polygon as one region.
        return [_poly_to_region(poly)]

    # Build Shapely polygons for each face.
    shapely_faces: List[ShapelyPolygon] = []
    for fp in face_polygons:
        coords = fp["polygon"]
        try:
            sp = ShapelyPolygon(coords)
            if not sp.is_valid:
                sp = sp.buffer(0)
            shapely_faces.append(sp)
        except (ValueError, GEOSException):
            shapely_faces.append(ShapelyPolygon())  # degenerate

    # ----- Step 2 (optional): greedy convex merge --------------------------
    if merge_convex and len(shapely_faces) > 1:
        adjacency = _build_adjacency(shapely_faces)
        merged_polys = _greedy_merge(
            shapely_faces, adjacency, convexity_tolerance,
        )
    else:
        merged_polys = shapely_faces

    # ----- Step 3: filter tiny regions → absorb into neighbours ------------
    final_polys: List[ShapelyPolygon] = []
    tiny: List[ShapelyPolygon] = []
    for sp in merged_polys:
        if sp.is_empty or sp.area < 1e-10:
            continue
        if sp.area < min_area:
            tiny.append(sp)
        else:
            final_polys.append(sp)

    # Absorb tiny polygons into the neighbour they share the longest edge with.
    for t in tiny:
        best_idx = None
        best_len = 0.0
        for idx, fp in enumerate(final_polys):
            sl = _shared_edge_length(t, fp.buffer(1e-6))
            if sl > best_len:
                best_len = sl
                best_idx = idx
        if best_idx is not None:
            merged = unary_union([final_polys[best_idx], t])
            if not isinstance(merged, MultiPolygon):
                final_polys[best_idx] = merged

    if not final_polys:
        return [_poly_to_region(poly)]

    # ----- Step 4: convert back to region dicts ----------------------------
    from shapely.geometry import LineString, Point

    boundary_edges = _polygon_edges(poly)
    regions: List[Dict] = []

    for sp in final_polys:
        coords = np.array(sp.exterior.coords)
        coords = _remove_collinear_vertices(coords)
        coords = _ensure_ccw(coords)

        pts = coords if np.linalg.norm(coords[0] - coords[-1]) > 1e-8 else coords[:-1]
        cx = float(np.mean(pts[:, 0]))
        cy = float(np.mean(pts[:, 1]))
        area = float(sp.area)

        # Closest ridge
        best_ridge = None
        best_dist = float("inf")
        for r in ridges:
            seg = LineString([r["start"], r["end"]])
            d = seg.distance(Point(cx, cy))
            if d < best_dist:
                best_dist = d
                best_ridge = r

        # Closest boundary edge
        best_edge = None
        best_edge_dist = float("inf")
        for e in boundary_edges:
            seg = LineString(e)
            d = seg.distance(Point(cx, cy))
            if d < best_edge_dist:
                best_edge_dist = d
                best_edge = e

        regions.append({
            "polygon": coords,
            "ridge": best_ridge,
            "boundary_edge": best_edge,
            "centroid": (cx, cy),
            "area": area,
        })

    return regions


# ====================================================================
# Internal helpers
# ====================================================================

# _poly_to_region is imported from ..utils.geometry as polygon_to_region


# _polygon_edges is imported from ..utils.geometry


# ====================================================================
# Greedy axis-aligned rectangle decomposition
# ====================================================================

def subdivide_polygon_by_rectangles(
    poly: np.ndarray,
    min_area: float = 0.5,
    max_depth: int = 8,
) -> List[Dict]:
    """Decompose a floor-plan polygon into axis-aligned rectangular sub-regions.

    Greedy strategy: repeatedly finds the largest axis-aligned rectangle
    inscribed in the remaining area and recurses on the leftover.

    Parameters
    ----------
    poly : Nx2 array (closed, CCW).
    min_area : Sub-regions below this area (m²) are added as-is without
               further subdivision.
    max_depth : Maximum recursion depth.

    Returns
    -------
    List of region dicts with keys 'polygon', 'ridge', 'boundary_edge',
    'centroid', 'area'.
    """
    pts = poly[:-1] if np.linalg.norm(poly[0] - poly[-1]) < 1e-8 else poly
    try:
        sp = ShapelyPolygon(pts)
        if not sp.is_valid:
            sp = sp.buffer(0)
        if sp.is_empty or sp.area < 1e-10:
            return [_poly_to_region(poly)]
    except (ValueError, GEOSException):
        return [_poly_to_region(poly)]

    shapely_pieces: List[ShapelyPolygon] = []
    _recurse_rect(sp, shapely_pieces, min_area, max_depth, depth=0)

    if not shapely_pieces:
        return [_poly_to_region(poly)]

    regions: List[Dict] = []
    for piece in shapely_pieces:
        if not piece.is_valid:
            piece = piece.buffer(0)
        if piece.is_empty or piece.area < 1e-10:
            continue
        try:
            regions.append(_rect_shapely_to_region(piece))
        except (ValueError, GEOSException):
            continue

    return regions if regions else [_poly_to_region(poly)]


def _recurse_rect(
    sp: ShapelyPolygon,
    results: List[ShapelyPolygon],
    min_area: float,
    max_depth: int,
    depth: int,
) -> None:
    """Recursive worker for subdivide_polygon_by_rectangles."""
    if depth >= max_depth or sp.area < min_area:
        results.append(sp)
        return

    best_box = _find_largest_aabb(sp)
    if best_box is None:
        results.append(sp)
        return

    results.append(best_box)

    try:
        remainder = sp.difference(best_box)
    except GEOSException:
        return

    if remainder.is_empty:
        return

    pieces = list(remainder.geoms) if isinstance(remainder, MultiPolygon) else [remainder]
    tiny = 0.1 * min_area
    for piece in pieces:
        if not piece.is_valid:
            piece = piece.buffer(0)
        if piece.is_empty or piece.area < tiny:
            continue
        _recurse_rect(piece, results, min_area, max_depth, depth + 1)


def _find_largest_aabb(sp: ShapelyPolygon) -> Optional[ShapelyPolygon]:
    """Find the largest axis-aligned rectangle inscribed in *sp*.

    Candidates are formed from all pairs of unique vertex x-coordinates and
    y-coordinates.  Each candidate is verified with ``sp.contains()``.

    Returns the best Shapely box polygon, or None if none found.
    """
    coords = list(sp.exterior.coords[:-1])
    xs = sorted({round(p[0], 8) for p in coords})
    ys = sorted({round(p[1], 8) for p in coords})

    if len(xs) < 2 or len(ys) < 2:
        return None

    best_area = 0.0
    best_box: Optional[ShapelyPolygon] = None

    nx, ny = len(xs), len(ys)
    for i in range(nx - 1):
        for j in range(i + 1, nx):
            w = xs[j] - xs[i]
            for k in range(ny - 1):
                for l in range(k + 1, ny):
                    h = ys[l] - ys[k]
                    if w * h <= best_area:
                        continue
                    candidate = _shapely_box(xs[i], ys[k], xs[j], ys[l])
                    if sp.contains(candidate):
                        best_area = w * h
                        best_box = candidate

    return best_box


def _rect_shapely_to_region(sp: ShapelyPolygon) -> Dict:
    """Convert a Shapely polygon to a roof region dict."""
    coords = np.array(sp.exterior.coords)
    coords = _remove_collinear_vertices(coords)
    coords = _ensure_ccw(coords)

    pts = coords[:-1] if np.linalg.norm(coords[0] - coords[-1]) < 1e-8 else coords
    cx = float(np.mean(pts[:, 0]))
    cy = float(np.mean(pts[:, 1]))

    return {
        "polygon": coords,
        "ridge": None,
        "boundary_edge": None,
        "centroid": (cx, cy),
        "area": float(sp.area),
    }
