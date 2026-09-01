"""
Shared 2-D polygon geometry utilities.

Canonical implementations of routines that were previously duplicated
across ``roof/generator.py``, ``roof/roof_types.py``, ``roof/skeleton.py``,
``roof/subdivision.py``, and ``shellmaker/loaders/holodeck.py``.

Every function operates on Nx2 ``numpy`` arrays and handles both
**closed** (first == last) and **open** polygon representations.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np


# ====================================================================
# Area
# ====================================================================

def shoelace_area(poly: np.ndarray, signed: bool = False) -> float:
    """Polygon area via the shoelace formula.

    Parameters
    ----------
    poly : Nx2 array, closed or open.
    signed : If *True* return the signed area (positive ⇒ CCW).
             If *False* (default) return the unsigned (absolute) area.
    """
    pts = _open(poly)
    x, y = pts[:, 0], pts[:, 1]
    sa = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return sa if signed else abs(sa)


# ====================================================================
# Winding order
# ====================================================================

def ensure_ccw(poly: np.ndarray) -> np.ndarray:
    """Return *poly* with vertices in counter-clockwise order.

    If the polygon is already CCW it is returned unchanged (same array).
    """
    if shoelace_area(poly, signed=True) < 0:
        return poly[::-1]
    return poly


# ====================================================================
# Convexity
# ====================================================================

def is_convex(poly: np.ndarray, tolerance: float = 0.02) -> bool:
    """Return *True* if *poly* is convex (or nearly so).

    Uses the area-ratio test:
    ``polygon_area / convex_hull_area >= 1 - tolerance``.
    """
    pts = _open(poly)
    if len(pts) < 3:
        return True
    try:
        from scipy.spatial import ConvexHull, QhullError
        hull = ConvexHull(pts)
        hull_area = hull.volume  # scipy 2-D: "volume" == area
    except ImportError:
        return True
    except QhullError:
        return True

    poly_area = shoelace_area(poly)
    if hull_area < 1e-12:
        return True
    return poly_area / hull_area >= (1.0 - tolerance)


def is_simple_polygon(
    poly: np.ndarray,
    area_ratio_threshold: float = 0.85,
) -> bool:
    """Decide whether *poly* is *simple* enough for whole-polygon roofing.

    A polygon is "simple" when its area is close to that of its convex
    hull, meaning it has no significant concavities.
    """
    pts = _open(poly)
    if len(pts) < 3:
        return True
    try:
        from scipy.spatial import ConvexHull, QhullError
        hull = ConvexHull(pts)
        hull_area = hull.volume
    except ImportError:
        return True
    except QhullError:
        return True

    poly_area = shoelace_area(poly)
    if hull_area < 1e-12:
        return True
    return poly_area / hull_area > area_ratio_threshold


# ====================================================================
# Centroid
# ====================================================================

def polygon_centroid(poly: np.ndarray) -> Tuple[float, float]:
    """Centroid of a simple polygon (Nx2 array, closed or open)."""
    x = poly[:, 0].copy()
    y = poly[:, 1].copy()
    # Close if needed
    if np.linalg.norm(poly[0] - poly[-1]) > 1e-8:
        x = np.append(x, x[0])
        y = np.append(y, y[0])
    n = len(x)
    area = 0.0
    cx = cy = 0.0
    for i in range(n - 1):
        cross = x[i] * y[i + 1] - x[i + 1] * y[i]
        area += cross
        cx += (x[i] + x[i + 1]) * cross
        cy += (y[i] + y[i + 1]) * cross
    area *= 0.5
    if abs(area) < 1e-12:
        return float(np.mean(poly[:, 0])), float(np.mean(poly[:, 1]))
    cx /= 6 * area
    cy /= 6 * area
    return float(cx), float(cy)


# ====================================================================
# Vertex simplification
# ====================================================================

def remove_collinear_vertices(
    poly: np.ndarray,
    angle_tolerance: float = 1e-3,
) -> np.ndarray:
    """Remove vertices that lie on a straight line between their neighbours.

    Unlike Douglas-Peucker this **never shifts** any vertex — it only drops
    redundant ones.  Ideal for rectilinear shapes.

    Parameters
    ----------
    poly : Nx2 array, optionally closed (first == last).
    angle_tolerance : maximum cross-product magnitude (relative to edge
        lengths) below which a vertex is considered collinear and removed.
    """
    closed = np.linalg.norm(poly[0] - poly[-1]) < 1e-8
    pts = poly[:-1] if closed else poly
    n = len(pts)
    if n <= 3:
        return poly

    keep = np.ones(n, dtype=bool)
    for i in range(n):
        prev_idx = (i - 1) % n
        next_idx = (i + 1) % n
        a = pts[i] - pts[prev_idx]
        b = pts[next_idx] - pts[i]
        cross = abs(a[0] * b[1] - a[1] * b[0])
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        if norm < 1e-12 or cross / norm < angle_tolerance:
            keep[i] = False

    result = pts[keep]
    if len(result) < 3:
        return poly
    if closed:
        result = np.vstack([result, result[0]])
    return result


# ====================================================================
# Edge helpers
# ====================================================================

def polygon_edges(
    poly: np.ndarray,
) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Return the list of edge segments as ``((x1,y1), (x2,y2))``."""
    edges: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    n = len(poly)
    for i in range(n - 1):
        edges.append((tuple(poly[i]), tuple(poly[i + 1])))
    return edges


# ====================================================================
# Region-dict helpers
# ====================================================================

def polygon_to_region(poly: np.ndarray) -> Dict:
    """Wrap a bare polygon into a region dict expected by roof-type generators.

    Returns a dict with ``polygon``, ``ridge``, ``boundary_edge``,
    ``centroid``, and ``area`` keys.
    """
    pts = _open(poly)
    poly_closed = np.vstack([pts, pts[0]]) if np.linalg.norm(pts[0] - pts[-1]) > 1e-8 else pts
    area = shoelace_area(pts)
    cx, cy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
    return {
        "polygon": poly_closed,
        "ridge": None,
        "boundary_edge": None,
        "centroid": (cx, cy),
        "area": area,
    }


# ====================================================================
# Internal
# ====================================================================

def _open(poly: np.ndarray) -> np.ndarray:
    """Return the *open* form of *poly* (remove closing duplicate vertex)."""
    if len(poly) > 1 and np.linalg.norm(poly[0] - poly[-1]) < 1e-8:
        return poly[:-1]
    return poly
