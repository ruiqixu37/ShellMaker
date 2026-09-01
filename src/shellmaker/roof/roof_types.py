"""
Roof-type mesh generators.

Each generator takes a *sub-roof region* dict (polygon + ridge) and a set
of shared parameters (base elevation, pitch, overhang) and returns a
triangle mesh as a dict::

    {
        "vertices": [[x, y, z], ...],
        "faces":    [[i0, i1, i2], ...],   # 0-based indices
        "type":     str,                   # roof type name
    }

Supported types
---------------
* **flat**      – horizontal slab at a constant height above base.
* **gable**     – two sloped planes meeting at a central ridge.
* **hip**       – sloped on all sides; ridge is shorter than footprint.
* **pyramid**   – hip roof with ridge collapsed to a single apex point.
* **half-hip**  – hybrid: gable at the ridge with hipped lower ends.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..utils.geometry import polygon_centroid, ensure_ccw, shoelace_area


# ============================================================================
# Helper utilities
# ============================================================================

def _auto_overhang(half_width: float, seed=None) -> float:
    """Compute eave overhang proportional to the shorter roof span.

    The *base* value is ~8 % of *half_width*, clamped to [0.3 m, 1.5 m].
    The returned value is sampled uniformly from ``[base, 4 * base]`` to
    introduce natural variation between buildings/regions.
    """
    base = float(max(0.3, min(half_width * 0.08, 1.5)))
    rng = np.random.default_rng(seed)
    return float(rng.uniform(base, 4.0 * base))

def _oriented_bbox(poly: np.ndarray) -> Dict:
    """Compute the minimum-area oriented bounding box of a 2D polygon.

    Returns a dict with keys:
        center, half_length, half_width, angle (radians),
        axis_long (unit vector), axis_short (unit vector),
        corners (4x2 array).
    """
    from scipy.spatial import ConvexHull, QhullError

    pts = poly if poly.shape[0] > 2 else poly
    try:
        hull = ConvexHull(pts[:, :2])
        hull_pts = pts[hull.vertices]
    except QhullError:
        hull_pts = pts

    min_area = float("inf")
    best = None

    n = len(hull_pts)
    for i in range(n):
        edge = hull_pts[(i + 1) % n] - hull_pts[i]
        angle = math.atan2(edge[1], edge[0])
        cos_a = math.cos(-angle)
        sin_a = math.sin(-angle)
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        rotated = (hull_pts[:, :2] @ rot.T)
        min_xy = rotated.min(axis=0)
        max_xy = rotated.max(axis=0)
        area = (max_xy[0] - min_xy[0]) * (max_xy[1] - min_xy[1])
        if area < min_area:
            min_area = area
            best = {
                "angle": angle,
                "min_xy": min_xy,
                "max_xy": max_xy,
                "rot_inv": np.array([[math.cos(angle), -math.sin(angle)],
                                      [math.sin(angle),  math.cos(angle)]]),
            }

    if best is None:
        cx, cy = polygon_centroid(poly)
        return {
            "center": np.array([cx, cy]),
            "half_length": 1.0,
            "half_width": 1.0,
            "angle": 0.0,
            "axis_long": np.array([1.0, 0.0]),
            "axis_short": np.array([0.0, 1.0]),
            "corners": poly[:4] if len(poly) >= 4 else poly,
        }

    dims = best["max_xy"] - best["min_xy"]
    center_local = (best["min_xy"] + best["max_xy"]) / 2
    center_world = best["rot_inv"] @ center_local
    half_length = max(dims) / 2
    half_width = min(dims) / 2
    angle = best["angle"]
    if dims[0] < dims[1]:
        angle += math.pi / 2

    axis_long = np.array([math.cos(angle), math.sin(angle)])
    axis_short = np.array([-math.sin(angle), math.cos(angle)])

    corners = np.array([
        center_world + half_length * axis_long + half_width * axis_short,
        center_world - half_length * axis_long + half_width * axis_short,
        center_world - half_length * axis_long - half_width * axis_short,
        center_world + half_length * axis_long - half_width * axis_short,
    ])

    return {
        "center": center_world,
        "half_length": float(half_length),
        "half_width": float(half_width),
        "angle": float(angle),
        "axis_long": axis_long,
        "axis_short": axis_short,
        "corners": corners,
    }


def _fan_triangulate(n: int, offset: int = 0) -> List[List[int]]:
    """Fan-triangulate a convex polygon of *n* vertices starting at *offset*."""
    faces = []
    for i in range(1, n - 1):
        faces.append([offset, offset + i, offset + i + 1])
    return faces


def _ear_clip_triangulate(poly_2d: np.ndarray, offset: int = 0) -> List[List[int]]:
    """Simple ear-clipping triangulation for a (possibly concave) polygon.

    ``poly_2d`` is Nx2 (open, CCW).  Returns face triples referencing global
    vertex indices starting at ``offset``.
    """
    indices = list(range(len(poly_2d)))
    faces: List[List[int]] = []

    def _cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def _point_in_tri(p, a, b, c):
        d1 = _cross(a, b, p)
        d2 = _cross(b, c, p)
        d3 = _cross(c, a, p)
        has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
        has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
        return not (has_neg and has_pos)

    verts = poly_2d.tolist()
    max_iter = len(indices) * 3
    it = 0
    while len(indices) > 2 and it < max_iter:
        it += 1
        ear_found = False
        n = len(indices)
        for i in range(n):
            prev_i = indices[(i - 1) % n]
            curr_i = indices[i]
            next_i = indices[(i + 1) % n]
            a, b, c = verts[prev_i], verts[curr_i], verts[next_i]
            # Convex test
            if _cross(a, b, c) <= 0:
                continue
            # Ear test: no other vertex inside triangle
            is_ear = True
            for j in range(n):
                if j in (i, (i - 1) % n, (i + 1) % n):
                    continue
                if _point_in_tri(verts[indices[j]], a, b, c):
                    is_ear = False
                    break
            if is_ear:
                faces.append([offset + prev_i, offset + curr_i, offset + next_i])
                indices.pop(i)
                ear_found = True
                break
        if not ear_found:
            break

    return faces


def _prepare_region(
    region: Dict,
    base_z: float,
    pitch_angle: float,
    overhang: Optional[float],
) -> Dict:
    """Extract shared geometry from a roof region.

    Returns a dict with:
        poly, obb, center, hl, hw, ax_long, ax_short,
        ridge_height, eave_z, ridge_z, hl_o, hw_o,
        e0, e1, e2, e3 (eave corners with overhang).

    When *overhang* is ``None`` it is computed automatically from the
    region's half-width via :func:`_auto_overhang`.
    """
    poly = np.asarray(region["polygon"])
    if np.linalg.norm(poly[0] - poly[-1]) < 1e-8:
        poly = poly[:-1]

    obb = _oriented_bbox(poly)
    center = obb["center"]
    hl = obb["half_length"]
    hw = obb["half_width"]
    ax_long = obb["axis_long"]
    ax_short = obb["axis_short"]

    if overhang is None:
        overhang = _auto_overhang(hw)

    ridge_height = hw * math.tan(math.radians(pitch_angle))
    eave_z = base_z
    ridge_z = base_z + ridge_height

    hl_o = hl + overhang
    hw_o = hw + overhang

    e0 = center + hl_o * ax_long + hw_o * ax_short
    e1 = center - hl_o * ax_long + hw_o * ax_short
    e2 = center - hl_o * ax_long - hw_o * ax_short
    e3 = center + hl_o * ax_long - hw_o * ax_short

    return {
        "poly": poly, "obb": obb,
        "center": center, "hl": hl, "hw": hw,
        "ax_long": ax_long, "ax_short": ax_short,
        "ridge_height": ridge_height,
        "eave_z": eave_z, "ridge_z": ridge_z,
        "hl_o": hl_o, "hw_o": hw_o,
        "e0": e0, "e1": e1, "e2": e2, "e3": e3,
        "eave_poly_2d": np.array([e0, e1, e2, e3]),
    }


# ============================================================================
# Roof type generators
# ============================================================================

def generate_flat_roof(
    region: Dict,
    base_z: float,
    parapet_height: float = 0.3,
    overhang: Optional[float] = 0.0,
    **kwargs,
) -> Dict:
    """Flat roof: horizontal slab at *base_z + parapet_height*.

    Optionally extends the footprint by *overhang* in all directions.
    When *overhang* is ``None`` it is computed automatically.
    """
    poly = np.asarray(region["polygon"])
    # Remove closing duplicate if present
    if np.linalg.norm(poly[0] - poly[-1]) < 1e-8:
        poly = poly[:-1]

    if overhang is None:
        obb = _oriented_bbox(poly)
        overhang = _auto_overhang(obb["half_width"])

    if overhang > 0:
        from shapely.geometry import Polygon as SPoly
        buffered = SPoly(poly).buffer(overhang, join_style=2)
        poly = np.array(buffered.exterior.coords)[:-1]

    # Ensure CCW winding for the ear-clipper.
    poly = ensure_ccw(poly)

    n = len(poly)
    roof_z = base_z + parapet_height

    # Top-cap vertices (indices 0..n-1) at roof_z
    vertices = [[float(p[0]), float(p[1]), roof_z] for p in poly]
    # Bottom-ring vertices (indices n..2n-1) at base_z
    vertices += [[float(p[0]), float(p[1]), base_z] for p in poly]

    top_cap_faces = _ear_clip_triangulate(poly, offset=0)

    # Fallback: if ear-clip produced no faces, use fan triangulation.
    if not top_cap_faces and n >= 3:
        top_cap_faces = _fan_triangulate(n, offset=0)

    faces = list(top_cap_faces)

    # Bottom cap: same triangulation as top cap but with reversed winding
    # (CW viewed from below → normals point DOWN) using bottom-ring vertices.
    # This makes the flat roof a watertight closed volume.
    for tri in top_cap_faces:
        faces.append([tri[0] + n, tri[2] + n, tri[1] + n])

    # Side skirt: two triangles per perimeter edge connecting top ring to
    # bottom ring, closing the gap between the roof slab and the wall tops.
    for i in range(n):
        j = (i + 1) % n
        # top[i], top[j], bottom[j], bottom[i] form a quad
        # Winding gives outward-pointing normals for CCW polygon.
        faces.append([i, n + j, j])
        faces.append([i, n + i, n + j])

    return {"vertices": vertices, "faces": faces, "type": "flat",
            "_eave_poly_2d": poly.copy(),
            "_flat_roof_poly_2d": poly.copy()}


def generate_gable_roof(
    region: Dict,
    base_z: float,
    pitch_angle: float = 30.0,
    overhang: Optional[float] = 0.3,
) -> Dict:
    """Gable roof: two sloped planes meeting at a central ridge."""
    p = _prepare_region(region, base_z, pitch_angle, overhang)
    center, ax_long = p["center"], p["ax_long"]
    eave_z, ridge_z = p["eave_z"], p["ridge_z"]
    e0, e1, e2, e3 = p["e0"], p["e1"], p["e2"], p["e3"]

    r0 = center + p["hl_o"] * ax_long
    r1 = center - p["hl_o"] * ax_long

    vertices = [
        [float(e0[0]), float(e0[1]), eave_z],  # 0
        [float(e1[0]), float(e1[1]), eave_z],  # 1
        [float(e2[0]), float(e2[1]), eave_z],  # 2
        [float(e3[0]), float(e3[1]), eave_z],  # 3
        [float(r0[0]), float(r0[1]), ridge_z],  # 4
        [float(r1[0]), float(r1[1]), ridge_z],  # 5
    ]

    faces = [
        [0, 1, 5], [0, 5, 4],
        [3, 4, 5], [3, 5, 2],
        [1, 2, 5],
        [0, 4, 3],
    ]

    return {"vertices": vertices, "faces": faces, "type": "gable",
            "_eave_poly_2d": p["eave_poly_2d"],
            "_ridge": {"start": [float(r0[0]), float(r0[1])],
                       "end":   [float(r1[0]), float(r1[1])]}}


def generate_hip_roof(
    region: Dict,
    base_z: float,
    pitch_angle: float = 30.0,
    overhang: Optional[float] = 0.3,
    ridge_fraction: float = 0.5,
) -> Dict:
    """Hip roof: sloped on all four sides, ridge shorter than footprint."""
    p = _prepare_region(region, base_z, pitch_angle, overhang)
    center, ax_long = p["center"], p["ax_long"]
    eave_z, ridge_z = p["eave_z"], p["ridge_z"]
    e0, e1, e2, e3 = p["e0"], p["e1"], p["e2"], p["e3"]

    ridge_hl = p["hl"] * ridge_fraction
    r0 = center + ridge_hl * ax_long
    r1 = center - ridge_hl * ax_long

    vertices = [
        [float(e0[0]), float(e0[1]), eave_z],  # 0
        [float(e1[0]), float(e1[1]), eave_z],  # 1
        [float(e2[0]), float(e2[1]), eave_z],  # 2
        [float(e3[0]), float(e3[1]), eave_z],  # 3
        [float(r0[0]), float(r0[1]), ridge_z],  # 4
        [float(r1[0]), float(r1[1]), ridge_z],  # 5
    ]

    faces = [
        [0, 1, 5], [0, 5, 4],
        [3, 4, 5], [3, 5, 2],
        [0, 4, 3],
        [1, 2, 5],
    ]

    return {"vertices": vertices, "faces": faces, "type": "hip",
            "_eave_poly_2d": p["eave_poly_2d"],
            "_ridge": {"start": [float(r0[0]), float(r0[1])],
                       "end":   [float(r1[0]), float(r1[1])]}}


def generate_pyramid_roof(
    region: Dict,
    base_z: float,
    pitch_angle: float = 35.0,
    overhang: Optional[float] = 0.3,
) -> Dict:
    """Pyramid roof: all slopes meet at a single apex point."""
    p = _prepare_region(region, base_z, pitch_angle, overhang)
    eave_z = p["eave_z"]
    e0, e1, e2, e3 = p["e0"], p["e1"], p["e2"], p["e3"]

    # Apex height is based on the shorter dimension.
    min_half = min(p["hw"], p["hl"])
    apex_z = base_z + min_half * math.tan(math.radians(pitch_angle))

    vertices = [
        [float(e0[0]), float(e0[1]), eave_z],   # 0
        [float(e1[0]), float(e1[1]), eave_z],   # 1
        [float(e2[0]), float(e2[1]), eave_z],   # 2
        [float(e3[0]), float(e3[1]), eave_z],   # 3
        [float(p["center"][0]), float(p["center"][1]), apex_z],  # 4
    ]

    faces = [
        [0, 1, 4],
        [1, 2, 4],
        [2, 3, 4],
        [3, 0, 4],
    ]

    return {"vertices": vertices, "faces": faces, "type": "pyramid",
            "_eave_poly_2d": p["eave_poly_2d"]}


def generate_half_hip_roof(
    region: Dict,
    base_z: float,
    pitch_angle: float = 30.0,
    overhang: Optional[float] = 0.3,
    hip_fraction: float = 0.4,
) -> Dict:
    """Half-hip (jerkin-head / clipped gable) roof."""
    p = _prepare_region(region, base_z, pitch_angle, overhang)
    center, ax_long, ax_short = p["center"], p["ax_long"], p["ax_short"]
    eave_z, ridge_z = p["eave_z"], p["ridge_z"]
    e0, e1, e2, e3 = p["e0"], p["e1"], p["e2"], p["e3"]

    r0 = center + p["hl"] * ax_long
    r1 = center - p["hl"] * ax_long

    clip_z = eave_z + p["ridge_height"] * (1 - hip_fraction)
    clip_hw = p["hw"] * (1 - hip_fraction)

    c0_plus  = center + p["hl_o"] * ax_long + clip_hw * ax_short
    c0_minus = center + p["hl_o"] * ax_long - clip_hw * ax_short
    c1_plus  = center - p["hl_o"] * ax_long + clip_hw * ax_short
    c1_minus = center - p["hl_o"] * ax_long - clip_hw * ax_short

    vertices = [
        [float(e0[0]), float(e0[1]), eave_z],   # 0
        [float(e1[0]), float(e1[1]), eave_z],   # 1
        [float(e2[0]), float(e2[1]), eave_z],   # 2
        [float(e3[0]), float(e3[1]), eave_z],   # 3
        [float(r0[0]), float(r0[1]), ridge_z],   # 4
        [float(r1[0]), float(r1[1]), ridge_z],   # 5
        [float(c0_plus[0]),  float(c0_plus[1]),  clip_z],   # 6
        [float(c0_minus[0]), float(c0_minus[1]), clip_z],   # 7
        [float(c1_plus[0]),  float(c1_plus[1]),  clip_z],   # 8
        [float(c1_minus[0]), float(c1_minus[1]), clip_z],   # 9
    ]

    faces = [
        [0, 1, 8], [0, 8, 6], [6, 8, 5], [6, 5, 4],
        [3, 7, 9], [3, 9, 2], [7, 4, 5], [7, 5, 9],
        [0, 6, 7], [0, 7, 3],
        [1, 2, 9], [1, 9, 8],
        [6, 4, 7],
        [8, 9, 5],
    ]

    return {"vertices": vertices, "faces": faces, "type": "half-hip",
            "_eave_poly_2d": p["eave_poly_2d"]}


# ============================================================================
# Type registry
# ============================================================================

ROOF_GENERATORS = {
    "flat": generate_flat_roof,
    "gable": generate_gable_roof,
    "hip": generate_hip_roof,
    "pyramid": generate_pyramid_roof,
    "half-hip": generate_half_hip_roof,
}


def generate_roof_for_region(
    region: Dict,
    roof_type: str,
    base_z: float,
    **kwargs,
) -> Dict:
    """Dispatch to the appropriate roof-type generator.

    Raises ``ValueError`` for unknown roof types.
    """
    gen = ROOF_GENERATORS.get(roof_type)
    if gen is None:
        raise ValueError(
            f"Unknown roof type '{roof_type}'. "
            f"Available: {list(ROOF_GENERATORS.keys())}"
        )
    return gen(region, base_z, **kwargs)
