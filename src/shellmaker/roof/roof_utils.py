"""
Roof utility helpers — mesh merging, gap triangulation, type selection, and
whole-gable generation.

Extracted from ``generator.py`` to keep the ``RoofGenerator`` class focused
on high-level orchestration.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from ..utils.geometry import (
    ensure_ccw,
    polygon_to_region as _polygon_to_region,
    shoelace_area,
    is_simple_polygon as _is_simple_polygon,
)
from .roof_types import generate_roof_for_region, ROOF_GENERATORS


# ============================================================================
# Mesh merging
# ============================================================================

def _merge_meshes(meshes: List[Dict]) -> Dict:
    """Merge a list of triangle-mesh dicts into one combined mesh.

    Each input dict has ``"vertices"`` (list of [x,y,z]) and ``"faces"``
    (list of [i,j,k]).  Vertex indices are re-based so the combined mesh
    is self-consistent.

    An optional post-merge welding pass removes duplicate vertices that are
    within ``eps`` of each other (e.g. shared eave edges between adjacent
    sub-roofs).
    """
    if not meshes:
        return {"vertices": [], "faces": [], "type": "merged"}

    all_verts: List[List[float]] = []
    all_faces: List[List[int]] = []
    sub_roofs: List[Dict] = []

    offset = 0
    for m in meshes:
        verts = m["vertices"]
        faces = m["faces"]
        all_verts.extend(verts)
        for f in faces:
            all_faces.append([fi + offset for fi in f])
        sub_roofs.append({
            "type": m.get("type", "unknown"),
            "vertex_offset": offset,
            "vertex_count": len(verts),
            "face_count": len(faces),
        })
        offset += len(verts)

    merged = _weld_vertices(all_verts, all_faces)
    merged["type"] = "merged"
    merged["sub_roofs"] = sub_roofs
    # Propagate flat-roof polygon from a sub-mesh if present.
    for m in meshes:
        if "_flat_roof_poly_2d" in m:
            merged["_flat_roof_poly_2d"] = m["_flat_roof_poly_2d"]
            break
    return merged


def _weld_vertices(
    vertices: List[List[float]],
    faces: List[List[int]],
    eps: float = 1e-4,
) -> Dict:
    """Remove duplicate vertices and remap face indices."""
    if not vertices:
        return {"vertices": [], "faces": []}

    arr = np.array(vertices)

    # Round to eps grid for fast dedup
    quantised = np.round(arr / eps).astype(np.int64)
    _, unique_idx, inverse = np.unique(
        quantised, axis=0, return_index=True, return_inverse=True
    )

    new_verts = arr[unique_idx].tolist()
    remap = inverse.tolist()
    new_faces = [[remap[i] for i in f] for f in faces]

    # Remove degenerate faces
    new_faces = [f for f in new_faces if len(set(f)) == len(f)]

    return {"vertices": new_verts, "faces": new_faces}


# ============================================================================
# Robust 2D polygon triangulation
# ============================================================================

def _robust_triangulate_polygon_2d(
    coords: np.ndarray,
    offset: int = 0,
) -> List[List[int]]:
    """Robustly triangulate a 2D polygon, handling concave shapes.

    Tries ear-clipping first (fast path).  Falls back to Shapely Delaunay
    triangulation with centroid-in-polygon filtering if ear-clipping fails
    or produces too few faces.  Final fallback is fan triangulation.

    Parameters
    ----------
    coords : Nx2 open polygon vertices (will be ensured CCW).
    offset : global vertex index offset for the returned face indices.

    Returns
    -------
    List of ``[i, j, k]`` face triples with indices starting at *offset*.
    """
    from shapely.geometry import Polygon as SPoly
    from shapely.ops import triangulate as shapely_triangulate
    from .roof_types import _ear_clip_triangulate, _fan_triangulate

    coords = ensure_ccw(coords)
    n = len(coords)
    if n < 3:
        return []

    # Fast path: ear-clipping.
    faces = _ear_clip_triangulate(coords, offset=offset)
    expected = n - 2
    if len(faces) >= expected:
        return faces

    # Ear-clipping incomplete — fall back to Shapely Delaunay.
    sp = SPoly(coords)
    if not sp.is_valid:
        sp = sp.buffer(0)

    tris = shapely_triangulate(sp)
    all_faces: List[List[int]] = []
    vert_map: Dict = {}

    for tri in tris:
        if not sp.contains(tri.centroid):
            continue
        tri_coords = list(tri.exterior.coords)[:-1]
        face_indices: List[int] = []
        for cx, cy in tri_coords:
            key = (round(cx, 8), round(cy, 8))
            if key not in vert_map:
                dists = np.linalg.norm(coords - np.array([cx, cy]), axis=1)
                closest_idx = int(np.argmin(dists))
                if dists[closest_idx] < 1e-4:
                    vert_map[key] = offset + closest_idx
                else:
                    # Steiner point introduced by Delaunay — skip triangle.
                    face_indices = []
                    break
            face_indices.append(vert_map[key])
        if len(face_indices) == 3 and len(set(face_indices)) == 3:
            all_faces.append(face_indices)

    if all_faces:
        return all_faces

    # Final fallback: fan triangulation (wrong for concave, but not empty).
    return _fan_triangulate(n, offset=offset)


# ============================================================================
# Gap / soffit triangulation
# ============================================================================

def _triangulate_gap_at_z(gap_geom, z: float) -> List[Dict]:
    """Triangulate a Shapely (Multi)Polygon as flat faces at constant *z*.

    Returns a list of mesh dicts (one per polygon fragment), each with
    ``"vertices"`` and ``"faces"``.  Used to create soffit surfaces that
    bridge between a roof eave footprint and the actual wall outline.

    Supports polygons **with holes** (e.g. eave ring − wall polygon) via
    Shapely's ``triangulate`` or a constrained Delaunay fallback.
    """
    from shapely.geometry import Polygon as SPoly
    from shapely.ops import triangulate as shapely_triangulate
    from .roof_types import _ear_clip_triangulate, _fan_triangulate

    meshes: List[Dict] = []
    polys = []
    if gap_geom.geom_type == "MultiPolygon":
        polys = list(gap_geom.geoms)
    elif gap_geom.geom_type == "Polygon":
        polys = [gap_geom]
    else:
        return meshes

    for gp in polys:
        has_holes = len(list(gp.interiors)) > 0

        if not has_holes:
            # Simple polygon — fast ear-clip path
            coords = np.array(gp.exterior.coords)
            if np.linalg.norm(coords[0] - coords[-1]) < 1e-8:
                coords = coords[:-1]
            coords = ensure_ccw(coords)
            n = len(coords)
            if n < 3:
                continue
            verts = [[float(c[0]), float(c[1]), float(z)] for c in coords]
            faces = _ear_clip_triangulate(coords, offset=0)
            if not faces:
                faces = _fan_triangulate(n, offset=0)
            if verts and faces:
                meshes.append({"vertices": verts, "faces": faces, "type": "soffit"})
            continue

        # Polygon with holes — use Shapely Delaunay triangulation and
        # keep only triangles whose centroid lies inside the gap polygon.
        tris = shapely_triangulate(gp)
        all_verts: List[List[float]] = []
        all_faces: List[List[int]] = []
        vert_map: Dict = {}

        for tri in tris:
            if not gp.contains(tri.centroid):
                continue
            tri_coords = list(tri.exterior.coords)[:-1]
            face_indices = []
            for cx, cy in tri_coords:
                key = (round(cx, 8), round(cy, 8))
                if key not in vert_map:
                    vert_map[key] = len(all_verts)
                    all_verts.append([float(cx), float(cy), float(z)])
                face_indices.append(vert_map[key])
            if len(face_indices) == 3:
                all_faces.append(face_indices)

        if all_verts and all_faces:
            meshes.append({"vertices": all_verts, "faces": all_faces, "type": "soffit"})

    return meshes


# ============================================================================
# Roof-type selection heuristics
# ============================================================================

def _select_roof_type(
    poly: np.ndarray,
    preferred: Optional[str] = None,
    seed: Optional[int] = None,
) -> str:
    """Choose a roof type for a polygon (whole footprint *or* sub-region).

    Selection logic
    ---------------
    1. If *preferred* is given and is a valid type → use it.
    2. Otherwise auto-detect from the polygon's shape:
       - Nearly square (aspect ratio < 1.3) → ``"pyramid"``
       - Very elongated (aspect > 3.0) → ``"gable"``
       - Medium → ``"hip"``
       - Tiny area → ``"flat"``
    """
    if preferred and preferred in ROOF_GENERATORS:
        return preferred

    pts = np.asarray(poly)
    if np.linalg.norm(pts[0] - pts[-1]) < 1e-8:
        pts = pts[:-1]

    area = shoelace_area(pts)
    if area < 1.0:
        return "flat"

    from .roof_types import _oriented_bbox
    obb = _oriented_bbox(pts)
    aspect = obb["half_length"] / max(obb["half_width"], 1e-6)

    if aspect < 1.3:
        return "pyramid"
    elif aspect > 3.0:
        return "gable"
    else:
        return "hip"


# ============================================================================
# Whole-region gable roof for arbitrary (possibly concave) polygons
# ============================================================================

def _generate_whole_gable_roof(
    poly: np.ndarray,
    base_z: float,
    pitch_angle: float = 30.0,
    overhang: Optional[float] = 0.15,
) -> Dict:
    """Generate a gable roof for an *arbitrary* (possibly concave) polygon.

    When *overhang* is ``None`` it is computed automatically from the
    polygon's bounding-box half-width.

    Strategy
    --------
    1. Compute the OBB of the polygon to find the long axis (ridge direction).
    2. Project a ridge line along the long axis at ``base_z + ridge_height``.
    3. Split the polygon into two halves using the ridge line (via Shapely).
    4. For each half, build a sloped surface: boundary vertices at ``base_z``,
       ridge vertices lifted to ridge height.
    5. Triangulate each half and return the combined mesh.
    """
    from shapely.geometry import Polygon as SPoly, LineString, MultiPolygon
    from shapely.ops import split
    from .roof_types import _oriented_bbox, _ear_clip_triangulate, _auto_overhang

    pts = poly if np.linalg.norm(poly[0] - poly[-1]) > 1e-8 else poly[:-1]

    obb = _oriented_bbox(pts)
    center = obb["center"]
    hl = obb["half_length"]
    hw = obb["half_width"]
    ax_long = obb["axis_long"]
    ax_short = obb["axis_short"]

    if overhang is None:
        overhang = _auto_overhang(hw)

    ridge_height = hw * math.tan(math.radians(pitch_angle))
    ridge_z = base_z + ridge_height

    # Extend the ridge line well beyond the polygon.
    extend = (hl + hw) * 2

    # Build the splitting line (along the long axis through the centre).
    split_line = LineString([
        center + extend * ax_long,
        center - extend * ax_long,
    ])

    # Optionally buffer the polygon for overhang.
    sp = SPoly(pts)
    if not sp.is_valid:
        sp = sp.buffer(0)
    if overhang > 0:
        sp = sp.buffer(overhang, join_style=2)

    # Split the polygon along the ridge line.
    try:
        halves = split(sp, split_line)
        half_polys = list(halves.geoms)
    except Exception:
        half_polys = [sp]

    # If split failed, fall back to the OBB-based gable.
    if len(half_polys) < 2:
        region = _polygon_to_region(poly)
        return generate_roof_for_region(
            region, roof_type="gable", base_z=base_z,
            pitch_angle=pitch_angle, overhang=overhang,
        )

    all_verts: List[List[float]] = []
    all_faces: List[List[int]] = []
    offset = 0
    half_infos: List[tuple] = []  # (start_offset, n_vertices)

    for hp in half_polys:
        if isinstance(hp, MultiPolygon):
            geom_list = list(hp.geoms)
        else:
            geom_list = [hp]

        for geom in geom_list:
            coords = np.array(geom.exterior.coords)
            if np.linalg.norm(coords[0] - coords[-1]) < 1e-8:
                coords = coords[:-1]
            coords = ensure_ccw(coords)

            n = len(coords)
            verts_3d = []
            for cx, cy in coords:
                pt = np.array([cx, cy])
                dist_from_ridge = abs(np.dot(pt - center, ax_short))
                max_dist = hw + overhang if overhang > 0 else hw

                if max_dist > 1e-6:
                    frac = 1.0 - min(dist_from_ridge / max_dist, 1.0)
                else:
                    frac = 0.0
                z = base_z + frac * ridge_height
                verts_3d.append([float(cx), float(cy), float(z)])

            all_verts.extend(verts_3d)
            faces = _robust_triangulate_polygon_2d(coords, offset=offset)
            all_faces.extend(faces)
            half_infos.append((offset, n))
            offset += n

    # Add skirt faces (gable end walls + side closure).
    # For each half-polygon boundary edge where at least one vertex is
    # above base_z, add a quad connecting the 3D boundary to base_z.
    skirt_base = len(all_verts)
    for v in list(all_verts):
        all_verts.append([v[0], v[1], float(base_z)])

    eps_z = 1e-4
    for start, n in half_infos:
        for i in range(n):
            j = (i + 1) % n
            ui, uj = start + i, start + j
            # Skip edges where both endpoints are already at base_z.
            if (abs(all_verts[ui][2] - base_z) < eps_z and
                    abs(all_verts[uj][2] - base_z) < eps_z):
                continue
            bi = skirt_base + ui
            bj = skirt_base + uj
            all_faces.append([ui, bj, uj])
            all_faces.append([ui, bi, bj])

    # Eave footprint = the (possibly buffered) polygon boundary.
    eave_coords = np.array(sp.exterior.coords)
    if np.linalg.norm(eave_coords[0] - eave_coords[-1]) < 1e-8:
        eave_coords = eave_coords[:-1]

    return {"vertices": all_verts, "faces": all_faces, "type": "gable-whole",
            "_eave_poly_2d": eave_coords}
