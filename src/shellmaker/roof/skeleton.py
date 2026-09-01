"""
Straight-skeleton computation and sub-roof region extraction.

This module works with 2D polygons that describe the floor-plan outline.
It:
1.  Extracts the outer boundary polygon(s) from a binary occupancy grid.
2.  Computes the *straight skeleton* of each polygon using
    **ladybug-geometry-polyskel**, a pure-Python implementation of the
    Felkel & Obdržálek straight-skeleton algorithm built on top of
    ``ladybug-geometry``.
3.  Partitions the polygon into *sub-roof regions* — one per skeleton face
    (cycle polygon).  Each region is a convex (or near-convex) support area
    tied to a specific skeleton edge (the ridge line for that sub-roof).

Requires ``ladybug-geometry-polyskel`` to be installed::

    pip install -U ladybug-geometry-polyskel

Coordinate convention
---------------------
*  The occupancy grid lives in *row, column* space.
*  World XY:  ``x = col * cell_size``, ``y = row * cell_size``.
*  Z is vertical (height).  The roof sits on top of the building at
   ``z = wall_height``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ..utils.geometry import (
    ensure_ccw as _ensure_ccw,
    is_convex as _is_convex,
    remove_collinear_vertices as _remove_collinear_vertices,
    shoelace_area as _shoelace_area,
    polygon_edges as _polygon_edges,
)
from .roof_types import _ear_clip_triangulate

# ---------------------------------------------------------------------------
# Polygon extraction helpers
# ---------------------------------------------------------------------------

def _occupancy_to_polygons(
    grid: np.ndarray,
    cell_size: float,
) -> List[np.ndarray]:
    """Extract ordered boundary polygon(s) from a binary occupancy grid.

    Returns a list of Nx2 float arrays, each row being an (x, y) vertex in
    world coordinates.  Holes are ignored — we only return exterior contours.

    Uses Shapely's ``unary_union`` of per-cell boxes so that the output
    polygons are **exactly axis-aligned** with sharp 90° corners — no
    diagonal bevelling artefacts like ``skimage.measure.find_contours``.
    """
    from shapely.geometry import box as shapely_box
    from shapely.ops import unary_union

    rows, cols = grid.shape
    occupied = np.argwhere(grid > 0)  # (N, 2) array of (row, col)

    if len(occupied) == 0:
        return []

    # Build one axis-aligned box per occupied cell and union them.
    boxes = []
    for r, c in occupied:
        x0 = c * cell_size
        y0 = r * cell_size
        boxes.append(shapely_box(x0, y0, x0 + cell_size, y0 + cell_size))

    merged = unary_union(boxes)

    # unary_union may return a Polygon or a MultiPolygon
    from shapely.geometry import MultiPolygon
    if isinstance(merged, MultiPolygon):
        geoms = list(merged.geoms)
    else:
        geoms = [merged]

    polygons: List[np.ndarray] = []
    for geom in geoms:
        coords = np.array(geom.exterior.coords)  # already closed
        polygons.append(coords)

    return polygons


# _remove_collinear_vertices is imported from ..utils.geometry


# _ensure_ccw is imported from ..utils.geometry


# ---------------------------------------------------------------------------
# Straight skeleton via ladybug-geometry-polyskel
# ---------------------------------------------------------------------------

def _np_to_polygon2d(poly: np.ndarray):
    """Convert an Nx2 numpy polygon to a ``ladybug_geometry.Polygon2D``.

    The input may or may not have a closing duplicate vertex.  The returned
    ``Polygon2D`` never has one (ladybug-geometry stores open loops).
    """
    from ladybug_geometry.geometry2d.polygon import Polygon2D

    # Drop closing vertex if present
    pts = poly if np.linalg.norm(poly[0] - poly[-1]) > 1e-8 else poly[:-1]
    return Polygon2D.from_array(pts.tolist())


def _compute_straight_skeleton(
    poly: np.ndarray,
    tolerance: float = 1e-5,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Compute the straight skeleton using ``ladybug-geometry-polyskel``.

    Returns
    -------
    nodes : list of dict
        Skeleton vertex dicts::

            {
                "point": (x, y),
                "height": float,       # distance from boundary
                "sinks": [(x, y), …],
                "is_skeleton": bool,   # True for interior skeleton vertices
            }

    ridges : list of dict
        Skeleton edge (ridge) dicts::

            {
                "start": (x, y),
                "end":   (x, y),
                "height_start": float,
                "height_end":   float,
            }

    face_polygons : list of dict
        One dict per skeleton face (cycle polygon).  Each corresponds to a
        sub-roof support region::

            {
                "polygon": np.ndarray,   # Nx2 closed polygon
                "centroid": (x, y),
                "area": float,
            }
    """
    from ladybug_geometry_polyskel.polyskel import skeleton_as_subtree_list
    from ladybug_geometry_polyskel.polygraph import skeleton_as_cycle_polygons
    from shapely.geometry import Polygon as ShapelyPoly, Point as ShapelyPoint

    lg_poly = _np_to_polygon2d(poly)

    # ---- Subtree list → nodes + ridges ------------------------------------
    subtrees = skeleton_as_subtree_list(lg_poly, tolerance=tolerance)

    nodes: List[Dict] = []
    ridges: List[Dict] = []

    # Each Subtree has .source (Point2D), .height (float), .sinks ([Point2D])
    # Build a lookup from (x, y) → height so we can annotate ridge endpoints.
    height_map: Dict[Tuple[float, float], float] = {}
    for st in subtrees:
        src = (float(st.source.x), float(st.source.y))
        height_map[src] = float(st.height)

    for st in subtrees:
        src = (float(st.source.x), float(st.source.y))
        sink_pts = [(float(s.x), float(s.y)) for s in st.sinks]
        nodes.append({
            "point": src,
            "height": float(st.height),
            "sinks": sink_pts,
            "is_skeleton": float(st.height) > 1e-12,
        })
        for sp in sink_pts:
            ridges.append({
                "start": src,
                "end": sp,
                "height_start": float(st.height),
                "height_end": height_map.get(sp, 0.0),
            })

    # Deduplicate ridges (each edge appears once from each direction)
    seen: set = set()
    unique_ridges: List[Dict] = []
    for r in ridges:
        key = tuple(sorted([r["start"], r["end"]]))
        if key not in seen:
            seen.add(key)
            unique_ridges.append(r)
    ridges = unique_ridges

    # ---- Cycle polygons → face polygons -----------------------------------
    cycle_polys = skeleton_as_cycle_polygons(lg_poly, tolerance=tolerance)

    # Build a Shapely polygon of the boundary to compute distance-from-edge
    # heights for face polygon centroids.
    shapely_boundary = ShapelyPoly(poly)
    if not shapely_boundary.is_valid:
        shapely_boundary = shapely_boundary.buffer(0)

    face_polygons: List[Dict] = []
    for cp in cycle_polys:
        # cp is a ladybug-geometry Polygon2D
        verts = [(float(v.x), float(v.y)) for v in cp.vertices]
        face_arr = np.array(verts + [verts[0]])  # close the polygon

        cx = float(np.mean([v[0] for v in verts]))
        cy = float(np.mean([v[1] for v in verts]))

        area = _shoelace_area(face_arr)

        face_polygons.append({
            "polygon": face_arr,
            "centroid": (cx, cy),
            "area": area,
        })

    return nodes, ridges, face_polygons


# ---------------------------------------------------------------------------
# Sub-roof region partitioning
# ---------------------------------------------------------------------------

def _partition_into_subroof_regions(
    poly: np.ndarray,
    nodes: List[Dict],
    ridges: List[Dict],
    cell_size: float,
    face_polygons: List[Dict],
) -> List[Dict]:
    """Partition the floor-plan polygon into sub-roof support regions.

    Uses *face_polygons* (cycle polygons from the straight skeleton)
    directly — each skeleton face is already the correct support region.

    Returns a list of region dicts::

        {
            "polygon": np.ndarray,       # Nx2 support-region boundary
            "ridge": {                    # the ridge segment for this region
                "start": (x,y),
                "end": (x,y),
                "height_start": float,
                "height_end": float,
            } | None,
            "boundary_edge": ((x1,y1),(x2,y2)),  # floor-plan edge this region abuts
            "centroid": (x, y),
            "area": float,
        }
    """
    from shapely.geometry import LineString, Point

    boundary_edges = _polygon_edges(poly)

    regions: List[Dict] = []
    for fp in face_polygons:
        cx, cy = fp["centroid"]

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
            "polygon": np.asarray(fp["polygon"]),
            "ridge": best_ridge,
            "boundary_edge": best_edge,
            "centroid": (cx, cy),
            "area": fp["area"],
        })
    return regions


# _polygon_edges is imported from ..utils.geometry


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _save_debug_polygons(
    raw_polys: List[np.ndarray],
    simplified_polys: List[np.ndarray],
    occupancy_grid: np.ndarray,
    cell_size: float,
    debug_dir: str,
) -> None:
    """Save raw and simplified polygons to *debug_dir* for inspection.

    Outputs:
    - ``raw_polys.json``          — raw contour vertices (list of lists)
    - ``simplified_polys.json``   — simplified & CCW-reordered vertices
    - ``debug_polys.png``         — overlay plot of both on the occupancy grid
    """
    import json
    import os

    os.makedirs(debug_dir, exist_ok=True)

    # ---- JSON dumps -------------------------------------------------------
    def _poly_to_list(p: np.ndarray) -> List[List[float]]:
        return [[float(x), float(y)] for x, y in p]

    raw_path = os.path.join(debug_dir, "raw_polys.json")
    with open(raw_path, "w") as f:
        json.dump(
            {"cell_size": cell_size,
             "grid_shape": list(occupancy_grid.shape),
             "polygons": [_poly_to_list(p) for p in raw_polys]},
            f, indent=2,
        )
    print(f"  [skeleton debug] raw polygons saved → {raw_path}  "
          f"({len(raw_polys)} contour(s))")

    simp_path = os.path.join(debug_dir, "simplified_polys.json")
    with open(simp_path, "w") as f:
        json.dump(
            {"cell_size": cell_size,
             "grid_shape": list(occupancy_grid.shape),
             "polygons": [_poly_to_list(p) for p in simplified_polys]},
            f, indent=2,
        )
    print(f"  [skeleton debug] simplified polygons saved → {simp_path}  "
          f"({len(simplified_polys)} polygon(s))")

    # ---- Matplotlib visualisation -----------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows, cols = occupancy_grid.shape
        x_max = cols * cell_size
        y_max = rows * cell_size

        fig, axes = plt.subplots(1, 3, figsize=(21, 7), dpi=120)

        # Panel 0 — occupancy grid
        ax0 = axes[0]
        ax0.set_title("Occupancy Grid", fontsize=11)
        ax0.imshow(
            occupancy_grid,
            origin="upper",
            extent=[0, x_max, y_max, 0],
            cmap="gray_r",
            alpha=0.4,
        )
        ax0.set_aspect("equal")

        # Panel 1 — raw polygons
        ax1 = axes[1]
        ax1.set_title(f"Raw Polygons ({len(raw_polys)})", fontsize=11)
        ax1.imshow(
            occupancy_grid,
            origin="upper",
            extent=[0, x_max, y_max, 0],
            cmap="gray_r",
            alpha=0.2,
        )
        for i, rp in enumerate(raw_polys):
            ax1.plot(rp[:, 0], rp[:, 1], "-", linewidth=1.2,
                     label=f"raw {i} ({len(rp)} pts)")
        ax1.legend(fontsize=7)
        ax1.set_aspect("equal")

        # Panel 2 — simplified polygons
        ax2 = axes[2]
        ax2.set_title(f"Simplified Polygons ({len(simplified_polys)})",
                      fontsize=11)
        ax2.imshow(
            occupancy_grid,
            origin="upper",
            extent=[0, x_max, y_max, 0],
            cmap="gray_r",
            alpha=0.2,
        )
        for i, sp in enumerate(simplified_polys):
            ax2.plot(sp[:, 0], sp[:, 1], "o-", linewidth=1.8, markersize=4,
                     label=f"simp {i} ({len(sp)} pts)")
            # Annotate vertex indices
            for vi, (vx, vy) in enumerate(sp):
                ax2.annotate(str(vi), (vx, vy), fontsize=5,
                             color="red", ha="center", va="bottom")
        ax2.legend(fontsize=7)
        ax2.set_aspect("equal")

        for ax in axes:
            pad = cell_size
            ax.set_xlim(-pad, x_max + pad)
            ax.set_ylim(y_max + pad, -pad)  # match image orientation
            ax.grid(True, alpha=0.15)

        fig.tight_layout()
        fig_path = os.path.join(debug_dir, "debug_polys.png")
        fig.savefig(fig_path)
        plt.close(fig)
        print(f"  [skeleton debug] overlay figure saved → {fig_path}")
    except (OSError, ValueError) as e:
        print(f"  [skeleton debug] figure generation failed: {e}")


def extract_floor_polygons(
    occupancy_grid: np.ndarray,
    cell_size: float = 1.0,
    simplify_tolerance: float | None = None,
    debug_dir: str | None = None,
) -> List[np.ndarray]:
    """Extract simplified floor-plan polygons *without* computing the skeleton.

    Performs steps 1–3 of the roof pipeline (contour extraction, Douglas-Peucker
    simplification, CCW reordering) and returns the resulting polygons.  This is
    useful when the caller needs the outlines first to decide whether the full
    skeleton computation is necessary.

    Parameters
    ----------
    occupancy_grid : 2-D binary array (1 = occupied).
    cell_size : metres per grid cell.
    simplify_tolerance : (unused, kept for API compatibility).
    debug_dir : If given, save intermediate polygon debug artefacts.

    Returns
    -------
    List of Nx2 numpy arrays (closed, CCW polygons in world coordinates).
    """
    raw_polys = _occupancy_to_polygons(occupancy_grid, cell_size)

    simplified: List[np.ndarray] = []
    for raw in raw_polys:
        poly = _remove_collinear_vertices(raw)
        poly = _ensure_ccw(poly)
        simplified.append(poly)

    if debug_dir is not None:
        _save_debug_polygons(
            raw_polys, simplified, occupancy_grid, cell_size, debug_dir,
        )

    return simplified


import logging as _logging

_skel_logger = _logging.getLogger(__name__)


def _triangulate_cycle(
    verts_2d: List[Tuple[float, float]],
    global_indices: List[int],
) -> List[List[int]]:
    """Triangulate a skeleton cycle polygon using global vertex indices.

    Uses fan triangulation for convex polygons (fast, exact) and
    ear-clipping for non-convex ones.  Falls back to fan if ear-clipping
    produces no faces (degenerate polygon).
    """
    n = len(verts_2d)
    if n < 3:
        return []

    poly_2d = np.array(verts_2d)

    # Ensure CCW winding for ear-clipping correctness.
    area_signed = 0.0
    for i in range(n):
        j = (i + 1) % n
        area_signed += verts_2d[i][0] * verts_2d[j][1]
        area_signed -= verts_2d[j][0] * verts_2d[i][1]

    if area_signed < 0:
        verts_2d = list(reversed(verts_2d))
        global_indices = list(reversed(global_indices))
        poly_2d = poly_2d[::-1]

    if _is_convex(poly_2d):
        # Fast path: fan triangulation.
        faces = []
        for i in range(1, n - 1):
            faces.append([global_indices[0], global_indices[i], global_indices[i + 1]])
        return faces

    # Slow path: ear-clipping on 2D projection.
    local_faces = _ear_clip_triangulate(poly_2d, offset=0)

    if not local_faces:
        _skel_logger.warning(
            "Ear-clipping failed for a %d-vertex cycle polygon; "
            "falling back to fan triangulation",
            n,
        )
        faces = []
        for i in range(1, n - 1):
            faces.append([global_indices[0], global_indices[i], global_indices[i + 1]])
        return faces

    # Remap local indices (0..n-1) to global indices.
    faces = []
    for lf in local_faces:
        faces.append([global_indices[lf[0]], global_indices[lf[1]], global_indices[lf[2]]])
    return faces


def skeleton_to_roof_mesh(
    poly: np.ndarray,
    base_z: float = 3.0,
    pitch_angle: float = 30.0,
    overhang: Optional[float] = 0.15,
    tolerance: float = 1e-5,
) -> Dict:
    """Generate a hip-like roof mesh by lifting skeleton vertices by height.

    Instead of partitioning the polygon into sub-roof regions and generating
    independent roof forms for each, this function uses the straight-skeleton
    *height field* directly: every skeleton vertex is at a distance *h* from
    the nearest boundary edge, and is lifted to ``base_z + h * tan(pitch)``.
    Boundary vertices remain at ``base_z``.

    The result is a single, coherent hip-style roof mesh that works for
    **any** polygon shape — rectangles produce a classic four-sided hip,
    L-shapes produce a natural valley hip, etc.

    Parameters
    ----------
    poly : Nx2 boundary polygon (closed, CCW).
    base_z : Z elevation of the eave line.
    pitch_angle : Roof pitch in degrees.
    overhang : Eave overhang in metres (polygon is buffered outward).
        ``None`` = compute automatically from the polygon's bounding width.
    tolerance : Numerical tolerance for the skeleton algorithm.

    Returns
    -------
    Mesh dict with ``"vertices"``, ``"faces"``, ``"type"`` keys.
    """
    import math as _math
    from ladybug_geometry_polyskel.polyskel import skeleton_as_subtree_list
    from ladybug_geometry_polyskel.polygraph import skeleton_as_cycle_polygons
    from shapely.geometry import Polygon as SPoly, Point as SPoint

    # ---- resolve auto overhang from polygon OBB half-width ----------------
    if overhang is None:
        from .roof_types import _oriented_bbox, _auto_overhang
        pts_tmp = poly if np.linalg.norm(poly[0] - poly[-1]) > 1e-8 else poly[:-1]
        overhang = _auto_overhang(_oriented_bbox(pts_tmp)["half_width"])

    # ---- prepare working polygon (with optional overhang buffer) ----------
    work_poly = poly.copy()
    if overhang > 0:
        pts = poly if np.linalg.norm(poly[0] - poly[-1]) > 1e-8 else poly[:-1]
        sp = SPoly(pts)
        if not sp.is_valid:
            sp = sp.buffer(0)
        buffered = sp.buffer(overhang, join_style=2)  # mitre join
        coords = np.array(buffered.exterior.coords)
        work_poly = _ensure_ccw(coords)

    lg_poly = _np_to_polygon2d(work_poly)

    # ---- build height map from skeleton subtrees --------------------------
    # NOTE: The skeleton library can produce incorrect heights at nodes
    # near concave corners (the reported height may exceed the actual
    # distance to the nearest boundary edge).  Vertex heights are now
    # computed via boundary_ring.distance() instead (see below).
    # The subtree call is still required because ladybug-geometry-polyskel
    # uses it to initialise internal state for skeleton_as_cycle_polygons().
    subtrees = skeleton_as_subtree_list(lg_poly, tolerance=tolerance)

    # Also build a Shapely boundary ring for robust distance queries when
    # the exact key lookup misses (floating-point jitter between the
    # subtree API and the cycle-polygon API).
    work_pts = work_poly if np.linalg.norm(work_poly[0] - work_poly[-1]) > 1e-8 else work_poly[:-1]
    boundary_ring = SPoly(work_pts).exterior

    # ---- get cycle polygons (one per skeleton face) -----------------------
    cycle_polys = skeleton_as_cycle_polygons(lg_poly, tolerance=tolerance)

    tan_pitch = _math.tan(_math.radians(pitch_angle))

    # ---- Global vertex pool: one unique 3-D vertex per 2-D position ------
    _POOL_EPS = 1e-6
    vertex_pool: Dict[Tuple[int, int], int] = {}
    global_vertices: List[List[float]] = []

    def _get_or_create_vertex(vx: float, vy: float) -> int:
        qkey = (round(vx / _POOL_EPS), round(vy / _POOL_EPS))
        existing = vertex_pool.get(qkey)
        if existing is not None:
            return existing

        # Use boundary distance for height — always correct, unlike the
        # skeleton subtree heights which can be wrong near concave corners.
        h = boundary_ring.distance(SPoint(vx, vy))

        z = base_z + h * tan_pitch
        idx = len(global_vertices)
        global_vertices.append([vx, vy, z])
        vertex_pool[qkey] = idx
        return idx

    all_faces: List[List[int]] = []
    cycle_vertices_3d: List[List[List[float]]] = []

    for cp in cycle_polys:
        verts_2d = [(float(v.x), float(v.y)) for v in cp.vertices]

        # Map each cycle vertex to the shared pool.
        cycle_indices: List[int] = []
        for vx, vy in verts_2d:
            cycle_indices.append(_get_or_create_vertex(vx, vy))

        # Preserve per-cycle 3-D vertices for backward compat.
        cycle_vertices_3d.append([list(global_vertices[i]) for i in cycle_indices])

        # Triangulate (convexity-aware).
        faces = _triangulate_cycle(verts_2d, cycle_indices)
        all_faces.extend(faces)

    # Eave footprint = the (possibly buffered) working polygon boundary.
    eave_pts = work_poly if np.linalg.norm(work_poly[0] - work_poly[-1]) > 1e-8 else work_poly[:-1]

    return {
        "vertices": global_vertices,
        "faces": all_faces,
        "type": "skeleton-hip",
        "cycle_vertices_3d": cycle_vertices_3d,
        "_eave_poly_2d": eave_pts.copy(),
    }


def compute_skeleton_and_regions(
    occupancy_grid: np.ndarray,
    cell_size: float = 1.0,
    simplify_tolerance: float | None = None,
    debug_dir: str | None = None,
) -> List[Dict]:
    """Top-level entry point: grid → sub-roof regions with ridges.

    Uses ``ladybug-geometry-polyskel`` for straight-skeleton computation.
    Raises ``ImportError`` if the package is not installed.

    Parameters
    ----------
    occupancy_grid : 2-D binary array (1 = occupied).
    cell_size : metres per grid cell.
    simplify_tolerance : Douglas-Peucker tolerance; *None* → ``cell_size / 2``.
    debug_dir : If given, save intermediate raw/simplified polygon data
        (JSON + PNG overlay) to this directory for debugging.

    Returns
    -------
    List of polygon dicts, each containing a list of sub-roof region dicts.
    Each top-level dict is::

        {
            "outline": np.ndarray,        # simplified exterior polygon
            "regions": [region_dict, …],   # see _partition_into_subroof_regions
            "skeleton_nodes": [node_dict, …],
            "ridges": [ridge_dict, …],
        }

    Raises
    ------
    ImportError
        If ``ladybug-geometry-polyskel`` is not installed.
    """
    try:
        import ladybug_geometry_polyskel  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "ladybug-geometry-polyskel is required for straight-skeleton "
            "computation but could not be imported.  Install it with:\n"
            "  pip install -U ladybug-geometry-polyskel\n"
            "or see https://www.ladybug.tools/ladybug-geometry-polyskel/docs/"
        ) from exc

    raw_polys = _occupancy_to_polygons(occupancy_grid, cell_size)

    simplified_polys: List[np.ndarray] = []
    results: List[Dict] = []
    for raw in raw_polys:
        poly = _remove_collinear_vertices(raw)
        poly = _ensure_ccw(poly)
        simplified_polys.append(poly)

        nodes, ridges, face_polygons = _compute_straight_skeleton(
            poly, tolerance=cell_size / 100,
        )

        regions = _partition_into_subroof_regions(
            poly, nodes, ridges, cell_size, face_polygons=face_polygons,
        )

        results.append({
            "outline": poly,
            "regions": regions,
            "skeleton_nodes": nodes,
            "ridges": ridges,
        })

    # ---- Persist debug artefacts ------------------------------------------
    if debug_dir is not None:
        _save_debug_polygons(
            raw_polys, simplified_polys, occupancy_grid, cell_size, debug_dir,
        )

    return results
