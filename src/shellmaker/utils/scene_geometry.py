"""
Scene-assembly geometry helpers for wall processing and mesh transforms.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh

logger = logging.getLogger(__name__)

def wall_key(wall: Dict) -> tuple:
    """Build a stable key for matching walls against cut/opening references.

    For ``general`` walls the ``position`` field is expected to encode the
    wall's start-point coordinates to ensure uniqueness.  For axis-aligned
    walls the classic ``(type, position, start, end)`` tuple is used.
    """
    return (
        wall.get("type", ""),
        round(wall.get("position", 0), 4),
        round(wall.get("start", 0), 4),
        round(wall.get("end", 0), 4),
    )


def try_difference_with_fallback(
    target: trimesh.Trimesh,
    cutter: trimesh.Trimesh,
    *,
    warn: bool,
) -> trimesh.Trimesh:
    """Run boolean difference with engine fallbacks."""
    try:
        result = target.difference(cutter, engine="manifold")
        if result is not None and len(result.vertices) > 0:
            return result
        if warn:
            logger.warning("Manifold boolean returned empty mesh, trying blender")
    except Exception:
        if warn:
            logger.debug("Manifold engine raised, falling back to blender")

    try:
        result = target.difference(cutter, engine="blender")
        if result is not None and len(result.vertices) > 0:
            return result
        if warn:
            logger.warning("Blender boolean also returned empty mesh, skipping hole")
    except Exception:
        if warn:
            logger.warning("All boolean engines failed for this opening, skipping")

    return target


def subtract_openings(
    wall_mesh: trimesh.Trimesh,
    openings: List[Dict],
    wall: Dict,
    *,
    thickness_pad: float,
    position_offset: Tuple[float, float] = (0.0, 0.0),
    warn_on_fail: bool = True,
) -> trimesh.Trimesh:
    """Boolean-subtract opening holes from a wall mesh.

    Supports ``vertical``, ``horizontal``, and ``general`` wall types.
    For general walls the opening's ``position`` (x, y, z) is used
    directly, and the cutting box is oriented along the wall normal.
    """
    import math as _math

    for op in openings:
        pos = op["position"]
        dims = op["dimensions"]
        w = dims["width"]
        h = dims["height"]
        z = pos["z"]

        boundary_poly = op.get("boundary_polygon")

        if boundary_poly is not None:
            # --- Shape-conforming cut from mesh boundary ---
            try:
                hole = _create_polygon_cutter(
                    boundary_poly, thickness_pad, wall, pos, z,
                    position_offset=position_offset,
                )
            except Exception:
                logger.warning(
                    "Polygon cutter failed; falling back to rectangular cut",
                    exc_info=True,
                )
                boundary_poly = None  # fall through to rectangular path

        if boundary_poly is None:
            # --- Rectangular cut (original behaviour) ---
            if wall["type"] == "general":
                sp = wall.get("start_point", {})
                ep = wall.get("end_point", {})
                sx, sy = sp.get("x", 0.0), sp.get("y", 0.0)
                ex, ey = ep.get("x", 0.0), ep.get("y", 0.0)
                dx, dy = ex - sx, ey - sy
                wall_len = _math.hypot(dx, dy)
                angle = _math.atan2(dy, dx) if wall_len > 1e-9 else 0.0

                hole = trimesh.creation.box(extents=(w, thickness_pad, h))
                rot = trimesh.transformations.rotation_matrix(angle, [0, 0, 1])
                hole.apply_transform(rot)
                hole.apply_translation((
                    pos["x"] + w / 2 * _math.cos(angle) + position_offset[0],
                    pos["y"] + w / 2 * _math.sin(angle) + position_offset[1],
                    z + h / 2,
                ))
            elif wall["type"] == "vertical":
                along = pos["y"]
                hole = trimesh.creation.box(extents=(thickness_pad, w, h))
                hole.apply_translation((
                    wall["position"] + position_offset[0],
                    along + w / 2,
                    z + h / 2,
                ))
            else:
                along = pos["x"]
                hole = trimesh.creation.box(extents=(w, thickness_pad, h))
                hole.apply_translation((
                    along + w / 2,
                    wall["position"] + position_offset[1],
                    z + h / 2,
                ))

        wall_mesh = try_difference_with_fallback(wall_mesh, hole, warn=warn_on_fail)

    return wall_mesh


def wall_outward_normal_xy(wall: Dict) -> Tuple[float, float]:
    """Return a wall's outward 2-D normal ``(nx, ny)``.

    Thin wrapper around :func:`~shellmaker.utils.wall_utils.compute_wall_normal`.
    """
    from .wall_utils import compute_wall_normal

    n = compute_wall_normal(wall)
    return float(n["x"]), float(n["y"])


def collect_wall_openings(cuts: List[Dict]) -> Dict[tuple, List[Dict]]:
    """Map wall keys to opening specs built from cut records."""
    wall_openings: Dict[tuple, List[Dict]] = {}
    for cut in cuts:
        ref = cut.get("wall_reference", {})
        key = wall_key(ref)
        wall_openings.setdefault(key, []).append({
            "position": cut["position"],
            "dimensions": {"width": cut["width"], "height": cut["height"]},
        })
    return wall_openings


def enrich_openings_with_boundaries(
    wall_openings: Dict[tuple, List[Dict]],
    cuts: List[Dict],
    boundary_map: Dict[int, Any],
) -> None:
    """Inject 2D boundary polygons into the in-memory opening dicts.

    Parameters
    ----------
    wall_openings : dict
        Output of :func:`collect_wall_openings` (wall_key → list of opening dicts).
    cuts : list
        The original cuts list (same order as used in ``collect_wall_openings``).
    boundary_map : dict
        Maps cut index (int) to a ``shapely.geometry.Polygon`` (or ``None``).
    """
    # Replay the same iteration order as collect_wall_openings to match
    # cut index → (wall_key, position-within-wall) mapping.
    wall_counter: Dict[tuple, int] = {}
    for i, cut in enumerate(cuts):
        ref = cut.get("wall_reference", {})
        key = wall_key(ref)
        idx_in_wall = wall_counter.get(key, 0)
        wall_counter[key] = idx_in_wall + 1

        # boundary_map is keyed by inserted_parts index.  Loader pipelines
        # record the matching part index on each cut ("part_index") because
        # cuts can be skipped when a wall lookup fails, which would shift a
        # purely positional mapping.  Fall back to the cut index for older
        # JSONs (the grid pipeline emits cuts and parts strictly 1:1).
        polygon = boundary_map.get(cut.get("part_index", i))
        if polygon is None:
            continue
        openings_for_wall = wall_openings.get(key)
        if openings_for_wall is not None and idx_in_wall < len(openings_for_wall):
            openings_for_wall[idx_in_wall]["boundary_polygon"] = polygon


def _create_polygon_cutter(
    boundary_poly: Any,
    thickness_pad: float,
    wall: Dict,
    pos: Dict,
    z: float,
    position_offset: Tuple[float, float] = (0.0, 0.0),
) -> trimesh.Trimesh:
    """Create an extruded-polygon wall cutter aligned with the wall.

    The *boundary_poly* is a ``shapely.geometry.Polygon`` in the part's
    local 2-D space where X = along-wall (width) and Y = vertical (height),
    with its lower-left corner at the origin.

    The polygon is extruded along the wall's thickness direction so it
    can be boolean-subtracted from the wall mesh.
    """
    import math as _math

    # Extrude the 2D polygon along +Z by thickness_pad.
    hole = trimesh.creation.extrude_polygon(boundary_poly, height=thickness_pad)

    # After extrusion the mesh axes are:
    #   X = along-wall (from polygon X)
    #   Y = height     (from polygon Y)
    #   Z = thickness   (extrusion direction, 0 .. thickness_pad)
    #
    # We need to rotate so that:
    #   polygon X → wall along-direction (scene XY plane)
    #   polygon Y → scene +Z (vertical, upward)
    #   extrusion Z → wall normal direction (into the wall depth)
    #
    # Rx(+π/2) maps  Y→+Z  and  Z→−Y  (height up, extrusion into −Y).
    # Then:  Rz(angle) rotates in the XY plane to align with the wall.

    # Centre the extrusion on the wall depth axis (shift by -thickness_pad/2).
    hole.apply_translation((0, 0, -thickness_pad / 2))

    # Rx(+π/2): Y→+Z, Z→−Y
    rx = trimesh.transformations.rotation_matrix(_math.pi / 2, [1, 0, 0])
    hole.apply_transform(rx)

    if wall["type"] == "general":
        sp = wall.get("start_point", {})
        ep = wall.get("end_point", {})
        sx, sy = sp.get("x", 0.0), sp.get("y", 0.0)
        ex, ey = ep.get("x", 0.0), ep.get("y", 0.0)
        dx, dy = ex - sx, ey - sy
        wall_len = _math.hypot(dx, dy)
        angle = _math.atan2(dy, dx) if wall_len > 1e-9 else 0.0

        rz = trimesh.transformations.rotation_matrix(angle, [0, 0, 1])
        hole.apply_transform(rz)
        hole.apply_translation((
            pos["x"] + position_offset[0],
            pos["y"] + position_offset[1],
            z,
        ))
    elif wall["type"] == "vertical":
        # Wall runs along Y (angle = π/2).
        rz = trimesh.transformations.rotation_matrix(_math.pi / 2, [0, 0, 1])
        hole.apply_transform(rz)
        hole.apply_translation((
            wall["position"] + position_offset[0],
            pos["y"] + position_offset[1],
            z,
        ))
    else:
        # Horizontal wall runs along X (angle = 0) — no extra Z rotation.
        hole.apply_translation((
            pos["x"] + position_offset[0],
            wall["position"] + position_offset[1],
            z,
        ))

    return hole


def swap_yz_and_flip_winding(mesh: trimesh.Trimesh) -> None:
    """Swap Y/Z axes in-place and flip triangle winding."""
    verts = mesh.vertices.copy()
    mesh.vertices = np.column_stack([verts[:, 0], verts[:, 2], verts[:, 1]])
    # Y<->Z swap changes handedness.
    mesh.faces = mesh.faces[:, ::-1]


def normalize_scene_to_unit_bounds(scene: trimesh.Scene) -> None:
    """Scale and center a scene so its largest extent is 1."""
    if len(scene.geometry) == 0:
        return
    bounds = scene.bounds
    if bounds is None or not np.isfinite(bounds).all():
        return

    bb_min, bb_max = bounds
    center = (bb_min + bb_max) / 2.0
    extents = bb_max - bb_min
    max_extent = float(np.max(extents))
    if max_extent <= 0:
        return

    scale = 1.0 / max_extent
    t = trimesh.transformations.translation_matrix(-center)
    s = np.eye(4)
    s[0, 0] = scale
    s[1, 1] = scale
    s[2, 2] = scale
    scene.apply_transform(s @ t)


def build_floor_mesh(
    floor: Dict,
    *,
    slab_thickness: float = 0.1,
) -> trimesh.Trimesh:
    """Build a floor slab mesh from width/depth/elevation fields."""
    x = floor["x"]
    y = floor["y"]
    w = floor["width"]
    d = floor["depth"]
    elev = floor.get("elevation", 0.0)
    mesh = trimesh.creation.box(extents=(w, d, slab_thickness))
    mesh.apply_translation((x + w / 2, y + d / 2, elev - slab_thickness / 2))
    return mesh


def build_ceiling_mesh(
    ceiling: Dict,
    *,
    slab_thickness: float = 0.1,
) -> trimesh.Trimesh:
    """Build a ceiling slab mesh from width/depth/elevation fields."""
    x = ceiling["x"]
    y = ceiling["y"]
    w = ceiling["width"]
    d = ceiling["depth"]
    elev = ceiling.get("elevation", 20.0)
    mesh = trimesh.creation.box(extents=(w, d, slab_thickness))
    mesh.apply_translation((x + w / 2, y + d / 2, elev + slab_thickness / 2))
    return mesh
