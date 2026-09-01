#!/usr/bin/env python3
"""
Assemble individually generated .glb parts into one combined scene.glb.

Reads ``output.json`` to obtain:
  - ``scaffold``        → walls, floors, ceilings (drawn as procedural boxes)
  - ``inserted_parts``  → per-part GLB path + position / transform
  - ``cuts``            → opening positions used to Boolean-subtract wall holes

The script merges everything into a single GLB file using *trimesh*.

Usage:
    python assemble_scene.py -i results/2.8/output.json -o results/2.8/scene.glb
    python assemble_scene.py -i results/2.8/output.json              # default: <input_dir>/scene.glb
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh

# Ensure the shellmaker package (under src/) is importable when running
# as a standalone script.
_project_root = str(Path(__file__).resolve().parent.parent)
for _p in (_project_root, os.path.join(_project_root, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shellmaker.utils.material_helpers import (  # noqa: E402
    Material,
    MaterialCache,
    apply_visual,
    assign_flat_roof_quad_uvs,
    compute_global_uv_scales,
    compute_uv_scales_from_dims,
    first_wall_reference_material,
    get_auto_uv_scale,
    get_wall_material,
    load_texture_uv_scales,
    resolve_and_load_material,
    solid_pbr_material,
)
from shellmaker.utils.scene_geometry import (  # noqa: E402
    build_ceiling_mesh,
    build_floor_mesh,
    collect_wall_openings,
    enrich_openings_with_boundaries,
    normalize_scene_to_unit_bounds,
    subtract_openings,
    swap_yz_and_flip_winding,
    wall_key,
    wall_outward_normal_xy,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Material colours (RGBA 0-255)
# ---------------------------------------------------------------------------
COLORS: Dict[str, Tuple[int, ...]] = {
    "wall":    (178, 178, 191, 255),   # light grey-blue
    "floor":   (153, 128, 102, 255),   # brown / wood
    "ceiling": (230, 230, 230, 255),   # white
    "window":  (102, 178, 230, 160),   # translucent blue
    "door":    (128,  89,  51, 255),   # brown wood
    "roof_ornament": (139, 119,  101, 255),   # warm bronze
    "default": (200, 200, 200, 255),
}

# Slab thickness for floors / ceilings (metres)
SLAB_THICKNESS = 0.1


# ===================================================================
# Build scaffold meshes
# ===================================================================

def _create_wall_box(
    wall: Dict,
    slab_thickness: float,
    wall_start: float,
    wall_end: float,
    height: float,
    offset_xy: Tuple[float, float] = (0.0, 0.0),
) -> trimesh.Trimesh:
    """Create a wall box mesh, optionally offset in XY.

    Shared geometry creation for both interior and exterior wall meshes.
    Supports ``vertical``, ``horizontal``, and ``general`` wall types.
    """
    import math as _math

    ox, oy = offset_xy
    if wall["type"] == "general":
        sp = wall.get("start_point", {})
        ep = wall.get("end_point", {})
        sx, sy = sp.get("x", 0.0), sp.get("y", 0.0)
        ex, ey = ep.get("x", 0.0), ep.get("y", 0.0)
        dx, dy = ex - sx, ey - sy
        length = _math.hypot(dx, dy)
        angle = _math.atan2(dy, dx) if length > 1e-9 else 0.0

        mesh = trimesh.creation.box(
            extents=(length, slab_thickness, height),
        )
        rot = trimesh.transformations.rotation_matrix(angle, [0, 0, 1])
        mesh.apply_transform(rot)
        mid_x = (sx + ex) / 2 + ox
        mid_y = (sy + ey) / 2 + oy
        mesh.apply_translation((mid_x, mid_y, height / 2))
    elif wall["type"] == "vertical":
        x = wall["position"]
        mesh = trimesh.creation.box(
            extents=(slab_thickness, wall_end - wall_start, height),
        )
        mesh.apply_translation((
            x + ox,
            (wall_start + wall_end) / 2 + oy,
            height / 2,
        ))
    else:
        y = wall["position"]
        mesh = trimesh.creation.box(
            extents=(wall_end - wall_start, slab_thickness, height),
        )
        mesh.apply_translation((
            (wall_start + wall_end) / 2 + ox,
            y + oy,
            height / 2,
        ))
    return mesh


def _build_wall_mesh(
    wall: Dict,
    openings: List[Dict] | None = None,
    *,
    base_dir: Optional[str] = None,
    material_cache: Optional[MaterialCache] = None,
    global_uv_scales: Optional[Tuple[float, float]] = None,
) -> trimesh.Trimesh:
    """Return a trimesh for one interior wall, optionally with opening holes."""
    thickness = wall["thickness"]
    height = wall["height"]
    wall_start = wall["start"]
    wall_end = wall["end"]

    if material_cache is None:
        material_cache = {}

    flat_color = wall.get("flat_color") if isinstance(wall, dict) else None
    if flat_color:
        material = solid_pbr_material(tuple(flat_color))
    else:
        material = resolve_and_load_material(
            wall.get("textures") if isinstance(wall, dict) else None,
            base_dir=base_dir,
            material_cache=material_cache,
            log_missing=True,
            log_fail=True,
            allow_empty_simple=True,
            log_created=True,
        )

    if global_uv_scales is not None:
        len_uv_scale, z_uv_scale = global_uv_scales
    else:
        len_uv_scale, z_uv_scale = compute_uv_scales_from_dims(
            wall_end - wall_start, height, material,
        )

    wall_mesh = _create_wall_box(wall, thickness, wall_start, wall_end, height)

    if openings:
        wall_mesh = subtract_openings(
            wall_mesh, openings, wall,
            thickness_pad=thickness * 2,
        )

    if len(wall_mesh.vertices) == 0:
        return trimesh.Trimesh()

    apply_visual(
        wall_mesh, material,
        wall_type=wall["type"],
        uv_scales=(len_uv_scale, z_uv_scale),
        fallback_color=COLORS["wall"],
    )

    return wall_mesh


# Exterior-wall thickness used to prevent z-fighting with interior walls.
EXTERIOR_WALL_THICKNESS = 0.1


def _build_exterior_wall_mesh(
    wall: Dict,
    openings: List[Dict] | None = None,
    *,
    exterior_wall_thickness: float = EXTERIOR_WALL_THICKNESS,
    base_dir: Optional[str] = None,
    material_cache: Optional[MaterialCache] = None,
    global_uv_scales: Optional[Tuple[float, float]] = None,
    extend_start: bool = True,
    extend_end: bool = True,
) -> List[trimesh.Trimesh]:
    """Build a thin exterior wall slab offset outward from *wall*.

    Returns a list of trimesh objects: the outer/side faces (textured) and,
    when the wall carries a texture, a separate inner-face mesh with a flat
    off-white material so the interior side of the exterior shell is neutral.
    """
    thickness = wall.get("thickness", 0.2)
    height = wall["height"]
    wall_start = wall["start"]
    wall_end = wall["end"]

    nx, ny = wall_outward_normal_xy(wall)
    ext_thick = exterior_wall_thickness
    offset = thickness / 2.0 + ext_thick / 2.0

    # Extend ends so perpendicular exterior walls overlap at corners.
    # Skip extension toward coplanar neighbours to avoid z-fighting.
    if extend_start:
        wall_start -= offset
    if extend_end:
        wall_end += offset

    ext_mesh = _create_wall_box(
        wall, ext_thick, wall_start, wall_end, height,
        offset_xy=(nx * offset, ny * offset),
    )

    if openings:
        ext_mesh = subtract_openings(
            ext_mesh, openings, wall,
            thickness_pad=ext_thick * 4,
            position_offset=(nx * offset, ny * offset),
            warn_on_fail=False,
        )

    if len(ext_mesh.vertices) == 0:
        return []

    flat_color = wall.get("flat_color") if isinstance(wall, dict) else None
    if flat_color:
        material = solid_pbr_material(tuple(flat_color))
    else:
        material = resolve_and_load_material(
            wall.get("textures") if isinstance(wall, dict) else None,
            base_dir=base_dir,
            material_cache=material_cache,
        )

    # When the wall carries a texture, split the inner face (pointing toward the
    # building interior) into a separate mesh and assign it a flat off-white
    # material so it doesn't show through as the exterior texture from inside.
    if not flat_color and material is not None:
        face_normals = ext_mesh.face_normals
        dots = face_normals[:, 0] * nx + face_normals[:, 1] * ny
        inner_mask = dots < -0.5

        if inner_mask.any() and (~inner_mask).any():
            inner_indices = np.where(inner_mask)[0]
            outer_indices = np.where(~inner_mask)[0]

            inner_mesh = ext_mesh.submesh([inner_indices], append=True)
            outer_mesh = ext_mesh.submesh([outer_indices], append=True)

            apply_visual(
                outer_mesh, material,
                wall_type=wall["type"],
                uv_scales=global_uv_scales or (1.0, 1.0),
                fallback_color=(160, 145, 130, 255),
            )
            off_white = solid_pbr_material((240, 238, 235, 255))
            apply_visual(
                inner_mesh, off_white,
                wall_type=wall["type"],
                uv_scales=(1.0, 1.0),
                fallback_color=(240, 238, 235, 255),
            )
            return [outer_mesh, inner_mesh]

    apply_visual(
        ext_mesh, material,
        wall_type=wall["type"],
        uv_scales=global_uv_scales or (1.0, 1.0),
        fallback_color=(160, 145, 130, 255),
    )

    return [ext_mesh]

def _build_wall_connector_mesh(
    wall: Dict,
    ext_thick: float = EXTERIOR_WALL_THICKNESS,
    *,
    material: Optional[Material] = None,
    global_uv_scales: Optional[Tuple[float, float]] = None,
    extend_start: bool = True,
    extend_end: bool = True,
) -> trimesh.Trimesh:
    """Build connecting quad strips between interior and exterior wall edges.

    Creates four double-sided face strips (top, bottom, left-side,
    right-side) that bridge from the wall centre-line (where the
    Holodeck flat interior wall sits, or the mid-plane of the box
    interior wall) all the way to the exterior wall's outer face.
    This seals the perimeter so the two slabs appear as one solid
    wall when viewed from any angle.

    All four strips are **inset** by a small epsilon so that they sit
    just inside the wall faces rather than being coplanar with them,
    which eliminates z-fighting.

    The strips are emitted **double-sided** (both CW and CCW winding)
    so they remain visible after any coordinate-system swap.
    """
    thickness = wall.get("thickness", 0.2)
    height = wall["height"]
    wall_start = wall["start"]
    wall_end = wall["end"]

    # Small inset to avoid z-fighting with wall top/bottom/side faces.
    EPS = 0.002

    # --- outward normal (same derivation as _build_exterior_wall_mesh) ---
    nx, ny = wall_outward_normal_xy(wall)

    pos = wall["position"]
    half_t = thickness / 2.0

    # Extend wall ends to match the exterior wall corner extension.
    # Skip extension toward coplanar neighbours to stay consistent
    # with the exterior wall mesh.
    corner_ext = half_t + ext_thick / 2.0
    if extend_start:
        wall_start -= corner_ext
    if extend_end:
        wall_end += corner_ext

    # Inner edge  = wall centre-line (where the Holodeck flat wall sits).
    # Outer edge  = exterior wall's outer face.
    ext_outer_offset = half_t + ext_thick       # distance from pos to ext outer face

    # Inset the inner / outer normal-direction edges so the strips sit
    # just inside the wall volumes instead of sharing their faces.
    inner_offset = EPS             # nudge inner edge outward from centre-line
    outer_offset = ext_outer_offset - EPS   # nudge outer edge inward from ext face

    verts: List[List[float]] = []
    faces: List[List[int]] = []

    def _add_quad_double_sided(
        v0: List[float], v1: List[float],
        v2: List[float], v3: List[float],
    ):
        """Append a quad as two triangles with BOTH windings."""
        v = len(verts)
        verts.extend([v0, v1, v2, v3])
        # Front face (CCW)
        faces.append([v, v + 1, v + 2])
        faces.append([v, v + 2, v + 3])
        # Back face (CW) — guarantees visibility after coord swaps
        faces.append([v, v + 2, v + 1])
        faces.append([v, v + 3, v + 2])

    # Inset heights / along-wall edges to avoid coplanar faces.
    z_lo = EPS
    z_hi = height - EPS
    s0 = wall_start + EPS          # inset start
    s1 = wall_end   - EPS          # inset end

    if wall["type"] == "general":
        import math as _math
        # General wall: compute in wall-local frame then rotate.
        sp = wall.get("start_point", {})
        ep = wall.get("end_point", {})
        sx, sy = sp.get("x", 0.0), sp.get("y", 0.0)
        ex, ey = ep.get("x", 0.0), ep.get("y", 0.0)
        dx, dy = ex - sx, ey - sy
        length = _math.hypot(dx, dy)
        if length < 1e-9:
            return trimesh.Trimesh()

        # Wall direction (tangent) and normal in 2D
        tx, ty = dx / length, dy / length

        # Recompute s0/s1 for general walls (along-wall extent with corner extension)
        s0 = -corner_ext + EPS
        s1 = length + corner_ext - EPS

        # Helper: convert wall-local (along, perp, z) to world (x, y, z)
        def _to_world(along: float, perp: float, z_val: float) -> List[float]:
            return [
                sx + along * tx + perp * nx,
                sy + along * ty + perp * ny,
                z_val,
            ]

        # Top strip
        _add_quad_double_sided(
            _to_world(s0, inner_offset, z_hi),
            _to_world(s0, outer_offset, z_hi),
            _to_world(s1, outer_offset, z_hi),
            _to_world(s1, inner_offset, z_hi),
        )
        # Bottom strip
        _add_quad_double_sided(
            _to_world(s1, inner_offset, z_lo),
            _to_world(s1, outer_offset, z_lo),
            _to_world(s0, outer_offset, z_lo),
            _to_world(s0, inner_offset, z_lo),
        )
        # Left-side strip (at wall start)
        _add_quad_double_sided(
            _to_world(s0, inner_offset, z_hi),
            _to_world(s0, inner_offset, z_lo),
            _to_world(s0, outer_offset, z_lo),
            _to_world(s0, outer_offset, z_hi),
        )
        # Right-side strip (at wall end)
        _add_quad_double_sided(
            _to_world(s1, inner_offset, z_lo),
            _to_world(s1, inner_offset, z_hi),
            _to_world(s1, outer_offset, z_hi),
            _to_world(s1, outer_offset, z_lo),
        )

    elif wall["type"] == "vertical":
        # Wall runs along Y; normal along X.
        x_inner = pos + nx * inner_offset
        x_outer = pos + nx * outer_offset
        y0, y1 = s0, s1

        # Top strip (z ≈ height, inset down by EPS)
        _add_quad_double_sided(
            [x_inner, y0, z_hi], [x_outer, y0, z_hi],
            [x_outer, y1, z_hi], [x_inner, y1, z_hi],
        )
        # Bottom strip (z ≈ 0, inset up by EPS)
        _add_quad_double_sided(
            [x_inner, y1, z_lo], [x_outer, y1, z_lo],
            [x_outer, y0, z_lo], [x_inner, y0, z_lo],
        )
        # Left-side strip (y ≈ wall_start, inset inward by EPS)
        _add_quad_double_sided(
            [x_inner, s0, z_hi], [x_inner, s0, z_lo],
            [x_outer, s0, z_lo], [x_outer, s0, z_hi],
        )
        # Right-side strip (y ≈ wall_end, inset inward by EPS)
        _add_quad_double_sided(
            [x_inner, s1, z_lo], [x_inner, s1, z_hi],
            [x_outer, s1, z_hi], [x_outer, s1, z_lo],
        )

    else:  # horizontal wall — runs along X; normal along Y.
        y_inner = pos + ny * inner_offset
        y_outer = pos + ny * outer_offset
        x0, x1 = s0, s1

        # Top strip (z ≈ height, inset down by EPS)
        _add_quad_double_sided(
            [x1, y_inner, z_hi], [x1, y_outer, z_hi],
            [x0, y_outer, z_hi], [x0, y_inner, z_hi],
        )
        # Bottom strip (z ≈ 0, inset up by EPS)
        _add_quad_double_sided(
            [x0, y_inner, z_lo], [x0, y_outer, z_lo],
            [x1, y_outer, z_lo], [x1, y_inner, z_lo],
        )
        # Left-side strip (x ≈ wall_start, inset inward by EPS)
        _add_quad_double_sided(
            [x0, y_inner, z_lo], [x0, y_inner, z_hi],
            [x0, y_outer, z_hi], [x0, y_outer, z_lo],
        )
        # Right-side strip (x ≈ wall_end, inset inward by EPS)
        _add_quad_double_sided(
            [x1, y_inner, z_hi], [x1, y_inner, z_lo],
            [x1, y_outer, z_lo], [x1, y_outer, z_hi],
        )

    if not verts:
        return trimesh.Trimesh()

    mesh = trimesh.Trimesh(
        vertices=np.array(verts),
        faces=np.array(faces),
        process=False,
    )
    apply_visual(
        mesh, material,
        wall_type=wall["type"],
        uv_scales=global_uv_scales or (1.0, 1.0),
        fallback_color=(160, 145, 130, 255),
    )
    return mesh


def _coplanar_extend_flags(
    walls: List[Dict],
    tol: float = 0.01,
) -> Dict[str, Tuple[bool, bool]]:
    """Decide which wall ends should get a corner extension.

    Two walls are *coplanar neighbours* when they share the same
    ``(type, position)`` and one wall's ``end`` equals the other's
    ``start`` (within *tol*).  At such a junction the extension is
    suppressed to prevent overlapping coplanar faces (z-fighting).

    Returns ``{wall_id: (extend_start, extend_end)}``.
    """
    from collections import defaultdict

    # Group walls by coplanar plane.
    planes: Dict[Tuple[str, float], List[Dict]] = defaultdict(list)
    for w in walls:
        planes[(w["type"], round(w["position"], 4))].append(w)

    flags: Dict[str, Tuple[bool, bool]] = {}
    for group in planes.values():
        group.sort(key=lambda w: w["start"])
        for i, w in enumerate(group):
            ext_start = True
            ext_end = True
            # Check if previous wall's end meets this wall's start.
            if i > 0:
                prev = group[i - 1]
                if abs(prev["end"] - w["start"]) < tol:
                    ext_start = False
            # Check if next wall's start meets this wall's end.
            if i < len(group) - 1:
                nxt = group[i + 1]
                if abs(nxt["start"] - w["end"]) < tol:
                    ext_end = False
            flags[w["id"]] = (ext_start, ext_end)
    return flags


def _build_exterior_walls_and_connectors(
    walls: List[Dict],
    wall_openings: Dict[tuple, List[Dict]],
    *,
    exterior_wall_thickness: float = EXTERIOR_WALL_THICKNESS,
    base_dir: Optional[str] = None,
    material_cache: Optional[MaterialCache] = None,
    global_uv_scales: Optional[Tuple[float, float]] = None,
    override_thickness: Optional[float] = None,
    swap_yz: bool = False,
) -> List[trimesh.Trimesh]:
    """Build exterior wall slabs and connectors for a list of walls.

    *override_thickness* replaces each wall's ``thickness`` before
    building (used in Holodeck mode where interior walls are flat
    planes).  *swap_yz* applies a Y-Z coordinate swap to each mesh
    (for Holodeck's Y-up convention).
    """
    if material_cache is None:
        material_cache = {}

    # Precompute which wall ends should NOT be extended (coplanar neighbours).
    effective_walls = walls
    if override_thickness is not None:
        effective_walls = [{**w, "thickness": override_thickness} for w in walls]
    ext_flags = _coplanar_extend_flags(effective_walls)

    meshes: List[trimesh.Trimesh] = []
    for wall in effective_walls:
        ext_s, ext_e = ext_flags.get(wall["id"], (True, True))
        key = wall_key(wall)
        em_list = _build_exterior_wall_mesh(
            wall,
            wall_openings.get(key),
            exterior_wall_thickness=exterior_wall_thickness,
            base_dir=base_dir,
            material_cache=material_cache,
            global_uv_scales=global_uv_scales,
            extend_start=ext_s,
            extend_end=ext_e,
        )
        for em in em_list:
            if len(em.vertices) > 0:
                if swap_yz:
                    swap_yz_and_flip_winding(em)
                meshes.append(em)
        wall_mat = get_wall_material(wall, base_dir, material_cache)
        conn = _build_wall_connector_mesh(
            wall, exterior_wall_thickness, material=wall_mat,
            global_uv_scales=global_uv_scales,
            extend_start=ext_s,
            extend_end=ext_e,
        )
        if len(conn.vertices) > 0:
            if swap_yz:
                swap_yz_and_flip_winding(conn)
            meshes.append(conn)
    return meshes


def build_scaffold(data: Dict, *, base_dir: Optional[str] = None, exterior_wall_thickness: float = EXTERIOR_WALL_THICKNESS, wall_uv_scale: float = 1.0, boundary_map: Optional[Dict[int, Any]] = None) -> List[trimesh.Trimesh]:
    """Build walls / floors / ceilings as individual meshes.

    Returns a list of trimesh objects — one per wall / floor / ceiling —
    so that each keeps its own material and UVs intact.  (Concatenating
    meshes with different materials causes trimesh to merge textures and
    destroy per-mesh UVs.)

    *boundary_map*, if provided, maps cut indices to ``shapely.Polygon``
    objects used for shape-conforming wall cuts instead of rectangular boxes.
    """
    scaffold = data["scaffold"]
    meshes: List[trimesh.Trimesh] = []
    material_cache: MaterialCache = {}

    # Map wall_key → openings coming from JSON cuts.
    wall_openings = collect_wall_openings(data.get("cuts", []))

    # Enrich openings with mesh-derived boundary polygons.
    if boundary_map:
        enrich_openings_with_boundaries(
            wall_openings, data.get("cuts", []), boundary_map,
        )

    # Compute global UV scales from the largest wall for consistent texturing
    walls = scaffold.get("walls", [])
    ref_material = first_wall_reference_material(walls, base_dir=base_dir)

    global_uv_scales = compute_global_uv_scales(walls, ref_material, uv_scale=wall_uv_scale)
    logger.info("Global UV scales: len=%.3f, z=%.3f (wall_uv_scale=%.2f)", global_uv_scales[0], global_uv_scales[1], wall_uv_scale)

    # Walls — build interior walls and exterior walls separately.
    ext_walls = [w for w in walls if "exterior" in w.get("id", "")]
    int_walls = [w for w in walls if "exterior" not in w.get("id", "")]

    for wall in int_walls:
        key = wall_key(wall)
        m = _build_wall_mesh(
            wall,
            wall_openings.get(key),
            base_dir=base_dir,
            material_cache=material_cache,
            global_uv_scales=global_uv_scales,
        )
        if len(m.vertices) > 0:
            meshes.append(m)

    meshes.extend(_build_exterior_walls_and_connectors(
        ext_walls, wall_openings,
        exterior_wall_thickness=exterior_wall_thickness,
        base_dir=base_dir,
        material_cache=material_cache,
        global_uv_scales=global_uv_scales,
    ))

    # Floors — merge all into a single mesh with flat color
    floor_meshes = [
        build_floor_mesh(f, slab_thickness=SLAB_THICKNESS)
        for f in scaffold.get("floors", [])
    ]
    if floor_meshes:
        merged_floor = trimesh.util.concatenate(floor_meshes)
        merged_floor.visual.face_colors = np.tile(
            COLORS["floor"], (len(merged_floor.faces), 1)
        )
        meshes.append(merged_floor)

    # Ceilings — merge all into a single mesh with flat color
    ceiling_meshes = [
        build_ceiling_mesh(c, slab_thickness=SLAB_THICKNESS)
        for c in scaffold.get("ceilings", [])
    ]
    if ceiling_meshes:
        merged_ceiling = trimesh.util.concatenate(ceiling_meshes)
        merged_ceiling.visual.face_colors = np.tile(
            COLORS["ceiling"], (len(merged_ceiling.faces), 1)
        )
        meshes.append(merged_ceiling)

    return meshes


# ===================================================================
# Load & transform individual GLB parts
# ===================================================================

def _resolve_glb_path(glb_path: str, base_dir: str) -> Optional[Path]:
    """Resolve a (possibly machine-specific) GLB path to an existing file.

    Tries, in order: the path as given; for absolute paths, re-anchoring on
    known asset directories ("pretrained_parts", "roof_ornaments") under
    *base_dir*; for relative paths, *base_dir*, the repo root, and the
    current working directory.
    """
    raw_path = Path(glb_path)
    candidates: List[Path] = []
    if raw_path.is_absolute():
        candidates.append(raw_path)
        # Fallback: if the absolute path contains a known anchor dir such as
        # "pretrained_parts", try resolving from base_dir using that suffix.
        for anchor in ("pretrained_parts", "roof_ornaments"):
            for i, part in enumerate(raw_path.parts):
                if part == anchor:
                    suffix = Path(*raw_path.parts[i:])
                    candidates.append(Path(base_dir) / suffix)
                    break
    else:
        # 1) Historical behavior: treat as relative to the run output dir.
        candidates.append(Path(base_dir) / raw_path)
        # 2) Many metadata files store paths relative to repo root ("results/...").
        repo_root = Path(__file__).resolve().parents[1]
        candidates.append(repo_root / raw_path)
        # 3) Also allow current working directory resolution.
        candidates.append(raw_path.resolve())

    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        logger.warning("GLB not found, skipping: %s", candidates[0] if candidates else raw_path)
    return path


# Parsed-GLB cache keyed by resolved path.  A part GLB reused by several
# openings (and read once for boundary computation and once for placement)
# is decoded a single time; callers copy before mutating.
_GLB_MESH_CACHE: Dict[str, Optional[trimesh.Trimesh]] = {}


def _load_glb(glb_path: str, base_dir: str) -> Optional[trimesh.Trimesh]:
    """Load a GLB file and return a single trimesh (merging scenes).

    Results are cached per resolved path; the returned mesh is a copy,
    safe for the caller to transform in place.
    """
    path = _resolve_glb_path(glb_path, base_dir)
    if path is None:
        return None

    key = str(path)
    if key not in _GLB_MESH_CACHE:
        loaded = trimesh.load(key, force="mesh")
        if isinstance(loaded, trimesh.Scene):
            loaded = trimesh.util.concatenate(
                [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
            )
        _GLB_MESH_CACHE[key] = loaded
    cached = _GLB_MESH_CACHE[key]
    return cached.copy() if cached is not None else None


def compute_part_boundaries(
    data: Dict,
    base_dir: str,
) -> Dict[int, Any]:
    """Load each inserted part's GLB and compute its 2D boundary polygon.

    Returns a dict mapping cut index (int) to a ``shapely.geometry.Polygon``
    (or ``None`` if the boundary could not be computed or no GLB exists).

    The boundary is computed in the part's **local space** (X = width,
    Y = height) after scaling to target dimensions but before any
    rotation or translation.

    Results are cached by ``(glb_path, target_w, target_h, is_door)``
    so repeated parts skip file I/O and mesh computation entirely.
    """
    from shellmaker.utils.boundary import compute_mesh_boundary_2d, is_body_rectangular

    boundary_map: Dict[int, Any] = {}
    inserted_parts = data.get("inserted_parts", [])

    # Cache: (glb_path, target_w, target_h, is_door) → boundary | None
    _cache: Dict[tuple, Any] = {}

    for i, entry in enumerate(inserted_parts):
        part_info = entry.get("part", {})
        assets = part_info.get("assets", {})
        glb_path = assets.get("glb")

        if not glb_path:
            boundary_map[i] = None
            continue

        is_door = (entry.get("opening_type") == "door"
                   or part_info.get("type") == "door")
        dims = entry.get("dimensions", {})
        target_w = dims.get("width", 1.0)
        target_h = dims.get("height", 1.0)

        cache_key = (glb_path, round(target_w, 6), round(target_h, 6), is_door)
        if cache_key in _cache:
            boundary_map[i] = _cache[cache_key]
            logger.debug("Boundary cache hit for %s", glb_path)
            continue

        mesh = _load_glb(glb_path, base_dir)
        if mesh is None:
            boundary_map[i] = None
            _cache[cache_key] = None
            continue

        mesh = mesh.copy()

        # Detect body bounds and clip ornament geometry.
        # Both doors and windows can have ornamental extensions.
        bx_lo = bx_hi = by_lo = by_hi = None
        if is_door:
            (bx_lo, bx_hi), (by_lo, by_hi) = _door_body_bounds(mesh)
        else:
            bx_lo, bx_hi = _body_depth_bounds(mesh, depth_axis=0, trim=0.05)
            by_lo, by_hi = _body_depth_bounds(mesh, depth_axis=1, trim=0.05)

        body_z_lo, _ = _body_depth_bounds(mesh, depth_axis=2, trim=0.02)
        clipped = trimesh.intersections.slice_mesh_plane(
            mesh,
            plane_origin=[0, 0, body_z_lo],
            plane_normal=[0, 0, 1],
        )
        if clipped is not None and len(clipped.vertices) > 0:
            mesh = clipped

        # Skip polygon cut if the body is rectangular.
        if is_body_rectangular(mesh):
            logger.debug("Part %d (%s) is rectangular — using fast rectangular cut",
                         i, glb_path)
            boundary_map[i] = None
            _cache[cache_key] = None
            continue

        # Scale to target dimensions (local space, no rotation).
        body_w = max(bx_hi - bx_lo, 1e-6)
        body_h = max(by_hi - by_lo, 1e-6)
        bb = mesh.bounding_box.extents
        if bb.max() > 0:
            sx = target_w / body_w
            sy = target_h / body_h
            sz = (sx + sy) / 2
            mesh.apply_scale([sx, sy, sz])

        boundary = compute_mesh_boundary_2d(mesh, margin=0.01)

        # The boundary may extend beyond target_w × target_h because
        # ornamental geometry (frames, sills) protrudes past the body
        # bounds used for scaling.  Rescale the polygon so it fits the
        # cut dimensions exactly — the wall cutter relies on this.
        if boundary is not None:
            from shapely.affinity import scale as _shapely_scale, translate as _shapely_translate

            bminx, bminy, bmaxx, bmaxy = boundary.bounds
            bnd_w = bmaxx - bminx
            bnd_h = bmaxy - bminy
            if bnd_w > 1e-9 and bnd_h > 1e-9:
                # Scale around the centre to match cut dimensions
                # (target + margin on each side).
                fit_w = target_w + 0.02  # margin already baked into boundary
                fit_h = target_h + 0.02
                sx_b = fit_w / bnd_w
                sy_b = fit_h / bnd_h
                cx = (bminx + bmaxx) / 2
                cy = (bminy + bmaxy) / 2
                boundary = _shapely_scale(boundary, xfact=sx_b, yfact=sy_b,
                                          origin=(cx, cy))
                # Re-normalise origin to (0, 0).
                bminx2, bminy2, _, _ = boundary.bounds
                boundary = _shapely_translate(boundary,
                                             xoff=-bminx2, yoff=-bminy2)

        boundary_map[i] = boundary
        _cache[cache_key] = boundary

    n_polygon = sum(1 for v in boundary_map.values() if v is not None)
    logger.info(
        "Part boundaries: %d polygon, %d rectangular, %d cache entries "
        "(out of %d parts).",
        n_polygon, len(boundary_map) - n_polygon, len(_cache),
        len(boundary_map),
    )
    return boundary_map


def _body_depth_bounds(
    mesh: trimesh.Trimesh,
    depth_axis: int,
    trim: float = 0.02,
) -> Tuple[float, float]:
    """Return the (lo, hi) depth-axis coordinates of the main body.

    Small protrusions such as door knobs or window handles contribute
    very little surface area compared to the body.  By sorting face
    centroids along the depth axis and trimming the outermost *trim*
    fraction of total surface area from each side, those outliers are
    excluded and we obtain a tight depth range for the body itself.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        The already-scaled-and-rotated mesh.
    depth_axis : int
        0 for X, 1 for Y.
    trim : float
        Fraction of total surface area to discard on each side
        (default 2 %).

    Returns
    -------
    (lo, hi) : tuple of float
        Depth-axis coordinates bracketing the body.
    """
    centroids = mesh.triangles_center[:, depth_axis]
    areas = mesh.area_faces

    order = np.argsort(centroids)
    sorted_c = centroids[order]
    cum_area = np.cumsum(areas[order])
    total = cum_area[-1]

    if total < 1e-12:
        return float(mesh.bounds[0][depth_axis]), float(mesh.bounds[1][depth_axis])

    lo_idx = int(np.searchsorted(cum_area, total * trim))
    hi_idx = int(min(np.searchsorted(cum_area, total * (1.0 - trim)),
                     len(sorted_c) - 1))

    return float(sorted_c[lo_idx]), float(sorted_c[hi_idx])


# Fraction of total surface area to trim per side when detecting the door
# body bounds on the width / height axes.  Platforms and stoops typically
# contribute less than ~8 % of surface area per side.
_DOOR_BODY_TRIM = 0.08


def _door_body_bounds(
    mesh: trimesh.Trimesh,
    trim: float = _DOOR_BODY_TRIM,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Return body bounds on local X (width) and Y (height) for a door mesh.

    Uses the same surface-area trimming strategy as
    :func:`_body_depth_bounds` to exclude platform / porch geometry that
    extends beyond the main door body.
    """
    x_bounds = _body_depth_bounds(mesh, depth_axis=0, trim=trim)
    y_bounds = _body_depth_bounds(mesh, depth_axis=1, trim=trim)
    return x_bounds, y_bounds


def _transform_part(
    mesh: trimesh.Trimesh,
    placement: Dict,
) -> trimesh.Trimesh:
    """Apply the placement transform (translation, rotation, scale) and
    rescale the part so its bounding box matches the target dimensions.

    Parts are **Y-up** with their face normal along **+Z** in local
    space.  Scaling is done in the local frame (X → width, Y → height,
    Z → depth) *before* the Euler rotation which includes an
    Rx(+π/2) pitch that converts Y-up to scene Z-up.

    For doors, the scaling and anchoring use *body bounds* (surface-area
    trimmed) rather than the full bounding box so that a generated
    platform / porch does not shrink the door body or shift it away
    from the wall opening.  Geometry behind the body back plane is
    also clipped to prevent it from invading the building interior.
    """
    import math as _m

    mesh = mesh.copy()
    is_door = (placement.get("opening_type") == "door"
               or placement.get("part", {}).get("type") == "door")
    transform = placement.get("transform", {})
    dims = placement.get("dimensions", {})
    target_w = dims.get("width", 1.0)
    target_h = dims.get("height", 1.0)

    # --- clip behind body back plane & compute body bounds ---------
    # Generated meshes may include ornamental geometry (door platforms,
    # window pediments / pilasters) that extends beyond the main body.
    # We detect the body bounds, clip everything behind the body back
    # plane (local −Z direction) so it cannot protrude into the
    # building interior, and use the body extents for scaling instead
    # of the full bbox.  This ensures the placed part's body matches
    # the wall cut dimensions (computed by compute_part_boundaries).
    if is_door:
        (bx_lo, bx_hi), (by_lo, by_hi) = _door_body_bounds(mesh)
    else:
        # Match boundary computation: same trim=0.05 as
        # compute_part_boundaries uses for windows.
        bx_lo, bx_hi = _body_depth_bounds(mesh, depth_axis=0, trim=0.05)
        by_lo, by_hi = _body_depth_bounds(mesh, depth_axis=1, trim=0.05)
    # Body back plane along local Z (face points +Z).
    body_z_lo, _ = _body_depth_bounds(mesh, depth_axis=2, trim=0.02)
    clipped = trimesh.intersections.slice_mesh_plane(
        mesh,
        plane_origin=[0, 0, body_z_lo],
        plane_normal=[0, 0, 1],   # keeps the +Z (front) side
    )
    if clipped is not None and len(clipped.vertices) > 0:
        mesh = clipped

    # --- rescale so generated mesh matches desired dimensions ----
    bb = mesh.bounding_box.extents  # (x, y, z)
    if bb.max() > 0:
        # Scale so the *body* (not body + ornaments) matches target.
        body_w = max(bx_hi - bx_lo, 1e-6)
        body_h = max(by_hi - by_lo, 1e-6)
        sx = target_w / body_w
        sy = target_h / body_h
        # Keep Z (depth) proportional to the average of X/Y scales.
        sz = (sx + sy) / 2
        scale = np.array(transform.get("scale", [1, 1, 1]), dtype=float)
        scale *= [sx, sy, sz]
        mesh.apply_scale(scale)

    # --- rotate to align part face with wall normal --------------
    rotation_euler = transform.get("rotation", [0, 0, 0])
    if any(abs(r) > 1e-9 for r in rotation_euler):
        # Build a 4×4 rotation matrix from Euler angles (sXYZ convention)
        rot_matrix = trimesh.transformations.euler_matrix(
            rotation_euler[0], rotation_euler[1], rotation_euler[2],
            axes="sxyz",
        )
        mesh.apply_transform(rot_matrix)

    # --- translate to the placement position ---------------------
    translation = np.array(
        transform.get("translation", [0, 0, 0]), dtype=float
    )
    # After scaling + rotation the mesh is centred at its own origin.
    # For the along-wall and height axes we anchor bb_min (the opening
    # extends in the positive direction from the position).  For the
    # depth axis we anchor the *face* side of the bounding box so the
    # part sits flush on the wall plane regardless of normal direction.
    #
    # Face direction after Rx(+π/2) then Rz(θ):
    #   Rz(θ) @ (0, -1, 0) = (sin θ, −cos θ, 0)
    angle_z = rotation_euler[2]
    face_x = _m.sin(angle_z)
    face_y = -_m.cos(angle_z)

    bb_min = mesh.bounds[0].copy()

    # Determine the depth axis from the face direction and compute
    # body-only depth bounds (ignoring knobs / handles).
    if abs(face_x) > abs(face_y):
        depth_axis = 0
        along_wall_axis = 1
    else:
        depth_axis = 1
        along_wall_axis = 0

    body_lo, body_hi = _body_depth_bounds(mesh, depth_axis)

    anchor = bb_min.copy()

    # Anchor the *body* edges (not ornament edges) on the along-wall and
    # height axes so the body aligns with the wall opening.
    _trim = _DOOR_BODY_TRIM if is_door else 0.05
    wall_body_lo, _ = _body_depth_bounds(mesh, along_wall_axis, trim=_trim)
    z_body_lo, _ = _body_depth_bounds(mesh, 2, trim=_trim)
    anchor[along_wall_axis] = wall_body_lo
    anchor[2] = z_body_lo

    # Depth axis: anchor the *back* of the body at the wall plane so
    # the body protrudes outward by body depth only.  Thin protrusions
    # (knobs, handles) that extend past the body are ignored.
    #   face in −axis direction → back of body at body_hi
    #   face in +axis direction → back of body at body_lo
    if abs(face_x) > abs(face_y):          # depth runs along X
        if face_x < 0:
            anchor[0] = body_hi
        else:
            anchor[0] = body_lo
    else:                                   # depth runs along Y
        if face_y < 0:
            anchor[1] = body_hi
        else:
            anchor[1] = body_lo

    mesh.apply_translation(translation - anchor)

    return mesh



def place_parts(
    data: Dict, base_dir: str,
) -> List[Tuple[trimesh.Trimesh, Dict]]:
    """Load every inserted part, transform it, and return (mesh, entry) pairs."""
    parts: List[Tuple[trimesh.Trimesh, Dict]] = []
    for entry in data.get("inserted_parts", []):
        part_info = entry.get("part", {})
        assets = part_info.get("assets", {})
        glb_path = assets.get("glb")
        if not glb_path:
            logger.debug("No GLB for part %s, skipping.", part_info.get("name"))
            continue
        mesh = _load_glb(glb_path, base_dir)
        if mesh is None:
            continue

        mesh = _transform_part(mesh, entry)

        # Apply a colour hint so parts are distinguishable in a flat viewer.
        ptype = part_info.get("type", "default")
        color = COLORS.get(ptype, COLORS["default"])
        mesh.visual.face_colors = np.tile(color, (len(mesh.faces), 1))

        parts.append((mesh, entry))
        logger.debug("Placed part %s at %s", part_info.get("name"), entry.get("position"))

    logger.info("Loaded %d GLB parts.", len(parts))
    return parts


def _load_glb_with_baked_colors(
    glb_path: str,
    base_dir: str,
) -> Optional[trimesh.Trimesh]:
    """Load a GLB with ``force="scene"`` to preserve per-geometry UV data,
    bake texture visuals to per-face colors on each sub-geometry, then
    concatenate into a single mesh.  Colors survive subsequent clipping and
    export/reload cycles because they are stored as vertex attributes.
    """
    path = _resolve_glb_path(glb_path, base_dir)
    if path is None:
        return None

    try:
        loaded = trimesh.load(str(path), force="scene")
    except Exception as exc:
        logger.warning("Failed to load roof ornament GLB '%s': %s", path, exc)
        return None

    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geoms:
            return None
        for g in geoms:
            _bake_texture_to_face_colors(g)
        return trimesh.util.concatenate(geoms)
    if isinstance(loaded, trimesh.Trimesh):
        _bake_texture_to_face_colors(loaded)
        return loaded
    return None


def _bake_texture_to_face_colors(mesh: trimesh.Trimesh) -> None:
    """Convert TextureVisuals → ColorVisuals (per-vertex) in-place.

    Uses ``TextureVisuals.to_color()`` which samples the UV-mapped texture
    image at each vertex's UV coordinate and returns a ``ColorVisuals``
    object with per-vertex RGBA colours.  This must be called while the
    per-geometry UV data is still intact (i.e. before concatenation with
    other sub-meshes).  If the visual is already a ``ColorVisuals`` or the
    conversion fails, the mesh is left unchanged.
    """
    try:
        kind = getattr(mesh.visual, "kind", None)
        if kind in ("face", "vertex"):
            return  # already colour visuals — nothing to do
        # to_color() samples UV → per-vertex RGBA ColourVisuals.
        mesh.visual = mesh.visual.to_color()
    except Exception:
        pass


def _batch_roof_z(
    pts_xy: np.ndarray,
    roof_verts: np.ndarray,
    roof_faces: np.ndarray,
) -> np.ndarray:
    """Vectorised roof-Z lookup for many query points at once.

    Parameters
    ----------
    pts_xy : (N, 2) float array
        XY positions to evaluate.
    roof_verts : (V, 3) float array
    roof_faces : (F, 3) int array

    Returns
    -------
    roof_z : (N,) float array
        Maximum roof-surface Z at each query point (intersection semantics).
        For points outside all roof triangles, the Z of the nearest triangle
        plane is used as a fallback.  ``nan`` only when no roof faces exist.
    """
    N = len(pts_xy)
    F = len(roof_faces)
    if F == 0:
        return np.full(N, np.nan)

    # Triangle vertices: (F, 3) each
    va = roof_verts[roof_faces[:, 0]]  # (F, 3)
    vb = roof_verts[roof_faces[:, 1]]
    vc = roof_verts[roof_faces[:, 2]]

    # Edge vectors and face normals
    e1 = vb - va  # (F, 3)
    e2 = vc - va
    normals = np.cross(e1, e2)  # (F, 3)
    nz = normals[:, 2]  # (F,)

    # Mask out vertical faces (nz ≈ 0)
    valid = np.abs(nz) > 1e-8  # (F,)
    if not np.any(valid):
        return np.full(N, np.nan)

    # Work only with non-vertical faces
    va = va[valid]  # (F', 3)
    vb = vb[valid]
    vc = vc[valid]
    normals = normals[valid]  # (F', 3)
    nz = nz[valid]            # (F',)

    # --- Vectorised point-in-triangle (XY) for all N×F' pairs ---
    # pts_xy: (N, 2), triangle verts XY: (F', 2)
    ax, ay = va[:, 0], va[:, 1]  # (F',)
    bx, by = vb[:, 0], vb[:, 1]
    cx, cy = vc[:, 0], vc[:, 1]

    # Broadcast: px (N, 1) vs triangle coords (1, F') → (N, F')
    px = pts_xy[:, 0:1]  # (N, 1)
    py = pts_xy[:, 1:2]

    # Cross products for the three edge tests
    d0 = (bx - ax) * (py - ay) - (by - ay) * (px - ax)  # (N, F')
    d1 = (cx - bx) * (py - by) - (cy - by) * (px - bx)
    d2 = (ax - cx) * (py - cy) - (ay - cy) * (px - cx)

    has_neg = (d0 < 0) | (d1 < 0) | (d2 < 0)  # (N, F')
    has_pos = (d0 > 0) | (d1 > 0) | (d2 > 0)
    inside = ~(has_neg & has_pos)  # (N, F')

    # --- Plane-Z at each query point for every triangle ---
    # z = va.z - (nx*(px - va.x) + ny*(py - va.y)) / nz
    nx = normals[:, 0]  # (F',)
    ny = normals[:, 1]
    az = va[:, 2]       # (F',)
    plane_z = az + (nx * (ax - px) + ny * (ay - py)) / nz  # (N, F')

    # Max roof Z among triangles the point is inside
    masked_z = np.where(inside, plane_z, -np.inf)  # (N, F')
    best_z = np.max(masked_z, axis=1)               # (N,)
    hit = np.any(inside, axis=1)                     # (N,)

    # Fallback: nearest centroid for points that missed all triangles
    if not np.all(hit):
        centroids_xy = (va[:, :2] + vb[:, :2] + vc[:, :2]) / 3.0  # (F', 2)
        miss = ~hit
        miss_pts = pts_xy[miss]  # (M, 2)
        # (M, F') distances
        diffs = miss_pts[:, np.newaxis, :] - centroids_xy[np.newaxis, :, :]
        dists = np.sum(diffs * diffs, axis=2)  # squared distance is fine for argmin
        nearest = np.argmin(dists, axis=1)  # (M,)
        best_z[miss] = plane_z[miss][:, :][np.arange(len(nearest)), nearest]

    return best_z


def _transform_chimney(
    mesh: trimesh.Trimesh,
    placement: Dict,
) -> trimesh.Trimesh:
    """Apply the stored placement transform to a TRELLIS-generated chimney mesh.

    Replicates the sequence used in
    ``RoofOrnamentModule._transform_mesh_to_roof``:

    1. Apply the uniform scale stored in ``placement["transform"]["scale"]``.
    2. Swap Y↔Z (TRELLIS Y-up → pipeline Z-up) and flip face winding.
    3. Translate so the mesh base rests at Z = 0.
    4. Translate to the world placement position.

    The ``face_colors`` stored on ``mesh.visual`` are propagated through
    the copy so that color data is not lost.
    """
    placed = mesh.copy()

    # 1. Uniform scale (value baked by the ornament module).
    transform = placement.get("transform", {})
    raw_scale = transform.get("scale", [1.0, 1.0, 1.0])
    scale = float(raw_scale[0]) if isinstance(raw_scale, (list, tuple)) else float(raw_scale)
    if abs(scale - 1.0) > 1e-9 and scale > 0:
        placed.apply_scale(scale)

    # 2. Y↔Z swap: TRELLIS is Y-up; the roof/scaffold pipeline is Z-up.
    #    Swapping Y and Z is a reflection (det = -1), so we also flip the
    #    face winding order to preserve outward-facing normals.
    placed.vertices = placed.vertices[:, [0, 2, 1]]
    placed.faces = placed.faces[:, ::-1]

    # 3. Lift base to Z = 0.
    bmin = placed.bounds[0].copy()
    placed.apply_translation([0.0, 0.0, -float(bmin[2])])

    # 3.5. Embed the chimney into the roof by 30 % of its height so the flat
    #      base intersects the sloping surface.  _clip_chimney_to_roof then
    #      removes the buried portion, producing a clean angular cut at the
    #      slope rather than leaving the chimney hovering above it.
    chimney_h = float(placed.bounds[1][2] - placed.bounds[0][2])
    placed.apply_translation([0.0, 0.0, -0.30 * chimney_h])

    # 4. Translate to roof-surface contact point.
    translation = transform.get("translation", [0.0, 0.0, 0.0])
    placed.apply_translation(np.array(translation, dtype=float))

    return placed


def _clip_chimney_to_roof(
    mesh: trimesh.Trimesh,
    roof_verts: np.ndarray,
    roof_faces: np.ndarray,
    eps: float = 1e-3,
) -> Optional[trimesh.Trimesh]:
    """Remove chimney faces that lie below the roof surface.

    For every vertex *(vx, vy, vz)* of the chimney we look up the **maximum**
    roof-Z across all roof panels whose XY projection contains *(vx, vy)*.
    A face is *kept* only when **all three** of its vertices satisfy
    ``vz >= roof_z - eps``.  Using the maximum (intersection semantics) means
    that geometry buried under *any* overlapping roof panel is removed, while
    portions that are above at least one panel but not actually inside the
    building are still trimmed if another panel is higher at that XY location.

    Per-face color data is forwarded to the output mesh so textures baked
    via ``_bake_texture_to_face_colors`` survive the clipping step.
    """
    if mesh is None or len(mesh.vertices) == 0:
        return mesh

    verts = np.array(mesh.vertices, dtype=float)
    faces = np.array(mesh.faces, dtype=int)
    if len(faces) == 0:
        return mesh

    # Vectorised roof-Z lookup for all vertices at once.
    roof_z = _batch_roof_z(verts[:, :2], roof_verts, roof_faces)  # (V,)

    # A vertex is "above" if its Z >= roof_z - eps (or roof_z is nan → outside roof).
    above = np.isnan(roof_z) | (verts[:, 2] >= roof_z - eps)  # (V,)

    # Keep a face only when all three vertices are above the roof surface.
    keep = above[faces].all(axis=1)  # (F,)

    if not np.any(keep):
        return None

    kept_faces = faces[keep]
    out = trimesh.Trimesh(vertices=verts.copy(), faces=kept_faces, process=False)

    # Forward colour data.  After baking, the visual is typically a
    # per-vertex ColorVisuals; propagate vertex colours before compacting
    # so the indices remain consistent.
    try:
        vc = getattr(mesh.visual, "vertex_colors", None)
        if vc is not None and len(vc) == len(verts):
            # All original vertices are still present in ``out`` (only faces
            # were filtered); vertex_colors indices are still valid.
            out.visual = trimesh.visual.ColorVisuals(
                mesh=out, vertex_colors=np.array(vc, copy=True)
            )
        else:
            # Fallback: try face_colors (may work for ColorVisuals kind=face).
            src_fc = mesh.visual.face_colors
            if src_fc is not None and len(src_fc) == len(faces):
                out.visual.face_colors = src_fc[keep]
    except Exception:
        pass

    if hasattr(out, "remove_unreferenced_vertices"):
        out.remove_unreferenced_vertices()
    return out


def place_roof_ornaments(
    data: Dict,
    base_dir: str,
) -> List[trimesh.Trimesh]:
    """Load roof ornament GLBs, bake textures to face colors, transform, and
    clip to the roof surface, returning ready-to-add trimesh objects.

    Pipeline (per placement):
    1. Resolve the *original* TRELLIS GLB from ``roof_ornaments.assets``.
    2. Load with ``force="scene"`` to preserve per-geometry UV data.
    3. Bake texture visuals → per-face colours (``_bake_texture_to_face_colors``).
    4. Transform from Y-up TRELLIS space to Z-up scene space
       (``_transform_chimney``), reusing the pre-computed scale/translation
       stored in ``placement["transform"]`` by the ornament module.
    5. Clip to the roof surface using intersection semantics
       (``_clip_chimney_to_roof``): only faces above *every* overlapping
       roof panel are kept.

    The caller is responsible for the final Y↔Z swap via
    ``swap_yz_and_flip_winding`` when targeting a Y-up (Holodeck) scene.
    """
    out: List[trimesh.Trimesh] = []
    roof_ornaments = data.get("roof_ornaments", {}) or {}
    placements = roof_ornaments.get("placements", []) or []
    assets = roof_ornaments.get("assets", []) or []

    if not placements:
        return out

    # Build a lookup from asset_id → asset record.
    asset_by_id: Dict[str, Dict] = {a.get("asset_id", ""): a for a in assets}

    # Extract roof geometry for clipping.
    roof_data = data.get("roof", {})
    raw_rv = roof_data.get("vertices", [])
    raw_rf = roof_data.get("faces", [])
    roof_verts = np.array(raw_rv, dtype=float) if raw_rv else None
    roof_faces = np.array(raw_rf, dtype=int) if raw_rf else None
    have_roof = (
        roof_verts is not None
        and roof_faces is not None
        and len(roof_verts) > 0
        and len(roof_faces) > 0
    )

    for i, placement in enumerate(placements):
        asset_id = placement.get("asset_id", "")
        asset = asset_by_id.get(asset_id)
        if asset is None:
            # Legacy fallback: older output JSONs carry only "placed_glb",
            # a pre-transformed, pre-clipped mesh already in scene space.
            placed_glb = placement.get("placed_glb")
            if placed_glb:
                mesh = _load_glb_with_baked_colors(placed_glb, base_dir)
                if mesh is not None and len(mesh.vertices) > 0:
                    out.append(mesh)
                    continue
            logger.debug("No asset found for ornament placement %d (asset_id=%s)", i, asset_id)
            continue

        glb_path = asset.get("glb")
        if not glb_path:
            logger.debug("No GLB path for roof ornament asset '%s'", asset_id)
            continue

        mesh = _load_glb_with_baked_colors(glb_path, base_dir)
        if mesh is None or len(mesh.vertices) == 0:
            logger.warning("Skipping empty roof ornament mesh for asset '%s'", asset_id)
            continue

        # Transform: Y-up TRELLIS space → Z-up scene space.
        mesh = _transform_chimney(mesh, placement)

        # Clip to roof surface (intersection of all overlapping panels).
        if have_roof:
            clipped = _clip_chimney_to_roof(mesh, roof_verts, roof_faces)
            if clipped is not None and len(clipped.vertices) > 0:
                mesh = clipped
            else:
                logger.debug(
                    "Roof ornament %d was fully clipped; using unclipped mesh.", i
                )

        out.append(mesh)

    logger.info("Loaded %d roof ornament mesh(es).", len(out))
    return out


# ===================================================================
# Main assembly
# ===================================================================

def assemble(
    json_path: str,
    output_path: str | None = None,
    *,
    include_scaffold: bool = True,
    include_parts: bool = True,
    exterior_wall_thickness: float = EXTERIOR_WALL_THICKNESS,
    shell_only: bool = False,
    exterior_only: bool = False,
    wall_uv_scale: float = 1.0,
    wall_uv_auto_scale: bool = False,
    wall_uv_scales_path: str = "data/wall_textures/wall_uv_scales.json",
) -> str:
    """Assemble the full scene and export to GLB.

    Parameters
    ----------
    json_path : str
        Path to the ``output.json`` produced by the pipeline.
    output_path : str or None
        Where to write the combined GLB.  Defaults to ``scene.glb`` next to
        *json_path*.
    include_scaffold : bool
        Whether to draw walls / floors / ceilings.
    include_parts : bool
        Whether to place the generated GLB parts.
    shell_only : bool
        If True, export only wall massing + roof + floor (no openings
        cut, no placed parts).
    wall_uv_scale : float
        Multiplier for wall texture tiling.
    wall_uv_auto_scale : bool
        If True, look up the texture's FFT-derived scale factor and
        multiply it with *wall_uv_scale*.
    wall_uv_scales_path : str
        Path to the pre-computed UV scales JSON.

    Returns
    -------
    str
        Absolute path of the written GLB file.
    """
    _t_assemble_start = time.perf_counter()
    _step_times: list = []

    json_path = os.path.abspath(json_path)
    base_dir = os.path.dirname(json_path)
    if output_path is None:
        output_path = os.path.join(base_dir, "scene.glb")
    output_path = os.path.abspath(output_path)

    with open(json_path, "r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)

    # Auto-scale: look up FFT-derived factor for the selected wall texture.
    if wall_uv_auto_scale and os.path.isfile(wall_uv_scales_path):
        scales_db = load_texture_uv_scales(wall_uv_scales_path)
        # Get the texture dir from the first wall that has one.
        walls = data.get("scaffold", {}).get("walls", [])
        tex_dir = None
        for w in walls:
            t = w.get("textures")
            if t and t.get("dir"):
                tex_dir = t["dir"]
                break
        auto_factor = get_auto_uv_scale(tex_dir, scales_db)
        wall_uv_scale *= auto_factor
        logger.info("Auto UV scale factor: %.3f (combined wall_uv_scale=%.3f)", auto_factor, wall_uv_scale)

    # Detect Holodeck-sourced builds and delegate to the specialised assembler.
    metadata = data.get("metadata", {})
    if metadata.get("source") == "holodeck":
        return assemble_from_holodeck(json_path, output_path, data=data, exterior_wall_thickness=exterior_wall_thickness, shell_only=shell_only, exterior_only=exterior_only, wall_uv_scale=wall_uv_scale)

    scene = trimesh.Scene()

    # --- compute mesh-derived boundary polygons for shape-conforming cuts ---
    _t0 = time.perf_counter()
    boundary_map: Optional[Dict[int, Any]] = None
    if not shell_only and data.get("inserted_parts"):
        print("Computing part boundaries for shape-conforming cuts …")
        boundary_map = compute_part_boundaries(data, base_dir)
    _step_times.append(("Part boundaries", time.perf_counter() - _t0))

    # --- scaffold ---
    _t0 = time.perf_counter()
    if include_scaffold:
        print("Building scaffold geometry …")
        scaffold_meshes = build_scaffold(data, base_dir=base_dir, exterior_wall_thickness=exterior_wall_thickness, wall_uv_scale=wall_uv_scale, boundary_map=boundary_map)
        total_verts = total_faces = 0
        for i, sm in enumerate(scaffold_meshes):
            if len(sm.vertices) > 0:
                scene.add_geometry(sm, node_name=f"scaffold_{i}")
                total_verts += len(sm.vertices)
                total_faces += len(sm.faces)
        if total_verts > 0:
            print(
                f"  scaffold: {len(scaffold_meshes)} meshes, "
                f"{total_verts:,} verts, {total_faces:,} faces"
            )
        else:
            print("  (empty scaffold)")
    _step_times.append(("Scaffold", time.perf_counter() - _t0))

    # --- inserted GLB parts ---
    _t0 = time.perf_counter()
    if include_parts and not shell_only:
        print("Placing GLB parts …")
        parts = place_parts(data, base_dir)
        for i, (part_mesh, entry) in enumerate(parts):
            name = entry.get("part", {}).get("name", f"part_{i}")
            scene.add_geometry(part_mesh, node_name=f"{name}_{i}")
        print(f"  placed {len(parts)} parts")
    _step_times.append(("GLB parts", time.perf_counter() - _t0))

    # --- roof mesh ---
    _t0 = time.perf_counter()
    roof_data = data.get("roof", {})
    roof_outer, roof_inner = _build_roof_trimesh(roof_data, base_dir=base_dir)
    if roof_outer is not None and len(roof_outer.vertices) > 0:
        scene.add_geometry(roof_outer, node_name="roof")
        scene.add_geometry(roof_inner, node_name="roof_inner")
        print(f"  Added roof: {len(roof_outer.vertices)} verts, {len(roof_outer.faces)} faces (+ inner)")
    else:
        print("  No roof mesh to add")
    _step_times.append(("Roof mesh", time.perf_counter() - _t0))

    # --- roof ornaments ---
    _t0 = time.perf_counter()
    if not shell_only:
        ornaments = place_roof_ornaments(data, base_dir)
        for i, mesh in enumerate(ornaments):
            scene.add_geometry(mesh, node_name=f"roof_ornament_{i}")
        if ornaments:
            print(f"  Added {len(ornaments)} roof ornament mesh(es)")
    _step_times.append(("Roof ornaments", time.perf_counter() - _t0))

    # --- normalize scene ---
    _t0 = time.perf_counter()
    normalize_scene_to_unit_bounds(scene)
    _step_times.append(("Normalize", time.perf_counter() - _t0))

    # --- export ---
    _t0 = time.perf_counter()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if len(scene.geometry) == 0:
        # trimesh refuses to export empty scenes; emit a degenerate
        # single-triangle mesh so downstream tooling still gets a file.
        logger.warning("Scene is empty; exporting a placeholder GLB.")
        scene.add_geometry(
            trimesh.Trimesh(vertices=np.zeros((3, 3)), faces=[[0, 1, 2]]),
            node_name="empty_placeholder",
        )
    scene.export(output_path)
    _step_times.append(("Export GLB", time.perf_counter() - _t0))

    _t_total = time.perf_counter() - _t_assemble_start
    print(f"\n✓ Scene exported to: {output_path}")
    print("\n" + "=" * 50)
    print("assemble timing")
    print("=" * 50)
    for name, dt in _step_times:
        print(f"  {name:<40s} {dt:7.2f}s")
    print(f"  {'TOTAL':<40s} {_t_total:7.2f}s")
    print("=" * 50)
    return output_path


# ===================================================================
# Holodeck-mode assembly
# ===================================================================

def _classify_holodeck_nodes(
    scene: trimesh.Scene,
    door_ids: List[str],
    window_ids: List[str],
    furniture_ids: List[str],
) -> Dict[str, List[str]]:
    """Classify GLB scene nodes into categories by matching names.

    Holodeck GLB node names follow the pattern ``"<type>/<json_id>"``::

        door/door|0|exterior|baking area
        window/window|wall|baking area|west|0|0|0
        wall/wall|baking area|south|5
        floor/baking area
        object/commercial_oven-0 (baking area)

    Returns a dict with keys ``"wall"``, ``"floor"``, ``"door"``, ``"window"``,
    ``"furniture"``, ``"other"`` — each mapping to a list of node names.
    """
    categories: Dict[str, List[str]] = {
        "wall": [], "floor": [], "door": [], "window": [],
        "furniture": [], "other": [],
    }

    # Build fast lookup sets (JSON IDs, which are the part after '/').
    door_set = set(door_ids)
    window_set = set(window_ids)
    furniture_set = set(furniture_ids)

    for node_name in scene.graph.nodes_geometry:
        # The GLB node name is "<prefix>/<json_id>".
        # Split once to get the prefix and the JSON id.
        if "/" in node_name:
            prefix, json_id = node_name.split("/", 1)
        else:
            prefix, json_id = "", node_name

        prefix_lower = prefix.lower()

        # Primary: classify by the well-known prefix.
        if prefix_lower == "door":
            categories["door"].append(node_name)
        elif prefix_lower == "window":
            categories["window"].append(node_name)
        elif prefix_lower == "wall":
            categories["wall"].append(node_name)
        elif prefix_lower == "floor":
            categories["floor"].append(node_name)
        elif prefix_lower == "object":
            categories["furniture"].append(node_name)
        # Fallback: try matching the json_id against known sets.
        elif json_id in door_set:
            categories["door"].append(node_name)
        elif json_id in window_set:
            categories["window"].append(node_name)
        elif json_id in furniture_set:
            categories["furniture"].append(node_name)
        else:
            # Unknown — default to "other" (preserved in output).
            categories["other"].append(node_name)

    return categories


def _build_roof_trimesh(
    roof_data: Dict,
    *,
    base_dir: Optional[str] = None,
) -> Tuple[Optional[trimesh.Trimesh], Optional[trimesh.Trimesh]]:
    """Convert a roof dict (vertices + faces) into an outer and inner trimesh.

    Returns ``(outer, inner)`` where *outer* carries PBR textures (or a
    brown fallback) and *inner* has reversed winding with a flat ceiling
    colour so the roof is visible from inside the building.

    If the roof data is empty, returns ``(None, None)``.
    """
    verts = roof_data.get("vertices", [])
    faces = roof_data.get("faces", [])
    if not verts or not faces:
        return None, None

    verts_arr = np.array(verts, dtype=float)
    faces_arr = np.array(faces, dtype=int)

    # Outer mesh — textured exterior faces.
    outer = trimesh.Trimesh(
        vertices=verts_arr.copy(),
        faces=faces_arr.copy(),
        process=False,
    )
    flat_color = roof_data.get("flat_color")
    if flat_color:
        material = solid_pbr_material(tuple(flat_color))
    else:
        material = resolve_and_load_material(
            roof_data.get("textures"),
            base_dir=base_dir,
        )
    flat_poly_2d = roof_data.get("_flat_roof_poly_2d")
    if flat_poly_2d is not None and material is not None:
        from trimesh.visual.texture import TextureVisuals
        uv = assign_flat_roof_quad_uvs(outer, np.asarray(flat_poly_2d))
        outer.visual = TextureVisuals(uv=uv, material=material)
    else:
        apply_visual(
            outer, material,
            use_roof_uvs=True,
            fallback_color=(139, 90, 43, 255),
        )

    # Inner mesh — reversed winding, flat ceiling colour (no texture).
    # Offset vertices slightly along the inward face normals to prevent
    # z-fighting with the outer textured mesh.
    inner_verts = verts_arr.copy()
    inner_faces = faces_arr[:, ::-1].copy()
    inner = trimesh.Trimesh(
        vertices=inner_verts,
        faces=inner_faces,
        process=False,
    )
    # vertex_normals point inward (reversed winding); nudge along them.
    INNER_OFFSET = 0.005  # metres
    inner.vertices += inner.vertex_normals * INNER_OFFSET

    inner.visual.face_colors = np.tile(
        COLORS["ceiling"], (len(inner.faces), 1),
    )

    return outer, inner


def assemble_from_holodeck(
    json_path: str,
    output_path: str,
    *,
    data: Optional[Dict[str, Any]] = None,
    exterior_wall_thickness: float = EXTERIOR_WALL_THICKNESS,
    shell_only: bool = False,
    exterior_only: bool = False,
    wall_uv_scale: float = 1.0,
) -> str:
    """Assemble a GLB scene from Holodeck-sourced pipeline output.

    This function:
    1. Loads the original Holodeck GLB (if available).
    2. Classifies each mesh node as wall/floor/door/window/furniture.
    3. **Keeps** wall, floor, and furniture nodes in the output.
    4. **Removes** door and window placeholder nodes.
    5. Inserts Trellis-generated replacement GLBs at the correct transforms.
    6. Applies CLIP-selected wall textures to wall meshes.
    7. Merges the roof mesh at ceiling height.
    8. Exports the combined scene.

    Parameters
    ----------
    json_path : str
        Path to the pipeline ``output.json``.
    output_path : str
        Where to write the combined GLB.
    data : dict or None
        Pre-loaded JSON data.  If *None*, loaded from *json_path*.

    Returns
    -------
    str
        Absolute path of the written GLB file.
    """
    _t_assemble_start = time.perf_counter()
    _step_times: list = []

    json_path = os.path.abspath(json_path)
    base_dir = os.path.dirname(json_path)

    if data is None:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

    metadata = data.get("metadata", {})
    exterior_only = exterior_only or metadata.get("exterior_only", False)
    holodeck_glb = metadata.get("holodeck_glb")
    # If the stored path doesn't exist (recorded on a different machine),
    # try to recover it by anchoring on the 'holodeck' directory under the
    # repo root.
    if holodeck_glb and not os.path.isfile(holodeck_glb):
        _repo_root = str(Path(__file__).resolve().parents[1])
        _parts = holodeck_glb.replace('\\', '/').split('/')
        try:
            _idx = _parts.index('holodeck')
            _candidate = os.path.join(_repo_root, 'data', *_parts[_idx:])
            if os.path.isfile(_candidate):
                holodeck_glb = _candidate
        except ValueError:
            pass
    has_holodeck_glb = bool(holodeck_glb and os.path.isfile(holodeck_glb))

    output_scene = trimesh.Scene()

    # Compute mesh-derived boundary polygons for shape-conforming cuts.
    _t0 = time.perf_counter()
    boundary_map: Optional[Dict[int, Any]] = None
    if not shell_only and data.get("inserted_parts"):
        print("Computing part boundaries for shape-conforming cuts …")
        boundary_map = compute_part_boundaries(data, base_dir)
    _step_times.append(("Part boundaries", time.perf_counter() - _t0))

    # ------------------------------------------------------------------
    # A. Load and filter the original Holodeck GLB
    # ------------------------------------------------------------------
    _t0 = time.perf_counter()
    if has_holodeck_glb:
        print(f"Loading Holodeck GLB: {holodeck_glb}")
        source_scene = trimesh.load(holodeck_glb)
        if not isinstance(source_scene, trimesh.Scene):
            # Single mesh — wrap in a scene.
            source_scene = trimesh.Scene(geometry={"root": source_scene})

        # Collect IDs for classification.
        door_ids = [p["part"].get("name", "") for p in data.get("inserted_parts", [])
                     if p.get("opening_type") == "door"]
        window_ids = [p["part"].get("name", "") for p in data.get("inserted_parts", [])
                      if p.get("opening_type") == "window"]
        furniture_ids = [f.get("id", "") for f in data.get("existing_furniture", [])]

        cats = _classify_holodeck_nodes(source_scene, door_ids, window_ids, furniture_ids)
        print(f"  Node classification: "
              f"{len(cats['wall'])} wall, {len(cats['floor'])} floor, "
              f"{len(cats['door'])} door (remove), {len(cats['window'])} window (remove), "
              f"{len(cats['furniture'])} furniture (keep), {len(cats['other'])} other")

        # Keep everything except doors, windows, and walls.
        # Walls are dropped from the Holodeck GLB and rebuilt from
        # scaffold JSON in section A1 so that door/window openings
        # are properly boolean-subtracted.
        # shell_only drops furniture/other; flat_color drops interior walls,
        # furniture, and other — keeping only floors (exterior walls are
        # built separately from scaffold JSON in section A2).
        flat_color_mode = metadata.get("flat_color", False)
        if flat_color_mode:
            keep_nodes = cats["floor"]
        elif shell_only or exterior_only:
            keep_nodes = cats["floor"]
        else:
            keep_nodes = cats["floor"] + cats["furniture"] + cats["other"]
        for node_name in keep_nodes:
            transform, geom_name = source_scene.graph[node_name]
            if geom_name in source_scene.geometry:
                geom = source_scene.geometry[geom_name]
                mesh_copy = geom.copy()
                mesh_copy.apply_transform(transform)
                # Override per-room floor colors with a uniform color
                if node_name in cats["floor"]:
                    mesh_copy.visual = trimesh.visual.ColorVisuals(
                        mesh=mesh_copy,
                        face_colors=np.tile(
                            COLORS["floor"], (len(mesh_copy.faces), 1)
                        ),
                    )
                output_scene.add_geometry(mesh_copy, node_name=f"holo_{node_name}")

        print(f"  Preserved {len(keep_nodes)} nodes from Holodeck GLB")
    else:
        # No Holodeck GLB: build scaffold from JSON (like the standard path).
        print("No Holodeck GLB provided; building scaffold from JSON...")
        scaffold_meshes = build_scaffold(data, base_dir=base_dir, exterior_wall_thickness=exterior_wall_thickness, boundary_map=boundary_map)
        for i, sm in enumerate(scaffold_meshes):
            if len(sm.vertices) > 0:
                output_scene.add_geometry(sm, node_name=f"scaffold_{i}")
    _step_times.append(("A: Load/filter Holodeck GLB", time.perf_counter() - _t0))

    # ------------------------------------------------------------------
    # A1. Build interior walls from scaffold data (with openings cut)
    # ------------------------------------------------------------------
    _t0 = time.perf_counter()
    # Interior walls are built from the scaffold JSON rather than the
    # Holodeck GLB so that door/window openings are properly
    # boolean-subtracted.
    scaffold = data.get("scaffold", {})
    all_walls = scaffold.get("walls", [])
    int_walls = [w for w in all_walls if "exterior" not in w.get("id", "")]
    if not has_holodeck_glb and int_walls:
        # Without a Holodeck GLB, build_scaffold above already produced all
        # interior and exterior walls; rebuilding them here would duplicate
        # every wall as coincident geometry (z-fighting).
        print(f"  Skipping wall rebuild ({len(int_walls)} interior walls "
              "already built by build_scaffold)")
        int_walls = []
    elif exterior_only and int_walls:
        print(f"  Skipping {len(int_walls)} interior wall meshes (exterior_only mode)")
        int_walls = []
    if int_walls:
        print(f"Building {len(int_walls)} interior wall meshes (with openings) …")
        int_material_cache: MaterialCache = {}
        int_ref_material = first_wall_reference_material(int_walls, base_dir=base_dir)
        int_uv_scales = compute_global_uv_scales(int_walls, int_ref_material, uv_scale=wall_uv_scale)
        int_wall_openings = {} if shell_only else collect_wall_openings(data.get("cuts", []))
        if boundary_map and int_wall_openings:
            enrich_openings_with_boundaries(
                int_wall_openings, data.get("cuts", []), boundary_map,
            )

        for wall in int_walls:
            key = wall_key(wall)
            m = _build_wall_mesh(
                wall,
                int_wall_openings.get(key),
                base_dir=base_dir,
                material_cache=int_material_cache,
                global_uv_scales=int_uv_scales,
            )
            if len(m.vertices) > 0:
                if has_holodeck_glb:
                    swap_yz_and_flip_winding(m)
                output_scene.add_geometry(m, node_name=f"int_wall_{wall['id']}")

        print(f"  Added {len(int_walls)} interior wall meshes")
    _step_times.append(("A1: Interior walls", time.perf_counter() - _t0))

    # ------------------------------------------------------------------
    # A2. Build exterior walls from scaffold data
    # ------------------------------------------------------------------
    _t0 = time.perf_counter()
    # Build textured exterior wall slabs from the scaffold JSON so the
    # building has a visible exterior skin.
    ext_walls = [w for w in all_walls if "exterior" in w.get("id", "")]
    if not has_holodeck_glb:
        # Already built by build_scaffold in section A (see note in A1).
        ext_walls = []
    if ext_walls:
        print(f"Building {len(ext_walls)} exterior wall meshes …")

        ext_material_cache: MaterialCache = {}
        ext_ref_material = first_wall_reference_material(ext_walls, base_dir=base_dir)
        ext_uv_scales = compute_global_uv_scales(ext_walls, ext_ref_material, uv_scale=wall_uv_scale)
        ext_wall_openings = {} if shell_only else collect_wall_openings(data.get("cuts", []))
        if boundary_map and ext_wall_openings:
            enrich_openings_with_boundaries(
                ext_wall_openings, data.get("cuts", []), boundary_map,
            )

        ext_meshes = _build_exterior_walls_and_connectors(
            ext_walls, ext_wall_openings,
            exterior_wall_thickness=exterior_wall_thickness,
            base_dir=base_dir,
            material_cache=ext_material_cache,
            global_uv_scales=ext_uv_scales,
            override_thickness=exterior_wall_thickness if has_holodeck_glb else None,
            swap_yz=has_holodeck_glb,
        )
        for i, m in enumerate(ext_meshes):
            output_scene.add_geometry(m, node_name=f"ext_{i}")

        print(f"  Added {len(ext_meshes)} exterior wall meshes")
    _step_times.append(("A2: Exterior walls", time.perf_counter() - _t0))

    # ------------------------------------------------------------------
    # B. Place Trellis-generated replacement parts
    # ------------------------------------------------------------------
    _t0 = time.perf_counter()
    inserted = data.get("inserted_parts", [])
    if inserted and not shell_only:
        print("Placing Trellis replacement parts …")
        parts = place_parts(data, base_dir)
        for i, (part_mesh, entry) in enumerate(parts):
            # Parts are placed in scaffold Z-up coords by _transform_part.
            # The Holodeck scene is Y-up, so swap Y↔Z (same as exterior
            # walls and roof).
            if has_holodeck_glb:
                swap_yz_and_flip_winding(part_mesh)
            name = entry.get("part", {}).get("name", f"part_{i}")
            output_scene.add_geometry(part_mesh, node_name=f"trellis_{name}_{i}")
        print(f"  Placed {len(parts)} replacement parts")
    else:
        print("  No replacement parts to place")
    _step_times.append(("B: Trellis parts", time.perf_counter() - _t0))

    # ------------------------------------------------------------------
    # C. Merge the roof mesh
    # ------------------------------------------------------------------
    _t0 = time.perf_counter()
    roof_data = data.get("roof", {})
    roof_outer, roof_inner = _build_roof_trimesh(roof_data, base_dir=base_dir)
    if roof_outer is not None and len(roof_outer.vertices) > 0:
        # The roof is generated in the scaffold coordinate system where Z
        # is vertical.  The Holodeck GLB uses Y-up.  If we loaded a
        # Holodeck GLB, swap the roof from Z-up to Y-up.
        if has_holodeck_glb:
            swap_yz_and_flip_winding(roof_outer)
            swap_yz_and_flip_winding(roof_inner)

        output_scene.add_geometry(roof_outer, node_name="roof")
        output_scene.add_geometry(roof_inner, node_name="roof_inner")
        print(f"  Added roof: {len(roof_outer.vertices)} verts, {len(roof_outer.faces)} faces (+ inner)")
    else:
        print("  No roof mesh to add")
    _step_times.append(("C: Roof mesh", time.perf_counter() - _t0))

    # ------------------------------------------------------------------
    # C2. Place pre-cut roof ornaments
    # ------------------------------------------------------------------
    _t0 = time.perf_counter()
    if not shell_only:
        ornaments = place_roof_ornaments(data, base_dir)
        for i, mesh in enumerate(ornaments):
            if has_holodeck_glb:
                swap_yz_and_flip_winding(mesh)
            output_scene.add_geometry(mesh, node_name=f"roof_ornament_{i}")
        if ornaments:
            print(f"  Added {len(ornaments)} roof ornament mesh(es)")
    _step_times.append(("C2: Roof ornaments", time.perf_counter() - _t0))

    # ------------------------------------------------------------------
    # E. Normalize and export
    # ------------------------------------------------------------------
    _t0 = time.perf_counter()
    normalize_scene_to_unit_bounds(output_scene)
    _step_times.append(("E: Normalize", time.perf_counter() - _t0))

    _t0 = time.perf_counter()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    output_scene.export(output_path)
    _step_times.append(("E: Export GLB", time.perf_counter() - _t0))

    _t_total = time.perf_counter() - _t_assemble_start
    print(f"\n✓ Holodeck scene exported to: {output_path}")
    print("\n" + "=" * 50)
    print("assemble_from_holodeck timing")
    print("=" * 50)
    for name, dt in _step_times:
        print(f"  {name:<40s} {dt:7.2f}s")
    print(f"  {'TOTAL':<40s} {_t_total:7.2f}s")
    print("=" * 50)
    return output_path


# ===================================================================
# CLI
# ===================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Assemble GLB parts + scaffold into a combined scene.glb"
    )
    parser.add_argument(
        "-i", "--input", required=True,
        help="Path to output.json from the pipeline",
    )
    parser.add_argument(
        "-o", "--output", default=None,
        help="Output GLB path (default: <input_dir>/scene.glb)",
    )
    parser.add_argument(
        "--no-scaffold", action="store_true",
        help="Omit walls / floors / ceilings",
    )
    parser.add_argument(
        "--no-parts", action="store_true",
        help="Omit generated GLB parts",
    )
    parser.add_argument(
        "--shell-only", action="store_true",
        help="Export only wall massing + roof + floor (no openings or parts)",
    )

    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)

    assemble(
        args.input,
        args.output,
        include_scaffold=not args.no_scaffold,
        include_parts=not args.no_parts,
        shell_only=args.shell_only,
    )


if __name__ == "__main__":
    main()
