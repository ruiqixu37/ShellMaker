"""
Texture loading, PBR material creation, planar UV assignment, and visual
application helpers shared across the scene assembly pipeline.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh
from trimesh.visual.texture import TextureVisuals

logger = logging.getLogger(__name__)

Material = trimesh.visual.material.Material
MaterialCache = Dict[Tuple[str, ...], Material]


# ===================================================================
# Asset path / texture loading
# ===================================================================

def resolve_asset_path(path: Optional[str], base_dir: Optional[str]) -> Optional[str]:
    """Return an absolute path for *path*, resolved against *base_dir*.

    When *path* is absolute but the file does not exist, fall back to
    searching for the ``data/wall_textures/textures/...`` suffix relative to
    the repo root.  This handles JSON files whose texture paths were recorded
    on a different machine with a different prefix.
    """
    if not path:
        return None
    if os.path.isabs(path):
        if os.path.exists(path):
            return path
        # Try to recover by finding a known anchor in the path and re-rooting
        # it at the repo root (two levels above this file).
        _repo_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), '..', '..', '..')
        )
        parts = path.replace('\\', '/').split('/')
        # Anchor on 'wall_textures' or 'roof_textures'; step back one to
        # include the preceding 'data/' directory in the candidate path.
        for anchor in ('wall_textures', 'roof_textures'):
            try:
                idx = parts.index(anchor)
            except ValueError:
                continue
            start = max(idx - 1, 0)
            candidate = os.path.join(_repo_root, *parts[start:])
            if os.path.exists(candidate):
                return candidate
        return path  # return original; caller handles missing file
    if base_dir:
        return os.path.join(base_dir, path)
    return path


def texture_cache_key(
    diffuse: Optional[str],
    normal_map: Optional[str],
    roughness: Optional[str],
) -> Tuple[str, ...]:
    return tuple(p or "" for p in (diffuse, normal_map, roughness))


def _load_exr_as_pil(path: str):
    """Load an EXR file via OpenCV and return a PIL Image (uint8 RGB)."""
    import cv2
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    from PIL import Image
    # Convert BGR(A) float32 → RGB uint8
    if img.ndim == 3 and img.shape[2] >= 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = np.clip(img * 255, 0, 255).astype(np.uint8) if img.dtype == np.float32 else img
    return Image.fromarray(img)


def load_texture_image(
    path: Optional[str],
    *,
    log_missing: bool = False,
    log_fail: bool = False,
):
    """Load a texture image from *path*, returning ``None`` on failure."""
    if not path:
        return None
    if not os.path.exists(path):
        if log_missing:
            logger.info("Texture path does not exist: %s", path)
        return None
    if os.path.splitext(path)[1].lower() == ".exr":
        try:
            return _load_exr_as_pil(path)
        except Exception:
            if log_fail:
                logger.info("EXR texture load failed, skipping: %s", path)
            return None
    try:
        from PIL import Image
        return Image.open(path)
    except Exception:
        if log_fail:
            logger.info("Texture load failed, skipping: %s", path)
        return None


def create_material_from_maps(
    diffuse_tex,
    normal_tex,
    rough_tex,
    *,
    allow_empty_simple: bool = False,
) -> Optional[Material]:
    """Create a PBR (or Simple) material from loaded texture images."""
    material_cls = getattr(trimesh.visual.material, "PBRMaterial", None)
    if material_cls is not None:
        kwargs: Dict[str, Any] = {
            "metallicFactor": 0.0,
            "roughnessFactor": 0.5,
        }
        if diffuse_tex is not None:
            kwargs["baseColorTexture"] = diffuse_tex
        if normal_tex is not None:
            kwargs["normalTexture"] = normal_tex
        if rough_tex is not None:
            kwargs["metallicRoughnessTexture"] = rough_tex
        return material_cls(**kwargs)
    if diffuse_tex is not None or allow_empty_simple:
        return trimesh.visual.material.SimpleMaterial(image=diffuse_tex)
    return None


def resolve_and_load_material(
    textures: Optional[Dict[str, str]],
    *,
    base_dir: Optional[str] = None,
    material_cache: Optional[MaterialCache] = None,
    log_missing: bool = False,
    log_fail: bool = False,
    allow_empty_simple: bool = False,
    log_created: bool = False,
) -> Optional[Material]:
    """Resolve texture paths, load images, and create a PBR material.

    Handles caching when *material_cache* is provided.
    """
    if not textures:
        return None

    diffuse = resolve_asset_path(textures.get("diffuse"), base_dir)
    normal_map = resolve_asset_path(textures.get("normal"), base_dir)
    roughness = resolve_asset_path(textures.get("roughness"), base_dir)
    cache_key = texture_cache_key(diffuse, normal_map, roughness)

    if material_cache is not None:
        cached = material_cache.get(cache_key)
        if cached is not None:
            return cached

    diffuse_tex = load_texture_image(diffuse, log_missing=log_missing, log_fail=log_fail)
    normal_tex = load_texture_image(normal_map, log_missing=log_missing, log_fail=log_fail)
    rough_tex = load_texture_image(roughness, log_missing=log_missing, log_fail=log_fail)
    material = create_material_from_maps(
        diffuse_tex, normal_tex, rough_tex,
        allow_empty_simple=allow_empty_simple,
    )

    if log_created and material is not None:
        if isinstance(material, trimesh.visual.material.SimpleMaterial):
            logger.info("Created SimpleMaterial for wall (diffuse=%s)", diffuse_tex)
        else:
            logger.info(
                "Created PBRMaterial for wall (textures: %s)",
                ", ".join(
                    k for k, v in {
                        "diffuse": diffuse_tex,
                        "normal": normal_tex,
                        "roughness": rough_tex,
                    }.items()
                    if v is not None
                ),
            )

    if material_cache is not None and material is not None:
        material_cache[cache_key] = material

    return material


def solid_pbr_material(
    color: Tuple[int, ...],
) -> Material:
    """Create a 1x1 solid-colour PBR material.

    This ensures floor / ceiling meshes carry the same visual type
    (TextureVisuals with a PBRMaterial) as textured walls, so that
    ``trimesh.util.concatenate`` can merge them without crashing on a
    ``None`` emissive texture.
    """
    from PIL import Image

    base = Image.new("RGBA", (1, 1), tuple(int(c) for c in color[:4]))
    emissive = Image.new("RGB", (1, 1), (0, 0, 0))

    material_cls = getattr(trimesh.visual.material, "PBRMaterial", None)
    if material_cls is not None:
        return material_cls(
            baseColorTexture=base,
            emissiveTexture=emissive,
            metallicFactor=0.0,
            roughnessFactor=0.5,
        )
    return trimesh.visual.material.SimpleMaterial(image=base)


# ===================================================================
# UV scale computation
# ===================================================================

def compute_uv_scales_from_dims(
    wall_length: float,
    wall_height: float,
    material: Optional[Material],
) -> Tuple[float, float]:
    """Return ``(len_uv_scale, z_uv_scale)`` for aspect-correct tiling."""
    tex_aspect = 1.0
    if material is not None:
        base_tex = getattr(material, "baseColorTexture", None)
        if base_tex is not None and hasattr(base_tex, "size"):
            tex_aspect = base_tex.size[0] / base_tex.size[1]

    if wall_height <= wall_length:
        z_uv_scale = wall_height
        len_uv_scale = wall_height * tex_aspect
    else:
        len_uv_scale = wall_length
        z_uv_scale = wall_length / tex_aspect
    return (len_uv_scale, z_uv_scale)


def first_wall_reference_material(
    walls: List[Dict],
    *,
    base_dir: Optional[str],
) -> Optional[Material]:
    """Create a reference wall material from the first wall's diffuse map."""
    if not walls:
        return None

    textures = walls[0].get("textures")
    if not textures:
        return None

    diffuse = resolve_asset_path(textures.get("diffuse"), base_dir)
    img = load_texture_image(diffuse)
    if img is None:
        return None

    material_cls = getattr(trimesh.visual.material, "PBRMaterial", None)
    if material_cls is None:
        return None
    return material_cls(baseColorTexture=img)


def compute_global_uv_scales(
    walls: List[Dict],
    material: Optional[Material] = None,
    uv_scale: float = 1.0,
) -> Tuple[float, float]:
    """Compute UV scales from the largest wall area for consistent tiling.

    Parameters
    ----------
    uv_scale : float
        Multiplier applied to the computed scales.  Values > 1 make the
        texture tile more (appear smaller); values < 1 make it tile less
        (appear larger).
    """
    if not walls:
        return (1.0, 1.0)

    max_area = 0.0
    ref_length = 1.0
    ref_height = 1.0
    for wall in walls:
        wall_length = wall["end"] - wall["start"]
        wall_height = wall["height"]
        area = wall_length * wall_height
        if area > max_area:
            max_area = area
            ref_length = wall_length
            ref_height = wall_height

    len_s, z_s = compute_uv_scales_from_dims(ref_length, ref_height, material)
    return (len_s * uv_scale, z_s * uv_scale)


# ===================================================================
# Auto UV scale lookup from pre-computed FFT analysis
# ===================================================================

def load_texture_uv_scales(scales_path: str) -> Dict[str, float]:
    """Load pre-computed per-texture UV scale factors from a JSON file."""
    import json
    with open(scales_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_auto_uv_scale(
    texture_dir: Optional[str],
    scales: Dict[str, float],
) -> float:
    """Look up the auto UV scale for a texture directory.

    Extracts the ``.blend`` folder name from *texture_dir* and looks it
    up in *scales*.  Returns ``1.0`` if not found.
    """
    if not texture_dir or not scales:
        return 1.0
    # texture_dir may be e.g. ".../brick_wall_001_4k.blend/textures" or
    # ".../brick_wall_001_4k.blend".  Walk up until we find *.blend.
    parts = os.path.normpath(texture_dir).split(os.sep)
    for part in reversed(parts):
        if part.endswith(".blend"):
            scale = scales.get(part, 1.0)
            logger.info("Auto UV scale for %s: %.3f", part, scale)
            return scale
    return 1.0


def get_wall_material(
    wall: Dict,
    base_dir: Optional[str],
    material_cache: Optional[MaterialCache],
) -> Optional[Material]:
    """Look up a wall's already-loaded material from the texture cache."""
    textures = wall.get("textures")
    if not textures or material_cache is None:
        return None

    diffuse = resolve_asset_path(textures.get("diffuse"), base_dir)
    normal_map = resolve_asset_path(textures.get("normal"), base_dir)
    roughness = resolve_asset_path(textures.get("roughness"), base_dir)
    key = texture_cache_key(diffuse, normal_map, roughness)
    return material_cache.get(key)


# ===================================================================
# Planar-UV assignment
# ===================================================================

def assign_planar_uvs(
    mesh: trimesh.Trimesh,
    wall_type: str,
    uv_scales: Tuple[float, float] = (1.0, 1.0),
    *,
    skirt_mode: bool = False,
) -> np.ndarray:
    """Compute world-space planar UVs for every vertex of *mesh*.

    *uv_scales* is ``(u_scale, v_scale)`` — the world-space distance
    that maps to one full UV repeat along the horizontal (along-wall)
    and vertical (Z) axes respectively.

    The *wall_type* hint (``"vertical"`` or ``"horizontal"``) sets the
    **preferred** projection for the main wall face, but each face's
    actual normal is inspected so that top/bottom caps and side caps
    get an appropriate projection instead of collapsed UVs.

    When *skirt_mode* is True (used for roof meshes), horizontal/sloped
    faces use XY projection, and vertical (skirt) faces anchor to XY
    UVs with a dz shift for vertical variation.

    Vertices are unshared so that a vertex at a face-type boundary
    can receive different UVs for each face it belongs to.  The mesh
    is modified **in-place**.
    """
    u_scale, v_scale = uv_scales
    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)

    if len(faces) == 0:
        if skirt_mode:
            return np.column_stack([verts[:, 0] / u_scale,
                                    verts[:, 1] / u_scale])
        if wall_type == "vertical":
            return np.column_stack([verts[:, 1] / u_scale,
                                    verts[:, 2] / v_scale])
        return np.column_stack([verts[:, 0] / u_scale,
                                verts[:, 2] / v_scale])

    # Unshare vertices so each face can have independent UVs.
    new_verts = verts[faces.ravel()].reshape(-1, 3)
    new_faces = np.arange(len(new_verts), dtype=int).reshape(-1, 3)

    # Per-face normals.
    v0 = new_verts[new_faces[:, 0]]
    v1 = new_verts[new_faces[:, 1]]
    v2 = new_verts[new_faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths = np.where(lengths < 1e-12, 1.0, lengths)
    normals = normals / lengths

    uv = np.empty((len(new_verts), 2), dtype=float)

    # Pre-compute per-coplanar-group z_top for skirt_mode vertical faces.
    # Two faces are coplanar when they share the same (rounded) normal and
    # the same signed distance to the origin.  Using a per-face z_top
    # causes UV discontinuities along the shared edge of coplanar triangles
    # that have different vertex z-ranges.
    _plane_z_top: dict = {}  # (normal_key, d_key) -> z_top
    if skirt_mode:
        _EPS = 0.02
        for fi in range(len(new_faces)):
            anz = abs(normals[fi, 2])
            if anz < 0.5:
                # Vertical face — compute plane key.
                nk = (round(normals[fi, 0] / _EPS),
                      round(normals[fi, 1] / _EPS),
                      round(normals[fi, 2] / _EPS))
                d = float(np.dot(normals[fi], new_verts[new_faces[fi, 0]]))
                dk = round(d / _EPS)
                key = (nk, dk)
                z_max = float(np.max(new_verts[new_faces[fi], 2]))
                if key in _plane_z_top:
                    _plane_z_top[key] = max(_plane_z_top[key], z_max)
                else:
                    _plane_z_top[key] = z_max

    for fi in range(len(new_faces)):
        idx = new_faces[fi]
        anx, any_, anz = abs(normals[fi, 0]), abs(normals[fi, 1]), abs(normals[fi, 2])

        if skirt_mode:
            if anz >= 0.5:
                # Horizontal / sloped face -> XY projection.
                uv[idx, 0] = new_verts[idx, 0] / u_scale
                uv[idx, 1] = new_verts[idx, 1] / u_scale
            else:
                # Vertical face (skirt): anchor to XY with dz shift.
                # Use the coplanar-group z_top so that all triangles
                # on the same plane share a consistent dz reference.
                nk = (round(normals[fi, 0] / _EPS),
                      round(normals[fi, 1] / _EPS),
                      round(normals[fi, 2] / _EPS))
                d = float(np.dot(normals[fi], new_verts[new_faces[fi, 0]]))
                dk = round(d / _EPS)
                z_top = _plane_z_top[(nk, dk)]
                dz = new_verts[idx, 2] - z_top
                if anx >= any_:
                    uv[idx, 0] = (new_verts[idx, 0] + dz) / u_scale
                    uv[idx, 1] = new_verts[idx, 1] / u_scale
                else:
                    uv[idx, 0] = new_verts[idx, 0] / u_scale
                    uv[idx, 1] = (new_verts[idx, 1] + dz) / u_scale
        else:
            if anz >= anx and anz >= any_:
                # Face is mostly horizontal (top/bottom) -> project onto XY.
                uv[idx, 0] = new_verts[idx, 0] / u_scale
                uv[idx, 1] = new_verts[idx, 1] / u_scale
            elif anx >= any_:
                # Normal points in X -> visible axes are Y and Z.
                uv[idx, 0] = new_verts[idx, 1] / u_scale
                uv[idx, 1] = new_verts[idx, 2] / v_scale
            else:
                # Normal points in Y -> visible axes are X and Z.
                uv[idx, 0] = new_verts[idx, 0] / u_scale
                uv[idx, 1] = new_verts[idx, 2] / v_scale

    mesh.vertices = new_verts
    mesh.faces = new_faces
    return uv


def assign_roof_planar_uvs(
    mesh: trimesh.Trimesh,
    uv_scale: float = 5.0,
) -> np.ndarray:
    """Compute world-space planar UVs for roof mesh vertices.

    Delegates to ``assign_planar_uvs`` with ``skirt_mode=True`` so that
    vertical (skirt) faces get a dz shift for seam-aligned variation.
    """
    return assign_planar_uvs(
        mesh, "horizontal",
        uv_scales=(uv_scale, uv_scale),
        skirt_mode=True,
    )


def assign_flat_roof_quad_uvs(
    mesh: trimesh.Trimesh,
    polygon_2d: np.ndarray,
    uv_scale: float = 5.0,
    min_rect_area: float = 0.5,
) -> np.ndarray:
    """Compute polygon-conforming quad UVs for flat roof faces.

    Decomposes the 2D polygon footprint into axis-aligned rectangles,
    then for each horizontal face assigns UVs origin-aligned to the
    containing rectangle so that textures tile naturally within it.

    Non-horizontal faces (skirt / bottom cap) get standard XY projection
    with dz shift.
    """
    from shapely.geometry import Polygon as SPoly, Point as SPoint
    from ..roof.subdivision import subdivide_polygon_by_rectangles

    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)

    if len(faces) == 0:
        return np.column_stack([verts[:, 0] / uv_scale,
                                verts[:, 1] / uv_scale])

    # Unshare vertices so each face can have independent UVs.
    new_verts = verts[faces.ravel()].reshape(-1, 3)
    new_faces = np.arange(len(new_verts), dtype=int).reshape(-1, 3)

    # Per-face normals.
    v0 = new_verts[new_faces[:, 0]]
    v1 = new_verts[new_faces[:, 1]]
    v2 = new_verts[new_faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths = np.where(lengths < 1e-12, 1.0, lengths)
    normals = normals / lengths

    # Decompose polygon into rectangles.
    poly_closed = polygon_2d
    if np.linalg.norm(polygon_2d[0] - polygon_2d[-1]) > 1e-8:
        poly_closed = np.vstack([polygon_2d, polygon_2d[0]])

    rects = subdivide_polygon_by_rectangles(poly_closed, min_area=min_rect_area)

    # Build Shapely polygons for each rectangle.
    rect_infos = []
    for r in rects:
        rp = np.asarray(r["polygon"])
        sp = SPoly(rp)
        if sp.is_valid and sp.area > 1e-10:
            rect_infos.append((sp, sp.bounds))  # bounds = (minx, miny, maxx, maxy)

    uv = np.empty((len(new_verts), 2), dtype=float)

    for fi in range(len(new_faces)):
        idx = new_faces[fi]
        anx = abs(normals[fi, 0])
        any_ = abs(normals[fi, 1])
        anz = abs(normals[fi, 2])

        if anz >= 0.5 and rect_infos:
            # Horizontal face — assign UVs origin-aligned to containing rect.
            centroid_xy = new_verts[idx].mean(axis=0)[:2]
            pt = SPoint(centroid_xy[0], centroid_xy[1])

            best_rect = None
            best_dist = float("inf")
            for sp, bounds in rect_infos:
                if sp.contains(pt):
                    best_rect = bounds
                    break
                d = sp.distance(pt)
                if d < best_dist:
                    best_dist = d
                    best_rect = bounds

            if best_rect is not None:
                minx, miny = best_rect[0], best_rect[1]
                uv[idx, 0] = (new_verts[idx, 0] - minx) / uv_scale
                uv[idx, 1] = (new_verts[idx, 1] - miny) / uv_scale
            else:
                uv[idx, 0] = new_verts[idx, 0] / uv_scale
                uv[idx, 1] = new_verts[idx, 1] / uv_scale
        elif anz >= 0.5:
            # Horizontal, no rects available: plain XY.
            uv[idx, 0] = new_verts[idx, 0] / uv_scale
            uv[idx, 1] = new_verts[idx, 1] / uv_scale
        else:
            # Vertical face (skirt / bottom cap).
            z_top = float(np.max(new_verts[idx, 2]))
            dz = new_verts[idx, 2] - z_top
            if anx >= any_:
                uv[idx, 0] = (new_verts[idx, 0] + dz) / uv_scale
                uv[idx, 1] = new_verts[idx, 1] / uv_scale
            else:
                uv[idx, 0] = new_verts[idx, 0] / uv_scale
                uv[idx, 1] = (new_verts[idx, 1] + dz) / uv_scale

    mesh.vertices = new_verts
    mesh.faces = new_faces
    return uv


def apply_visual(
    mesh: trimesh.Trimesh,
    material: Optional[Material],
    *,
    wall_type: Optional[str] = None,
    uv_scales: Optional[Tuple[float, float]] = None,
    fallback_color: Tuple[int, ...] = (178, 178, 191, 255),
    use_roof_uvs: bool = False,
    roof_uv_scale: float = 5.0,
) -> None:
    """Assign textured UVs or a flat colour fallback to *mesh*."""
    if material is not None:
        if use_roof_uvs:
            uv = assign_roof_planar_uvs(mesh, uv_scale=roof_uv_scale)
        else:
            uv = assign_planar_uvs(mesh, wall_type or "horizontal",
                                   uv_scales=uv_scales or (1.0, 1.0))
        mesh.visual = TextureVisuals(uv=uv, material=material)
    else:
        mesh.visual.face_colors = np.tile(fallback_color, (len(mesh.faces), 1))
