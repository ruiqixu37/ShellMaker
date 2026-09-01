"""
High-level roof generator with ``roof_mode`` support.

Two generation modes are available:

``"whole"``
    Treat the entire floor-plan outline as **one piece** and generate a
    single large roof (flat / hip / gable).  Complex (concave) outlines
    use the straight-skeleton height-field for hip roofs, or a
    Shapely-clipped OBB approach for gable/flat.

``"subdivided"``
    Decompose the floor-plan outline into axis-aligned rectangular
    sub-regions via greedy largest-inscribed-rectangle decomposition,
    generate an independent roof for each sub-region, and merge them into
    one mesh.

Both modes finish with :func:`mesh_cleanup.clean_roof_mesh` to guarantee
the output has no self-intersecting faces.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

from ..utils.geometry import (
    is_simple_polygon as _is_simple_polygon,
    polygon_to_region as _polygon_to_region,
)
from .skeleton import (
    extract_floor_polygons,
    skeleton_to_roof_mesh,
)
from .roof_types import generate_roof_for_region, ROOF_GENERATORS, _auto_overhang, _oriented_bbox
from .roof_utils import (
    _merge_meshes,
    _select_roof_type,
    _triangulate_gap_at_z,
    _generate_whole_gable_roof,
)
from .subdivision import subdivide_polygon_by_rectangles
from .mesh_cleanup import clean_roof_mesh, boolean_merge_roof_cycles


# ============================================================================
# Soffit helper — closes the gap between eave overhang and wall polygon
# ============================================================================

def _add_soffit_to_roof(
    mesh: Dict,
    wall_poly: np.ndarray,
    base_z: float,
) -> Dict:
    """Append horizontal soffit faces at *base_z* under the eave overhang.

    The eave footprint is read from ``mesh["_eave_poly_2d"]`` (set by
    every roof-type generator).  The soffit fills the Shapely
    ``difference(eave, wall)`` at the given Z elevation, enclosing the
    underside of the overhang.
    """
    from shapely.geometry import Polygon as SPoly

    eave_2d = mesh.pop("_eave_poly_2d", None)
    if eave_2d is None or len(eave_2d) < 3:
        return mesh

    wall_pts = np.asarray(wall_poly)
    if np.linalg.norm(wall_pts[0] - wall_pts[-1]) < 1e-8:
        wall_pts = wall_pts[:-1]
    if len(wall_pts) < 3:
        return mesh

    eave_sp = SPoly(eave_2d)
    if not eave_sp.is_valid:
        eave_sp = eave_sp.buffer(0)
    wall_sp = SPoly(wall_pts)
    if not wall_sp.is_valid:
        wall_sp = wall_sp.buffer(0)

    gap = eave_sp.difference(wall_sp)
    if gap.is_empty or gap.area < 1e-6:
        return mesh

    soffit_meshes = _triangulate_gap_at_z(gap, base_z)
    if not soffit_meshes:
        return mesh

    merged = _merge_meshes([mesh] + soffit_meshes)
    merged["type"] = mesh.get("type", "unknown")
    return merged


# ============================================================================
# Main generator class
# ============================================================================

class RoofGenerator:
    """Generate roof meshes from an occupancy grid.

    Parameters
    ----------
    pitch_angle : float
        Default roof pitch in degrees (0 = flat, 45 = steep).
    overhang : float or None
        Eave overhang distance in metres.  ``None`` → automatically
        computed per region: a base of ~8 % of the bounding-box
        half-width (clamped to 0.3 – 1.5 m), then sampled uniformly
        from [base, 4 × base] for natural variation.
    default_type : str or None
        Force all sub-roofs to a single type.  ``None`` → auto-select.
    seed : int or None
        Random seed for reproducibility.
    roof_mode : str or None
        ``"whole"`` — one big roof over the entire outline.
        ``"subdivided"`` — greedy rectangle decomposition + per-region roofs.
        ``None`` — defaults to ``"subdivided"``.
    roof_shape : str or None
        Controls the roof footprint (applies to *whole* mode only).
        ``"bbox"`` — use the oriented bounding box as the footprint;
        adds soffit faces to bridge the gap to the actual wall outline.
        ``"conformal"`` — follow the actual floor-plan outline.
        ``None`` — conformal behavior, with an OBB fast path for
        near-rectangular outlines.
    """

    VALID_TYPES = list(ROOF_GENERATORS.keys())
    VALID_MODES = ("whole", "subdivided")
    VALID_SHAPES = ("bbox", "conformal", None)

    def __init__(
        self,
        pitch_angle: float = 30.0,
        overhang: Optional[float] = None,
        default_type: Optional[str] = None,
        seed: Optional[int] = None,
        roof_mode: Optional[str] = None,
        roof_shape: Optional[str] = None,
    ):
        self.pitch_angle = pitch_angle
        self.overhang = overhang
        self.default_type = default_type
        self.seed = seed
        # Callers (e.g. the pipeline) forward CLI values verbatim, so None
        # must normalise to the default here — the cleanup step compares
        # against the literal mode string.
        self.roof_mode = roof_mode or "subdivided"
        self.roof_shape = roof_shape

    def _resolve_overhang(self, poly: np.ndarray) -> float:
        """Return a concrete overhang value for *poly*.

        If ``self.overhang`` is a float, return it directly.  If ``None``
        (auto), compute it from the polygon's OBB half-width, using a
        deterministic per-polygon seed derived from ``self.seed`` and the
        polygon centroid.
        """
        if self.overhang is not None:
            return self.overhang
        pts = poly if np.linalg.norm(poly[0] - poly[-1]) > 1e-8 else poly[:-1]
        obb = _oriented_bbox(pts)
        center = obb["center"]
        oh_seed = (
            hash((self.seed, round(float(center[0]), 4),
                  round(float(center[1]), 4))) & 0xFFFFFFFF
            if self.seed is not None else None
        )
        return _auto_overhang(obb["half_width"], seed=oh_seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        occupancy_grid: np.ndarray,
        cell_size: float = 1.0,
        base_z: float = 3.0,
        roof_type: Optional[str] = None,
        roof_mode: Optional[str] = None,
        roof_shape: Optional[str] = None,
        debug_dir: Optional[str] = None,
    ) -> Dict:
        """Generate the full roof from an occupancy grid.

        Parameters
        ----------
        occupancy_grid : 2-D binary array (1 = occupied).
        cell_size : metres per grid cell.
        base_z : Z elevation of the roof base (= wall height / ceiling).
        roof_type : Override roof type for *all* outlines.  ``None`` uses
            ``self.default_type`` or auto-detection.
        roof_mode : ``"whole"`` | ``"subdivided"`` | ``None``.
            Overrides ``self.roof_mode`` if given.
        roof_shape : ``"bbox"`` | ``"conformal"`` | ``None``.
            Overrides ``self.roof_shape`` if given.
        debug_dir : If given, save intermediate debug artefacts.

        Returns
        -------
        A roof dict with ``vertices``, ``faces``, metadata, and cleanup info.
        """
        effective_type = roof_type or self.default_type
        effective_mode = roof_mode or self.roof_mode
        effective_shape = roof_shape or self.roof_shape

        # Step 1: extract simplified floor-plan polygons
        polygons = extract_floor_polygons(
            occupancy_grid, cell_size=cell_size, debug_dir=debug_dir,
        )

        # Optional debug visualisation
        if debug_dir:
            self._debug_skeleton(occupancy_grid, cell_size, debug_dir)

        # Step 2: dispatch to the appropriate mode
        if effective_mode == "whole":
            result = self._generate_mode_whole(
                polygons, effective_type, base_z, cell_size,
                roof_shape=effective_shape,
            )
        else:
            result = self._generate_mode_subdivided(
                polygons, effective_type, base_z, cell_size,
            )

        # Step 3: clean the final mesh (weld, repair, resolve intersections).
        # SI resolution only applies to whole-mode bbox roofs.  Skip it for
        # conformal / None shapes (skeleton-based meshes — valley
        # intersections are inherent to hip roofs on concave polygons) and
        # for subdivided mode (adjacent sub-roofs intentionally overlap at
        # their overhanging eaves; removing those faces creates unwanted
        # openings).
        resolve_si = (effective_shape == "bbox") and (effective_mode == "whole")
        result = clean_roof_mesh(result, resolve_intersections=resolve_si)

        return result

    def generate_single_polygon(
        self,
        polygon: np.ndarray,
        base_z: float = 3.0,
        roof_type: Optional[str] = None,
        roof_mode: Optional[str] = None,
        roof_shape: Optional[str] = None,
    ) -> Dict:
        """Generate a roof for an explicit polygon (bypasses grid extraction).

        ``polygon`` is an Nx2 array of (x, y) boundary vertices.
        """
        effective_type = roof_type or self.default_type
        effective_mode = roof_mode or self.roof_mode
        effective_shape = roof_shape or self.roof_shape

        poly = np.asarray(polygon)
        if np.linalg.norm(poly[0] - poly[-1]) < 1e-8:
            poly_closed = poly
        else:
            poly_closed = np.vstack([poly, poly[0]])

        if effective_mode == "whole":
            result = self._generate_whole_for_polygon(
                poly_closed, effective_type, base_z,
                roof_shape=effective_shape,
            )
            result["roof_mode"] = "whole"
        else:
            result = self._generate_subdivided_for_polygon(
                poly_closed, effective_type, base_z,
            )
            result["roof_mode"] = "subdivided"

        resolve_si = (effective_shape == "bbox") and (effective_mode == "whole")
        return clean_roof_mesh(result, resolve_intersections=resolve_si)

    def generate_from_polygons(
        self,
        polygons_2d: List[List[Tuple[float, float]]],
        cell_size: float = 1.0,
        base_z: float = 3.0,
        roof_type: Optional[str] = None,
        roof_mode: Optional[str] = None,
        roof_shape: Optional[str] = None,
        debug_dir: Optional[str] = None,
    ) -> Dict:
        """Generate a roof from a list of 2D floor polygons (Holodeck path).

        The polygons are unioned via Shapely, simplified, then processed
        according to ``roof_mode``.
        """
        from shapely.geometry import Polygon as ShapelyPolygon, MultiPolygon
        from shapely.errors import GEOSException
        from shapely.ops import unary_union

        effective_type = roof_type or self.default_type
        effective_mode = roof_mode or self.roof_mode
        effective_shape = roof_shape or self.roof_shape

        # Build Shapely polygons and union them.
        shapely_polys = []
        for coords in polygons_2d:
            if len(coords) < 3:
                continue
            try:
                sp = ShapelyPolygon(coords)
                if sp.is_valid and sp.area > 1e-6:
                    shapely_polys.append(sp)
            except (ValueError, GEOSException):
                continue

        if not shapely_polys:
            return {"vertices": [], "faces": [], "type": "empty", "sub_roofs": [],
                    "regions": [], "skeleton_data": []}

        merged = unary_union(shapely_polys)
        if isinstance(merged, MultiPolygon):
            geoms = list(merged.geoms)
        else:
            geoms = [merged]

        from ..utils.geometry import remove_collinear_vertices as _remove_collinear_vertices
        np_polygons: List[np.ndarray] = []
        for geom in geoms:
            coords = np.array(geom.exterior.coords)
            coords = _remove_collinear_vertices(coords)
            np_polygons.append(coords)

        # Dispatch to the appropriate mode.
        if effective_mode == "whole":
            result = self._generate_mode_whole(
                np_polygons, effective_type, base_z, cell_size,
                roof_shape=effective_shape,
            )
        else:
            result = self._generate_mode_subdivided(
                np_polygons, effective_type, base_z, cell_size,
            )

        resolve_si = (effective_shape == "bbox") and (effective_mode == "whole")
        return clean_roof_mesh(result, resolve_intersections=resolve_si)

    # ------------------------------------------------------------------
    # Mode: WHOLE — one big roof per polygon
    # ------------------------------------------------------------------

    def _generate_mode_whole(
        self,
        polygons: List[np.ndarray],
        effective_type: Optional[str],
        base_z: float,
        cell_size: float,
        roof_shape: Optional[str] = None,
    ) -> Dict:
        """Whole mode: treat each polygon as one piece → one roof."""
        sub_meshes: List[Dict] = []
        all_regions: List[Dict] = []
        skeleton_info: List[Dict] = []

        for poly in polygons:
            mesh = self._generate_whole_for_polygon(
                poly, effective_type, base_z, roof_shape=roof_shape,
            )
            sub_meshes.append(mesh)
            region = _polygon_to_region(poly)
            all_regions.append({
                "roof_type": mesh.get("type", "unknown"),
                "centroid": region["centroid"],
                "area": region["area"],
                "ridge": None,
                "strategy": "whole",
                "polygon": region["polygon"].tolist(),
            })
            skeleton_info.append({
                "outline": poly.tolist(),
                "ridges": [],
                "num_regions": 1,
                "strategy": "whole",
            })

        merged = _merge_meshes(sub_meshes)
        merged["regions"] = all_regions
        merged["skeleton_data"] = skeleton_info
        merged["roof_mode"] = "whole"
        return merged

    def _generate_whole_for_polygon(
        self,
        poly: np.ndarray,
        effective_type: Optional[str],
        base_z: float,
        roof_shape: Optional[str] = None,
    ) -> Dict:
        """Generate a single whole-polygon roof for *poly*.

        When ``roof_shape="bbox"``, the OBB rectangle is used as the
        roof footprint and soffit faces bridge the gap to the actual
        wall outline.  When ``"conformal"`` (or *None*), the roof
        follows the actual polygon outline.

        All non-bbox paths automatically add horizontal soffit faces at
        *base_z* to close the gap between the eave overhang and the
        wall polygon.
        """
        rtype = _select_roof_type(
            poly, preferred=effective_type, seed=self.seed,
        )
        resolved_overhang = self._resolve_overhang(poly)
        gen_kwargs = dict(
            pitch_angle=self.pitch_angle, overhang=resolved_overhang,
        )

        # --- bbox mode: already generates its own soffit skirt ---
        if roof_shape == "bbox":
            return self._generate_bbox_roof_with_skirt(poly, rtype, base_z)

        # Determine if the polygon is simple enough for the OBB-based
        # generators.  When the user explicitly requests "conformal",
        # always use the outline-following generators.
        simple = False if roof_shape == "conformal" else _is_simple_polygon(poly)

        # Flat roofs and simple polygons use the region-based generators
        # directly, regardless of type.
        if rtype == "flat" or simple:
            region = _polygon_to_region(poly)
            mesh = generate_roof_for_region(
                region, roof_type=rtype, base_z=base_z, **gen_kwargs,
            )

        # Complex polygon + hip/pyramid/half-hip → skeleton lifting
        elif rtype in ("hip", "pyramid", "half-hip"):
            mesh = self._conformal_hip_roof(
                poly, base_z, roof_shape, overhang=resolved_overhang,
            )

        # Complex polygon + gable → whole-gable generator
        elif rtype == "gable":
            mesh = _generate_whole_gable_roof(
                poly, base_z=base_z, **gen_kwargs,
            )

        else:
            # Unknown type → auto-select and use region-based generator
            region = _polygon_to_region(poly)
            rtype = _select_roof_type(poly, seed=self.seed)
            mesh = generate_roof_for_region(
                region, roof_type=rtype, base_z=base_z, **gen_kwargs,
            )

        # Flat roofs have a bottom cap that already encloses the volume;
        # adding soffit would create coplanar overlapping faces at base_z.
        if rtype == "flat":
            return mesh
        return _add_soffit_to_roof(mesh, poly, base_z)

    def _conformal_hip_roof(
        self,
        poly: np.ndarray,
        base_z: float,
        roof_shape: Optional[str] = None,
        overhang: Optional[float] = None,
    ) -> Dict:
        """Generate a conformal hip roof via straight-skeleton lifting."""
        raw = skeleton_to_roof_mesh(
            poly, base_z=base_z,
            pitch_angle=self.pitch_angle,
            overhang=overhang if overhang is not None else self.overhang,
        )

        # Fall back to boolean merge if the skeleton mesh has degenerate faces.
        has_degenerate = any(
            len(set(f)) < 3 for f in raw.get("faces", [])
        )
        if has_degenerate and roof_shape in ("conformal", None) and "cycle_vertices_3d" in raw:
            merged = boolean_merge_roof_cycles(
                raw["cycle_vertices_3d"], base_z,
            )
            if merged is not None:
                return merged

        return raw

    def _generate_bbox_roof_with_skirt(
        self,
        poly: np.ndarray,
        rtype: str,
        base_z: float,
    ) -> Dict:
        """Generate a bounding-box roof with soffit faces bridging to walls.

        1. Compute OBB of the floor-plan polygon.
        2. Generate the roof using the OBB rectangle as footprint.
        3. Compute the gap region = eave footprint − floor plan.
        4. Triangulate the gap at *base_z* as horizontal soffit faces.
        5. Merge roof + soffit into one mesh.

        The soffit closes the bottom of the roof where it extends beyond
        the actual wall outline, ensuring the building volume is enclosed.
        """
        from shapely.geometry import Polygon as SPoly
        from .roof_types import _oriented_bbox

        pts = poly if np.linalg.norm(poly[0] - poly[-1]) > 1e-8 else poly[:-1]

        # 1. OBB of the floor plan
        obb = _oriented_bbox(pts)
        obb_corners = obb["corners"]
        obb_closed = np.vstack([obb_corners, obb_corners[0]])
        obb_region = _polygon_to_region(obb_closed)

        # 2. Generate roof on the OBB rectangle
        resolved_overhang = self._resolve_overhang(poly)
        roof_mesh = generate_roof_for_region(
            obb_region, roof_type=rtype, base_z=base_z,
            pitch_angle=self.pitch_angle, overhang=resolved_overhang,
        )
        # Pop the eave metadata — bbox mode has its own soffit logic below.
        roof_mesh.pop("_eave_poly_2d", None)

        # 3. Compute gap = eave footprint − floor plan
        #    OBB-based generators put the first 4 vertices at the eave
        #    corners (including overhang).  Use those so the soffit
        #    aligns perfectly with the roof edge.
        roof_verts = roof_mesh.get("vertices", [])
        if len(roof_verts) >= 4:
            eave_2d = np.array([[v[0], v[1]] for v in roof_verts[:4]])
        else:
            eave_2d = obb_corners

        eave_sp = SPoly(eave_2d)
        if not eave_sp.is_valid:
            eave_sp = eave_sp.buffer(0)

        floor_sp = SPoly(pts)
        if not floor_sp.is_valid:
            floor_sp = floor_sp.buffer(0)

        gap = eave_sp.difference(floor_sp)

        # Flat roofs have a bottom cap that already encloses the volume;
        # adding soffit would create coplanar overlapping faces at base_z.
        if rtype == "flat" or gap.is_empty or gap.area < 1e-6:
            roof_mesh["type"] = f"{rtype}-bbox"
            return roof_mesh

        # 4. Triangulate gap at base_z → soffit faces
        soffit_meshes = _triangulate_gap_at_z(gap, base_z)

        # 5. Merge roof + soffit
        all_meshes = [roof_mesh] + soffit_meshes
        merged = _merge_meshes(all_meshes)
        merged["type"] = f"{rtype}-bbox"
        return merged

    # ------------------------------------------------------------------
    # Mode: SUBDIVIDED — decompose + per-region roof + merge
    # ------------------------------------------------------------------

    def _generate_mode_subdivided(
        self,
        polygons: List[np.ndarray],
        effective_type: Optional[str],
        base_z: float,
        cell_size: float,
    ) -> Dict:
        """Subdivided mode: decompose each polygon → per-region roof → merge."""
        sub_meshes: List[Dict] = []
        all_regions: List[Dict] = []
        skeleton_info: List[Dict] = []

        for poly in polygons:
            mesh, regions_meta, skel_meta = self._generate_subdivided_for_polygon(
                poly, effective_type, base_z, return_metadata=True,
            )
            sub_meshes.append(mesh)
            all_regions.extend(regions_meta)
            skeleton_info.append(skel_meta)

        merged = _merge_meshes(sub_meshes)
        merged["regions"] = all_regions
        merged["skeleton_data"] = skeleton_info
        merged["roof_mode"] = "subdivided"
        return merged

    def _generate_subdivided_for_polygon(
        self,
        poly: np.ndarray,
        effective_type: Optional[str],
        base_z: float,
        return_metadata: bool = False,
    ):
        """Decompose *poly* into sub-regions and generate a roof per region.

        If *return_metadata* is True, returns ``(mesh, regions_meta, skel_meta)``
        for the caller to collect.  Otherwise returns just the mesh dict.
        """
        sub_regions = subdivide_polygon_by_rectangles(
            poly,
            min_area=0.5,
        )

        sub_meshes: List[Dict] = []
        regions_meta: List[Dict] = []

        for region in sub_regions:
            rtype = _select_roof_type(
                region["polygon"], preferred=effective_type, seed=self.seed,
            )
            region_poly = np.asarray(region["polygon"])
            resolved_overhang = self._resolve_overhang(region_poly)
            mesh = generate_roof_for_region(
                region, roof_type=rtype, base_z=base_z,
                pitch_angle=self.pitch_angle, overhang=resolved_overhang,
            )
            # Extract ridge before _add_soffit_to_roof merges it away.
            ridge = mesh.pop("_ridge", None) or region.get("ridge")
            # Flat roofs have a bottom cap; skip soffit to avoid overlap.
            if rtype != "flat":
                mesh = _add_soffit_to_roof(mesh, region_poly, base_z)
            sub_meshes.append(mesh)
            regions_meta.append({
                "roof_type": rtype,
                "centroid": region["centroid"],
                "area": region["area"],
                "ridge": ridge,
                "strategy": "subdivided",
                "polygon": region.get("polygon", np.empty((0, 2))).tolist(),
            })

        merged = _merge_meshes(sub_meshes)

        skel_meta = {
            "outline": poly.tolist(),
            "ridges": [],
            "num_regions": len(sub_regions),
            "strategy": "subdivided",
        }

        if return_metadata:
            return merged, regions_meta, skel_meta
        return merged

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _debug_skeleton(self, occupancy_grid, cell_size, debug_dir):
        """Emit skeleton debug visualisation (best-effort)."""
        try:
            import importlib
            vis = importlib.import_module("visualization_utils.visualize_skeleton")
            import os
            os.makedirs(debug_dir, exist_ok=True)
            vis.visualize_skeleton(
                occupancy_grid,
                cell_size=cell_size,
                save_path=os.path.join(debug_dir, "skeleton_debug.png"),
                title="Skeleton Debug",
            )
        except Exception as e:
            logger.warning("Skeleton debug visualisation failed: %s", e)
