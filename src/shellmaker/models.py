"""
Typed data structures for the ShellMaker pipeline.

Provides ``TypedDict`` definitions for the major data objects passed
between pipeline stages.  Using these types in function signatures
gives static-analysis tools (mypy, Pylance) and IDE autocompletion
knowledge of the expected keys, reducing silent key-typo bugs.

These are **structural types** — any plain ``dict`` with the right keys
satisfies the type, so no existing code needs to change at call sites.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from typing_extensions import TypedDict, NotRequired


# ====================================================================
# Geometry primitives
# ====================================================================

class Point2D(TypedDict):
    x: float
    y: float


class Point3D(TypedDict):
    x: float
    y: float
    z: float


class Normal3D(TypedDict):
    x: float
    y: float
    z: float


class Dimensions2D(TypedDict):
    width: float
    height: float


class BoundingBox3D(TypedDict):
    width: float
    depth: float
    height: float


class Transform(TypedDict):
    translation: List[float]
    rotation: List[float]
    scale: List[float]


# ====================================================================
# Scaffold types  (Step 1 output)
# ====================================================================

class WallDict(TypedDict, total=False):
    """A single wall segment produced by :class:`OccupancyGridToScaffold`."""
    id: str
    type: str                       # "vertical" | "horizontal" | "general"
    position: float
    start: float
    end: float
    height: float
    thickness: float
    start_point: Point2D
    end_point: Point2D
    interior_side: Point2D
    normal: Normal3D
    textures: Dict[str, Any]
    is_exterior: bool
    # Holodeck-specific
    room_id: str
    material: Dict[str, Any]


class FloorDict(TypedDict, total=False):
    x: float
    y: float
    width: float
    depth: float
    elevation: float
    room_id: str


class CeilingDict(TypedDict, total=False):
    x: float
    y: float
    width: float
    depth: float
    elevation: float
    room_id: str


class ScaffoldMetadata(TypedDict, total=False):
    grid_shape: Tuple[int, int]
    cell_size: float
    source: str


class ScaffoldDict(TypedDict, total=False):
    """Output of the scaffold conversion step."""
    walls: List[WallDict]
    floors: List[FloorDict]
    ceilings: List[CeilingDict]
    height: float
    wall_thickness: float
    metadata: ScaffoldMetadata
    # Holodeck extras
    existing_doors: List[Dict[str, Any]]
    existing_windows: List[Dict[str, Any]]
    existing_furniture: List[Dict[str, Any]]
    floor_polygons_2d: List[List[Tuple[float, float]]]
    holodeck_query: str
    room_materials: Dict[str, Any]


# ====================================================================
# Kit spec types  (Step 2 output)
# ====================================================================

class KitSpecDict(TypedDict, total=False):
    """Output of :class:`TextToKitSpec`."""
    style_name: str
    original_prompt: str
    keywords: List[str]
    window_type: str
    door_type: str
    material: str
    primary_material: str
    color_palette: List[str]
    window_ratio: float
    frame_style: str
    wall_height: float
    source: str


# ====================================================================
# Parts library types  (Step 3 output)
# ====================================================================

class PartDict(TypedDict, total=False):
    """A single part (window, door, frame, or decorative element)."""
    type: str                       # "window" | "door" | "frame" | "decorative"
    subtype: str
    name: str
    width: float
    height: float
    depth: float
    frame_thickness: float
    glass_thickness: float
    panel_thickness: float
    material: str
    style: str
    frame_style: str
    geometry: Dict[str, Any]
    assets: Dict[str, Any]
    source: str
    prompt: str
    prompt_source: str
    holodeck_asset_id: str


class PartsLibraryDict(TypedDict, total=False):
    """Output of :class:`PartsLibraryGenerator`."""
    windows: List[PartDict]
    doors: List[PartDict]
    frames: List[PartDict]
    decorative: List[PartDict]


# ====================================================================
# Layout types  (Step 4 output)
# ====================================================================

class PlacementDict(TypedDict, total=False):
    """A single opening placement produced by :class:`OpeningLayoutEngine`."""
    opening_type: str               # "window" | "door"
    part: PartDict
    wall: WallDict
    wall_id: str
    position: Point3D
    dimensions: Dimensions2D
    orientation: str
    wall_normal: Normal3D
    transform: Transform


# ====================================================================
# Cutting types  (Step 5 output)
# ====================================================================

class CutGeometry(TypedDict, total=False):
    type: str
    corners: List[Point3D]
    normal: Normal3D


class CutDict(TypedDict, total=False):
    """A single wall cut."""
    type: str
    position: Point3D
    width: float
    height: float
    wall_reference: Dict[str, Any]
    cut_through: bool
    geometry: CutGeometry
    opening_type: str


class FramePlacementDict(TypedDict, total=False):
    """A placed frame around an opening."""
    frame_part: PartDict
    opening_placement: PlacementDict
    segments: List[Dict[str, Any]]
    material: str


class InsertedPartDict(TypedDict, total=False):
    """An inserted part (window or door)."""
    part: PartDict
    position: Point3D
    dimensions: Dimensions2D
    orientation: str
    wall_normal: Normal3D
    transform: Transform
    opening_type: str
    wall_id: str


class CutResultDict(TypedDict):
    """Output of :meth:`OpeningCutter.cut_and_frame`."""
    scaffold: ScaffoldDict
    cuts: List[CutDict]
    frames: List[FramePlacementDict]
    inserted_parts: List[InsertedPartDict]


# ====================================================================
# Roof types  (Step 5b output)
# ====================================================================

class SubRoofInfo(TypedDict, total=False):
    type: str
    vertex_offset: int
    vertex_count: int
    face_count: int


class RegionInfo(TypedDict, total=False):
    roof_type: str
    centroid: Tuple[float, float]
    area: float
    ridge: Optional[Dict[str, Any]]
    strategy: str
    polygon: List[List[float]]


class RoofMeshDict(TypedDict, total=False):
    """Output of :class:`RoofGenerator`."""
    vertices: List[List[float]]
    faces: List[List[int]]
    type: str
    sub_roofs: List[SubRoofInfo]
    regions: List[RegionInfo]
    skeleton_data: List[Dict[str, Any]]
    roof_mode: str
    self_intersections_found: int
    self_intersections_resolved: int
    faces_removed: int
    cycle_vertices_3d: List[List[List[float]]]


# ====================================================================
# Roof ornament types  (optional post-roof stage output)
# ====================================================================

class RoofOrnamentAssetDict(TypedDict, total=False):
    asset_id: str
    prompt: str
    source: str
    glb: str
    asset: Dict[str, Any]


class RoofOrnamentPlacementDict(TypedDict, total=False):
    placement_id: str
    asset_id: str
    prompt: str
    source: str
    region_index: int
    region_polygon: List[List[float]]
    candidate_source: str
    surface_z: float
    face_index: int
    position: Point3D
    normal: Normal3D
    transform: Transform
    placed_glb: str
    clip_applied: bool
    clip_success: bool
    clip_approximate: bool


class RoofOrnamentsDict(TypedDict, total=False):
    prompts: List[str]
    assets: List[RoofOrnamentAssetDict]
    placements: List[RoofOrnamentPlacementDict]
    stats: Dict[str, Any]


# ====================================================================
# Building data  (full pipeline output)
# ====================================================================

class BuildingMetadata(TypedDict, total=False):
    style_prompt: str
    cell_size: float
    grid_shape: List[int]
    texture_selection: Dict[str, Any]
    holodeck_json: str
    holodeck_glb: Optional[str]
    holodeck_query: str
    source: str
    num_doors_replaced: int
    num_windows_replaced: int
    num_furniture_preserved: int


class BuildingDataDict(TypedDict, total=False):
    """Top-level output of :meth:`BuildingExteriorPipeline.generate`."""
    scaffold: ScaffoldDict
    kit_spec: KitSpecDict
    parts_library: PartsLibraryDict
    placements: List[PlacementDict]
    cuts: List[CutDict]
    frames: List[FramePlacementDict]
    inserted_parts: List[InsertedPartDict]
    roof: RoofMeshDict
    roof_ornaments: RoofOrnamentsDict
    metadata: BuildingMetadata
    # Holodeck extras
    existing_furniture: List[Dict[str, Any]]
    room_materials: Dict[str, Any]
