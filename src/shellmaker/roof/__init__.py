"""
Roof Generation Module

Generates roofs from floor-plan occupancy grids using straight-skeleton
decomposition.  The module identifies sub-roof regions via the medial axis /
straight skeleton, then generates per-region roof meshes from a catalogue of
types (flat, gable, hip, pyramid, half-hip) and merges them into a single
watertight mesh.

Two generation modes are supported:

``"whole"``
    Treat the entire floor-plan outline as one piece and generate a single
    large flat / hip / gable roof.

``"subdivided"``
    Decompose the floor plan into near-convex sub-regions and generate
    independent roofs for each, then merge and clean the result.
"""

from .generator import RoofGenerator
from .mesh_cleanup import clean_roof_mesh, validate_mesh, boolean_merge_roof_cycles
from .ornaments import RoofOrnamentModule
from .subdivision import subdivide_polygon, subdivide_polygon_by_rectangles

__all__ = [
    "RoofGenerator",
    "RoofOrnamentModule",
    "clean_roof_mesh",
    "validate_mesh",
    "subdivide_polygon",
    "subdivide_polygon_by_rectangles",
    "boolean_merge_roof_cycles",
]
