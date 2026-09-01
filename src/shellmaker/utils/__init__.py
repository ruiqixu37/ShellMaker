"""
Shared geometry utilities.
"""

from .wall_utils import wall_endpoints, wall_length, compute_wall_normal, position_along_wall
from .texture_selector import select_texture_by_style
from .coherent_texture_selector import select_coherent_texture_pair
from .geometry import (
    shoelace_area,
    ensure_ccw,
    is_convex,
    is_simple_polygon,
    polygon_centroid,
    remove_collinear_vertices,
    polygon_edges,
    polygon_to_region,
)

__all__ = [
    "wall_endpoints",
    "wall_length",
    "compute_wall_normal",
    "position_along_wall",
    "select_texture_by_style",
    "select_coherent_texture_pair",
    "shoelace_area",
    "ensure_ccw",
    "is_convex",
    "is_simple_polygon",
    "polygon_centroid",
    "remove_collinear_vertices",
    "polygon_edges",
    "polygon_to_region",
]
