"""
Converts 2D occupancy grids to 3D scaffolds.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional

from ..models import ScaffoldDict, WallDict
from ..utils.wall_utils import compute_wall_normal


class OccupancyGridToScaffold:
    """Converts a 2D occupancy grid into a 3D scaffold structure."""
    
    def __init__(self, default_height: float = 3.0, wall_thickness: float = 0.2):
        """
        Initialize the converter.
        
        Args:
            default_height: Default wall height in meters
            wall_thickness: Wall thickness in meters
        """
        self.default_height = default_height
        self.wall_thickness = wall_thickness
    
    def convert(self, occupancy_grid: np.ndarray, cell_size: float = 1.0) -> ScaffoldDict:
        """
        Convert an occupancy grid to a 3D scaffold.
        
        Args:
            occupancy_grid: 2D numpy array where 1 = occupied, 0 = empty
            cell_size: Size of each grid cell in meters
            
        Returns:
            Dictionary containing scaffold data with walls, floors, and ceilings
        """
        if occupancy_grid.ndim != 2:
            raise ValueError("Occupancy grid must be 2D")
        
        walls = self._extract_walls(occupancy_grid, cell_size)
        floors = self._extract_floors(occupancy_grid, cell_size)
        ceilings = self._extract_ceilings(occupancy_grid, cell_size)
        
        scaffold = {
            "walls": walls,
            "floors": floors,
            "ceilings": ceilings,
            "height": self.default_height,
            "wall_thickness": self.wall_thickness,
            "metadata": {
                "grid_shape": occupancy_grid.shape,
                "cell_size": cell_size
            }
        }
        
        return scaffold
    
    def _extract_walls(self, grid: np.ndarray, cell_size: float) -> List[Dict]:
        """Extract wall segments from the occupancy grid, merging straight runs.

        Each wall dict now includes:

        * ``start_point`` / ``end_point`` – the 2-D *XY* endpoints of the
          wall centre-line.
        * ``interior_side`` – an *XY* point that lies on the **occupied**
          (interior) side of the wall, used by
          :func:`~shellmaker.utils.wall_utils.compute_wall_normal` to orient
          the outward normal.
        * ``normal`` – the pre-computed outward unit normal.

        The legacy ``type / position / start / end`` keys are kept for
        backward compatibility with downstream code that still uses them.
        """
        walls = []
        height, width = grid.shape

        def merge_runs(flags: list) -> List[Tuple[int, int]]:
            """Merge contiguous True runs into (start, end) index pairs."""
            intervals = []
            run_start = None
            for idx, flag in enumerate(flags):
                if flag and run_start is None:
                    run_start = idx
                elif not flag and run_start is not None:
                    intervals.append((run_start, idx))
                    run_start = None
            if run_start is not None:
                intervals.append((run_start, len(flags)))
            return intervals

        def _make_wall(
            wall_type: str,
            position: float,
            start: float,
            end: float,
            interior_point: Dict,
        ) -> Dict:
            """Build a wall dict with endpoints, interior hint, and normal."""
            if wall_type == "vertical":
                sp = {"x": position, "y": start}
                ep = {"x": position, "y": end}
            else:
                sp = {"x": start, "y": position}
                ep = {"x": end, "y": position}

            wall = {
                "type": wall_type,
                "position": position,
                "start": start,
                "end": end,
                "height": self.default_height,
                "thickness": self.wall_thickness,
                "start_point": sp,
                "end_point": ep,
                "interior_side": interior_point,
            }
            wall["normal"] = compute_wall_normal(wall)
            return wall

        # ------------------------------------------------------------------
        # Vertical walls  (constant x, extend along y)
        # ------------------------------------------------------------------
        # Internal boundaries between columns j and j+1
        for j in range(width - 1):
            x_pos = (j + 1) * cell_size
            flags = [grid[i, j] != grid[i, j + 1] for i in range(height)]
            for start_i, end_i in merge_runs(flags):
                # Interior point: midpoint of the occupied side.
                # Pick a representative row inside the run.
                rep_i = start_i
                if grid[rep_i, j] == 1:
                    # Occupied cell is to the left (column j)
                    interior_x = (j + 0.5) * cell_size
                else:
                    # Occupied cell is to the right (column j+1)
                    interior_x = (j + 1.5) * cell_size
                interior_y = (start_i + end_i) / 2 * cell_size
                walls.append(_make_wall(
                    "vertical", x_pos,
                    start_i * cell_size, end_i * cell_size,
                    {"x": interior_x, "y": interior_y},
                ))

        # Left perimeter (x = 0)
        if width > 0:
            flags = [grid[i, 0] == 1 for i in range(height)]
            for start_i, end_i in merge_runs(flags):
                interior_y = (start_i + end_i) / 2 * cell_size
                walls.append(_make_wall(
                    "vertical", 0,
                    start_i * cell_size, end_i * cell_size,
                    {"x": 0.5 * cell_size, "y": interior_y},
                ))

            # Right perimeter (x = width * cell_size)
            flags = [grid[i, width - 1] == 1 for i in range(height)]
            for start_i, end_i in merge_runs(flags):
                interior_y = (start_i + end_i) / 2 * cell_size
                walls.append(_make_wall(
                    "vertical", width * cell_size,
                    start_i * cell_size, end_i * cell_size,
                    {"x": (width - 0.5) * cell_size, "y": interior_y},
                ))

        # ------------------------------------------------------------------
        # Horizontal walls  (constant y, extend along x)
        # ------------------------------------------------------------------
        # Internal boundaries between rows i and i+1
        for i in range(height - 1):
            y_pos = (i + 1) * cell_size
            flags = [grid[i, j] != grid[i + 1, j] for j in range(width)]
            for start_j, end_j in merge_runs(flags):
                rep_j = start_j
                if grid[i, rep_j] == 1:
                    interior_y = (i + 0.5) * cell_size
                else:
                    interior_y = (i + 1.5) * cell_size
                interior_x = (start_j + end_j) / 2 * cell_size
                walls.append(_make_wall(
                    "horizontal", y_pos,
                    start_j * cell_size, end_j * cell_size,
                    {"x": interior_x, "y": interior_y},
                ))

        # Top perimeter (y = 0)
        if height > 0:
            flags = [grid[0, j] == 1 for j in range(width)]
            for start_j, end_j in merge_runs(flags):
                interior_x = (start_j + end_j) / 2 * cell_size
                walls.append(_make_wall(
                    "horizontal", 0,
                    start_j * cell_size, end_j * cell_size,
                    {"x": interior_x, "y": 0.5 * cell_size},
                ))

            # Bottom perimeter (y = height * cell_size)
            flags = [grid[height - 1, j] == 1 for j in range(width)]
            for start_j, end_j in merge_runs(flags):
                interior_x = (start_j + end_j) / 2 * cell_size
                walls.append(_make_wall(
                    "horizontal", height * cell_size,
                    start_j * cell_size, end_j * cell_size,
                    {"x": interior_x, "y": (height - 0.5) * cell_size},
                ))


        return walls
    
    
    def _extract_floors(self, grid: np.ndarray, cell_size: float) -> List[Dict]:
        """Extract floor surfaces from occupied cells."""
        floors = []
        height, width = grid.shape
        
        for i in range(height):
            for j in range(width):
                if grid[i, j] == 1:
                    floors.append({
                        "x": j * cell_size,
                        "y": i * cell_size,
                        "width": cell_size,
                        "depth": cell_size,
                        "elevation": 0.0
                    })
        
        return floors
    
    def _extract_ceilings(self, grid: np.ndarray, cell_size: float) -> List[Dict]:
        """Extract ceiling surfaces from occupied cells."""
        ceilings = []
        height, width = grid.shape
        
        for i in range(height):
            for j in range(width):
                if grid[i, j] == 1:
                    ceilings.append({
                        "x": j * cell_size,
                        "y": i * cell_size,
                        "width": cell_size,
                        "depth": cell_size,
                        "elevation": self.default_height
                    })
        
        return ceilings
