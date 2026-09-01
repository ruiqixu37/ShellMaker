"""
Procedural opening layout engine for walls.
"""

from typing import Dict, List, Tuple, Optional
import random
from ..models import PlacementDict, ScaffoldDict, KitSpecDict, PartsLibraryDict
from ..utils.wall_utils import compute_wall_normal, position_along_wall, wall_length as _wall_length

class OpeningLayoutEngine:
    """Procedurally lays out openings (windows and doors) on walls."""
    
    def __init__(self, seed: Optional[int] = None):
        """
        Initialize the layout engine.
        
        Args:
            seed: Random seed for reproducible layouts
        """
        self.seed = seed
        self._rng = random.Random(seed)

    def reseed(self, seed: Optional[int]) -> None:
        """Reset the internal RNG (used to generate layout variations)."""
        self.seed = seed
        self._rng = random.Random(seed)
    
    def layout_openings(
        self,
        scaffold: Dict,
        parts_library: Dict,
        kit_spec: Dict
    ) -> List[PlacementDict]:
        """
        Layout openings on all walls in the scaffold.
        
        Args:
            scaffold: 3D scaffold structure from OccupancyGridToScaffold
            parts_library: Parts library from PartsLibraryGenerator
            kit_spec: Kit specification
            
        Returns:
            List of opening placements with position and part information
        """
        placements = []
        walls = scaffold.get("walls", [])
        window_ratio = kit_spec.get("window_ratio", 0.3)
        
        # Group walls by type for processing
        exterior_walls = self._identify_exterior_walls(walls)
        
        for wall in exterior_walls:
            wall_placements = self._layout_wall_openings(
                wall, parts_library, window_ratio
            )
            placements.extend(wall_placements)
        
        return placements
    
    def _identify_exterior_walls(self, walls: List[Dict]) -> List[Dict]:
        """
        Identify which walls are exterior walls.
        
        For simplicity, this implementation treats all walls as potential exterior walls.
        A more sophisticated version would analyze the topology.
        """
        # Mark walls as exterior (simplified logic)
        exterior_walls = []
        for wall in walls:
            # Add exterior flag
            wall_copy = wall.copy()
            wall_copy["is_exterior"] = True
            exterior_walls.append(wall_copy)
        
        return exterior_walls
    
    def _layout_wall_openings(
        self,
        wall: Dict,
        parts_library: Dict,
        window_ratio: float
    ) -> List[Dict]:
        """Layout openings on a single wall, scaling spacing to wall height."""
        placements = []
        
        # Calculate wall dimensions
        wall_length = abs(wall["end"] - wall["start"])
        wall_height = wall["height"]
        
        # Spatial thresholds as proportions of wall height
        min_wall_length = 0.07 * wall_height
        margin = 0.03 * wall_height
        window_spacing = 0.05 * wall_height
        window_elevation = 0.07 * wall_height  # sill height from ground
        
        if wall_length < min_wall_length:
            return placements
        
        # Determine available parts
        windows = parts_library.get("windows", [])
        doors = parts_library.get("doors", [])
        
        if not windows and not doors:
            return placements
        
        # Calculate target opening area
        wall_area = wall_length * wall_height
        target_opening_area = wall_area * window_ratio
        
        # --- Place a door centred on the wall midpoint ---
        current_area = 0.0
        
        if doors and self._rng.random() > 0.5:  # 50% chance of door
            door = self._rng.choice(doors)
            wall_mid = (wall["start"] + wall["end"]) / 2
            # Allow the door to drift up to 15% of usable wall length from centre
            usable_length = wall_length - 2 * margin - door["width"]
            max_drift = 0.15 * usable_length if usable_length > 0 else 0.0
            drift = self._rng.uniform(-max_drift, max_drift)
            door_start = wall_mid - door["width"] / 2 + drift
            door_end = door_start + door["width"]
            
            if door_start >= wall["start"] + margin and door_end + margin <= wall["end"]:
                placement = self._create_placement(
                    wall, door, door_start, 0.0, "door"
                )
                placements.append(placement)
                current_area += door["width"] * door["height"]
        
        # --- Place windows vertically centred on the wall ---
        if windows:
            # Collect available slots (regions of the wall not occupied by the door)
            slots = []
            if len(placements) > 0 and placements[-1]["opening_type"] == "door":
                # Door was placed — use the known along-wall coordinates
                left_end = door_start - margin
                right_start = door_end + margin
                if left_end > wall["start"] + margin:
                    slots.append((wall["start"] + margin, left_end))
                if right_start < wall["end"] - margin:
                    slots.append((right_start, wall["end"] - margin))
            else:
                # No door — entire wall is available
                slots.append((wall["start"] + margin, wall["end"] - margin))
            
            # Window sill: vertically centre the window on the wall
            # (elevation computed per window below)
            
            for slot_start, slot_end in slots:
                slot_length = slot_end - slot_start

                # --- Estimate how many windows could fit, then randomise ---
                ref_window = windows[0]  # reference for sizing estimate
                max_fit = max(1, int(slot_length // (ref_window["width"] + window_spacing)))
                # Pick a random count: at least 1, up to max_fit
                # Bias toward the upper half so walls aren't too bare
                target_count = self._rng.randint(max(1, max_fit // 2), max_fit)

                placed_count = 0
                current_position = slot_start
                while (
                    current_position < slot_end
                    and current_area < target_opening_area
                    and placed_count < target_count
                ):
                    window = self._select_window(windows, slot_end - current_position)
                    if window is None:
                        break

                    if current_position + window["width"] + margin <= slot_end:
                        # Centre window vertically on the wall
                        win_elevation = (wall_height - window["height"]) / 2

                        placement = self._create_placement(
                            wall, window, current_position, win_elevation, "window"
                        )
                        placements.append(placement)
                        placed_count += 1

                        # Jittered spacing: base spacing ± up to 50 %
                        jitter = self._rng.uniform(-0.5, 0.5) * window_spacing
                        spacing = max(margin, window_spacing + jitter)
                        current_position += window["width"] + spacing
                        current_area += window["width"] * window["height"]
                    else:
                        break
        
        return placements
    
    def _select_window(self, windows: List[Dict], available_space: float) -> Optional[Dict]:
        """Select an appropriate window for the available space."""
        suitable_windows = [w for w in windows if w["width"] + 0.5 <= available_space]
        
        if not suitable_windows:
            return None
        
        # Prefer standard size, but randomize occasionally
        if self._rng.random() > 0.3:
            standard = [w for w in suitable_windows if "standard" in w.get("name", "")]
            if standard:
                return self._rng.choice(standard)
        
        return self._rng.choice(suitable_windows)
    
    def _create_placement(
        self,
        wall: Dict,
        part: Dict,
        position: float,
        elevation: float,
        opening_type: str
    ) -> Dict:
        """Create a placement specification.

        ``position`` is a 1-D coordinate in the ``wall["start"]`` …
        ``wall["end"]`` range.  It is mapped to a 2-D *(x, y)* point
        via :func:`position_along_wall`, which works for **any** wall
        angle (axis-aligned, diagonal, hexagonal, etc.).
        """
        # Map the along-wall coordinate to a 2-D world position.
        x, y = position_along_wall(wall, position)

        # Outward-facing wall normal – derived from wall geometry.
        wall_normal = compute_wall_normal(wall)
        
        placement = {
            "opening_type": opening_type,
            "part": part,
            "wall": wall,
            "position": {
                "x": x,
                "y": y,
                "z": elevation
            },
            "dimensions": {
                "width": part["width"],
                "height": part["height"]
            },
            "orientation": wall.get("type", "general"),
            "wall_normal": wall_normal
        }
        
        return placement
