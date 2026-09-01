"""
Opening cutting and frame placement system.
"""

import math
import logging
from typing import Dict, List, Tuple

from ..models import CutDict, CutResultDict, PlacementDict
from ..utils.wall_utils import compute_wall_normal, wall_endpoints, position_along_wall


logger = logging.getLogger(__name__)


class OpeningCutter:
    """Cuts openings in walls and places frames."""
    
    def __init__(self):
        """Initialize the opening cutter."""
        pass
    
    def cut_and_frame(
        self,
        scaffold: Dict,
        placements: List[Dict],
        parts_library: Dict
    ) -> CutResultDict:
        """
        Cut openings in scaffold walls and place frames.
        
        Args:
            scaffold: 3D scaffold structure
            placements: List of opening placements from layout engine
            parts_library: Parts library with frame definitions
            
        Returns:
            Modified scaffold with cuts and frames
        """
        result = {
            "scaffold": scaffold.copy(),
            "cuts": [],
            "frames": [],
            "inserted_parts": []
        }
        
        frames = parts_library.get("frames", [])
        
        skipped_without_glb = 0
        for placement in placements:
            part = placement.get("part", {})
            if not (part.get("assets") or {}).get("glb"):
                skipped_without_glb += 1
                continue

            # Create cut specification
            cut = self._create_cut(placement)
            result["cuts"].append(cut)
            
            # Select and place appropriate frame
            if frames:
                frame_placement = self._place_frame(placement, frames)
                result["frames"].append(frame_placement)
            
            # Add the actual part (window/door)
            part_placement = self._place_part(placement)
            result["inserted_parts"].append(part_placement)

        if skipped_without_glb:
            logger.warning(
                "Skipped %d opening placement(s) without a GLB asset; "
                "their walls were left uncut. Enable --use_pretrained or provide "
                "recycled GLB parts to render doors and windows.",
                skipped_without_glb,
            )
        
        return result
    
    def _create_cut(self, placement: Dict) -> Dict:
        """
        Create a cut specification for an opening.
        
        Args:
            placement: Opening placement specification
            
        Returns:
            Cut specification with geometry
        """
        position = placement["position"]
        dimensions = placement["dimensions"]
        
        cut = {
            "type": "rectangular",
            "position": position,
            "width": dimensions["width"],
            "height": dimensions["height"],
            "wall_reference": placement["wall"],
            "cut_through": True,
            "geometry": self._generate_cut_geometry(position, dimensions, placement)
        }
        
        return cut
    
    def _generate_cut_geometry(
        self, position: Dict, dimensions: Dict, placement: Dict
    ) -> Dict:
        """Generate the geometric representation of a cut.

        Corner points are computed from the wall's 2-D direction so that
        the cut rectangle lies in the wall plane regardless of wall angle.
        """
        x, y, z = position["x"], position["y"], position["z"]
        width = dimensions["width"]
        height = dimensions["height"]
        normal = self._calculate_normal(placement)

        wall = placement.get("wall", {})
        (sx, sy), (ex, ey) = wall_endpoints(wall)
        wlen = math.hypot(ex - sx, ey - sy)
        if wlen < 1e-12:
            dx, dy = 1.0, 0.0
        else:
            dx, dy = (ex - sx) / wlen, (ey - sy) / wlen

        # Build four corners: sweep 'width' along the wall direction
        # and 'height' in +Z.
        corners = [
            {"x": x,                  "y": y,                  "z": z},
            {"x": x + dx * width,     "y": y + dy * width,     "z": z},
            {"x": x + dx * width,     "y": y + dy * width,     "z": z + height},
            {"x": x,                  "y": y,                  "z": z + height},
        ]

        geometry = {
            "type": "rectangle",
            "corners": corners,
            "normal": normal,
        }
        return geometry
    
    def _calculate_normal(self, placement: Dict) -> Dict:
        """Return the outward-facing wall normal for a placement.

        Delegates to :func:`~shellmaker.utils.wall_utils.compute_wall_normal`
        which derives the normal from the wall's 2-D endpoints.  Falls back
        to the placement-level ``wall_normal`` when the wall dict itself
        does not carry enough geometry.
        """
        wall = placement.get("wall", {})
        # Prefer deriving from the wall geometry (works for any angle)
        n = compute_wall_normal(wall)
        # If the wall had no geometry at all compute_wall_normal returns a
        # default; check if the placement carries a more specific value.
        if "wall_normal" in placement and "normal" not in wall:
            wn = placement["wall_normal"]
            n = {"x": wn.get("x", 0.0),
                 "y": wn.get("y", 0.0),
                 "z": wn.get("z", 0.0)}
        return n
    
    def _place_frame(self, placement: Dict, frames: List[Dict]) -> Dict:
        """
        Place a frame around an opening.
        
        Args:
            placement: Opening placement
            frames: Available frame parts
            
        Returns:
            Frame placement specification
        """
        # Select appropriate frame
        frame = self._select_frame(frames, placement["part"])
        
        position = placement["position"]
        dimensions = placement["dimensions"]
        
        # Calculate frame segments (top, bottom, left, right)
        segments = self._calculate_frame_segments(
            position, dimensions, frame,
            wall=placement.get("wall"),
        )
        
        frame_placement = {
            "frame_part": frame,
            "opening_placement": placement,
            "segments": segments,
            "material": frame.get("material", "default")
        }
        
        return frame_placement
    
    def _select_frame(self, frames: List[Dict], part: Dict) -> Dict:
        """Select an appropriate frame for the opening."""
        # Use standard frame by default
        standard_frames = [f for f in frames if "standard" in f.get("name", "")]
        
        if standard_frames:
            return standard_frames[0]
        elif frames:
            return frames[0]
        else:
            # Return a default frame if none available
            return {
                "type": "frame",
                "style": "default",
                "width": 0.1,
                "depth": 0.05,
                "name": "default_frame"
            }
    
    def _calculate_frame_segments(
        self,
        position: Dict,
        dimensions: Dict,
        frame: Dict,
        wall: Dict = None,
    ) -> List[Dict]:
        """Calculate frame segments using the wall's 2-D direction."""
        x, y, z = position["x"], position["y"], position["z"]
        width = dimensions["width"]
        height = dimensions["height"]
        frame_width = frame["width"]

        # Derive wall-tangent unit vector
        if wall is not None:
            (sx, sy), (ex, ey) = wall_endpoints(wall)
            wlen = math.hypot(ex - sx, ey - sy)
        else:
            wlen = 0.0

        if wlen > 1e-12:
            dx, dy = (ex - sx) / wlen, (ey - sy) / wlen
        else:
            # fallback: horizontal direction
            dx, dy = 1.0, 0.0

        segments = [
            {
                "type": "top",
                "start": {
                    "x": x - dx * frame_width,
                    "y": y - dy * frame_width,
                    "z": z + height,
                },
                "end": {
                    "x": x + dx * (width + frame_width),
                    "y": y + dy * (width + frame_width),
                    "z": z + height,
                },
                "cross_section": frame,
            },
            {
                "type": "bottom",
                "start": {
                    "x": x - dx * frame_width,
                    "y": y - dy * frame_width,
                    "z": z,
                },
                "end": {
                    "x": x + dx * (width + frame_width),
                    "y": y + dy * (width + frame_width),
                    "z": z,
                },
                "cross_section": frame,
            },
            {
                "type": "left",
                "start": {"x": x, "y": y, "z": z},
                "end":   {"x": x, "y": y, "z": z + height},
                "cross_section": frame,
            },
            {
                "type": "right",
                "start": {
                    "x": x + dx * width,
                    "y": y + dy * width,
                    "z": z,
                },
                "end": {
                    "x": x + dx * width,
                    "y": y + dy * width,
                    "z": z + height,
                },
                "cross_section": frame,
            },
        ]
        return segments
    
    def _place_part(self, placement: Dict) -> Dict:
        """
        Place the actual part (window or door) in the opening.
        
        Args:
            placement: Opening placement specification
            
        Returns:
            Part placement with transformation
        """
        part_placement = {
            "part": placement["part"],
            "position": placement["position"],
            "dimensions": placement["dimensions"],
            "orientation": placement["orientation"],
            "wall_normal": placement.get(
                "wall_normal",
                {"x": 0.0, "y": 1.0, "z": 0.0},
            ),
            "transform": self._calculate_transform(placement),
            "opening_type": placement.get("opening_type", "window"),
        }
        
        return part_placement
    
    def _calculate_transform(self, placement: Dict) -> Dict:
        """Calculate the transformation for part placement.
        
        Parts are assumed to be **Y-up** with their visible face
        pointing along **+Z** in local space.  A pitch of +π/2
        around X converts Y-up to scene Z-up (and maps the local +Z
        face onto scene −Y).  A subsequent yaw around Z aligns the
        face with the wall's outward normal.
        """
        position = placement["position"]
        
        # Resolve the outward wall normal
        wall_normal = placement.get(
            "wall_normal",
            {"x": 0.0, "y": 1.0, "z": 0.0},
        )
        nx = wall_normal.get("x", 0.0)
        ny = wall_normal.get("y", 1.0)
        
        # Rx(+π/2) converts Y-up → Z-up and maps face +Z → −Y.
        # Rz(θ) then rotates the −Y face onto the wall normal (nx, ny):
        #   −Y → (nx, ny)  ⟹  θ_z = atan2(nx, -ny)
        angle_z = math.atan2(nx, -ny)
        
        transform = {
            "translation": [position["x"], position["y"], position["z"]],
            "rotation": [math.pi / 2, 0.0, angle_z],  # Euler angles (rad), XYZ order
            "scale": [1.0, 1.0, 1.0],
        }
        
        return transform
    
    def validate_cuts(self, cuts: List[Dict]) -> Tuple[bool, List[str]]:
        """
        Validate that cuts don't overlap or create structural issues.
        
        Args:
            cuts: List of cut specifications
            
        Returns:
            Tuple of (is_valid, list of error messages)
        """
        errors = []
        
        # Check for overlapping cuts
        for i, cut1 in enumerate(cuts):
            for j, cut2 in enumerate(cuts[i + 1:], start=i + 1):
                if self._cuts_overlap(cut1, cut2):
                    errors.append(f"Cuts overlap: {i} and {j}")
        
        is_valid = len(errors) == 0
        return is_valid, errors
    
    def _cuts_overlap(self, cut1: Dict, cut2: Dict) -> bool:
        """Check if two cuts overlap."""
        # Simplified overlap check
        # In a real implementation, this would do proper geometric intersection
        p1 = cut1["position"]
        p2 = cut2["position"]
        
        # Simple distance check
        distance = ((p1["x"] - p2["x"])**2 + (p1["y"] - p2["y"])**2 + (p1["z"] - p2["z"])**2)**0.5
        
        return distance < (cut1["width"] + cut2["width"]) / 2
