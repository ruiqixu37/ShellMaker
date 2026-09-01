"""
Export 3D scaffold to OBJ format for Blender import.

Usage:
    python export_to_obj.py [input.json] [output.obj]
    
Blender Import:
    File -> Import -> Wavefront (.obj)
"""

import argparse
import json
import math
import os
import sys
from typing import List, Dict, Tuple

# Allow running from the repo root as well as from this directory.
# The shellmaker package lives under src/.
_PARENT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for _p in (_PARENT, os.path.join(_PARENT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from shellmaker.utils.scene_geometry import wall_key as _wall_key
from shellmaker.utils.wall_utils import (
    wall_endpoints,
    compute_wall_normal,
)


def _subtract_rects(
    along_min: float, along_max: float,
    z_min: float, z_max: float,
    holes: List[Tuple[float, float, float, float]],
) -> List[Tuple[float, float, float, float]]:
    """Subtract rectangular holes from an axis-aligned rectangle.

    Parameters
    ----------
    along_min, along_max : float
        Wall extent along its primary axis.
    z_min, z_max : float
        Wall extent in Z (height).
    holes : list of (along_start, along_end, z_bottom, z_top)
        Rectangular regions to remove.

    Returns
    -------
    list of (along_start, along_end, z_bottom, z_top)
        Remaining solid rectangles after subtraction.
    """
    if not holes:
        return [(along_min, along_max, z_min, z_max)]

    # Clamp holes to wall bounds and discard degenerate ones
    clamped: List[Tuple[float, float, float, float]] = []
    for a0, a1, z0, z1 in holes:
        a0 = max(a0, along_min)
        a1 = min(a1, along_max)
        z0 = max(z0, z_min)
        z1 = min(z1, z_max)
        if a0 < a1 and z0 < z1:
            clamped.append((a0, a1, z0, z1))
    holes = clamped
    if not holes:
        return [(along_min, along_max, z_min, z_max)]

    # Collect Z breakpoints and form horizontal bands
    z_set = {z_min, z_max}
    for _, _, z0, z1 in holes:
        z_set.add(z0)
        z_set.add(z1)
    z_breaks = sorted(z for z in z_set if z_min <= z <= z_max)

    rects: List[Tuple[float, float, float, float]] = []
    for i in range(len(z_breaks) - 1):
        band_bot = z_breaks[i]
        band_top = z_breaks[i + 1]
        if band_top <= band_bot:
            continue

        # Holes that fully span this Z band create gaps
        active = sorted(
            (a0, a1)
            for a0, a1, z0, z1 in holes
            if z0 <= band_bot and z1 >= band_top
        )

        # Merge overlapping / adjacent gaps
        merged: List[List[float]] = []
        for a0, a1 in active:
            if merged and a0 <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], a1)
            else:
                merged.append([a0, a1])

        # Fill the solid portions between gaps
        cursor = along_min
        for a0, a1 in merged:
            if cursor < a0:
                rects.append((cursor, a0, band_bot, band_top))
            cursor = max(cursor, a1)
        if cursor < along_max:
            rects.append((cursor, along_max, band_bot, band_top))

    return rects



class OBJExporter:
    """Export scaffold data to Wavefront OBJ format."""
    
    def __init__(self):
        self.vertices = []
        self.faces = []
        self.vertex_count = 0
        self.materials = {}
        self.current_material = None
        
    def add_box(self, x_min, y_min, z_min, x_max, y_max, z_max, material=None):
        """Add a box (6 faces) to the mesh."""
        if material:
            self.current_material = material
            
        # Define 8 vertices of the box
        v = [
            (x_min, y_min, z_min),  # 0
            (x_max, y_min, z_min),  # 1
            (x_max, y_max, z_min),  # 2
            (x_min, y_max, z_min),  # 3
            (x_min, y_min, z_max),  # 4
            (x_max, y_min, z_max),  # 5
            (x_max, y_max, z_max),  # 6
            (x_min, y_max, z_max),  # 7
        ]
        
        base = self.vertex_count + 1  # OBJ indices are 1-based
        self.vertices.extend(v)
        self.vertex_count += 8
        
        # Define 6 faces (quads) - counter-clockwise winding
        faces = [
            (base+0, base+1, base+2, base+3),  # Bottom (z_min)
            (base+4, base+7, base+6, base+5),  # Top (z_max)
            (base+0, base+3, base+7, base+4),  # Left (x_min)
            (base+1, base+5, base+6, base+2),  # Right (x_max)
            (base+0, base+4, base+5, base+1),  # Front (y_min)
            (base+3, base+2, base+6, base+7),  # Back (y_max)
        ]
        
        for face in faces:
            self.faces.append((face, self.current_material))
    
    def add_wall(self, wall: Dict):
        """Add a wall slab from scaffold data (works for any wall angle)."""
        self._add_wall_slab(wall, 0, wall['height'])

    # ------------------------------------------------------------------ #
    #  General-purpose wall-slab emitter                                   #
    # ------------------------------------------------------------------ #
    def _add_wall_slab(self, wall: Dict, z_min: float, z_max: float,
                       material: str = 'Wall'):
        """Emit an extruded quad (8 verts, 6 faces) for a wall slice.

        Supports both legacy axis-aligned walls *and* general walls with
        ``start_point`` / ``end_point``.
        """
        thickness = wall.get('thickness', 0.2)
        half_t = thickness / 2

        (sx, sy), (ex, ey) = wall_endpoints(wall)
        n = compute_wall_normal(wall)
        nx, ny = n['x'], n['y']

        # Offset the centre-line by ±half_t along the normal to get
        # the two faces of the wall slab.
        v = [
            (sx - nx * half_t, sy - ny * half_t, z_min),  # 0
            (ex - nx * half_t, ey - ny * half_t, z_min),  # 1
            (ex + nx * half_t, ey + ny * half_t, z_min),  # 2
            (sx + nx * half_t, sy + ny * half_t, z_min),  # 3
            (sx - nx * half_t, sy - ny * half_t, z_max),  # 4
            (ex - nx * half_t, ey - ny * half_t, z_max),  # 5
            (ex + nx * half_t, ey + ny * half_t, z_max),  # 6
            (sx + nx * half_t, sy + ny * half_t, z_max),  # 7
        ]

        base = self.vertex_count + 1
        self.vertices.extend(v)
        self.vertex_count += 8
        self.current_material = material

        faces = [
            (base+0, base+1, base+2, base+3),  # Bottom
            (base+4, base+7, base+6, base+5),  # Top
            (base+0, base+3, base+7, base+4),  # Left end
            (base+1, base+5, base+6, base+2),  # Right end
            (base+0, base+4, base+5, base+1),  # Inner face
            (base+3, base+2, base+6, base+7),  # Outer face
        ]
        for face in faces:
            self.faces.append((face, self.current_material))
    
    def add_wall_with_openings(self, wall: Dict, openings: List[Dict]):
        """Add a wall with rectangular holes Boolean-subtracted for openings.

        Works for any wall angle by projecting opening positions onto the
        wall's 1-D *along* axis.
        """
        height = wall['height']
        wall_start = wall['start']
        wall_end = wall['end']

        # Derive wall direction unit vector for projection
        (sx, sy), (ex, ey) = wall_endpoints(wall)
        wlen = math.hypot(ex - sx, ey - sy)
        if wlen < 1e-12:
            return  # degenerate wall
        dx, dy = (ex - sx) / wlen, (ey - sy) / wlen

        # Convert each opening to wall-local rectangle
        # (along_start, along_end, z_bottom, z_top)
        holes = []
        for opening in openings:
            pos = opening['position']
            dims = opening['dimensions']
            # Project the opening's world position onto the wall axis.
            rel_x = pos.get('x', 0) - sx
            rel_y = pos.get('y', 0) - sy
            along = rel_x * dx + rel_y * dy + wall_start
            z = pos.get('z', 0)
            holes.append((along, along + dims['width'], z, z + dims['height']))

        # Subtract holes from the wall face
        solid_rects = _subtract_rects(wall_start, wall_end, 0, height, holes)

        # Emit a slab for each remaining solid piece.
        # Build temporary wall dicts whose start/end (and start_point/
        # end_point) describe just the slice so _add_wall_slab works.
        for a0, a1, z0, z1 in solid_rects:
            frac0 = (a0 - wall_start) / (wall_end - wall_start)
            frac1 = (a1 - wall_start) / (wall_end - wall_start)
            slice_wall = dict(wall)
            slice_wall['start'] = a0
            slice_wall['end'] = a1
            slice_wall['start_point'] = {
                'x': sx + frac0 * (ex - sx),
                'y': sy + frac0 * (ey - sy),
            }
            slice_wall['end_point'] = {
                'x': sx + frac1 * (ex - sx),
                'y': sy + frac1 * (ey - sy),
            }
            self._add_wall_slab(slice_wall, z0, z1)

    def add_floor(self, floor: Dict, thickness=0.1):
        """Add a floor surface."""
        x_min = floor['x']
        y_min = floor['y']
        x_max = x_min + floor['width']
        y_max = y_min + floor['depth']
        elevation = floor.get('elevation', 0.0)
        
        self.add_box(
            x_min, y_min, elevation - thickness,
            x_max, y_max, elevation,
            material='Floor'
        )
    
    def add_ceiling(self, ceiling: Dict, height: float, thickness=0.1):
        """Add a ceiling surface."""
        x_min = ceiling['x']
        y_min = ceiling['y']
        x_max = x_min + ceiling['width']
        y_max = y_min + ceiling['depth']
        elevation = ceiling.get('elevation', height)
        
        self.add_box(
            x_min, y_min, elevation,
            x_max, y_max, elevation + thickness,
            material='Ceiling'
        )
    
    def add_opening(self, opening: Dict, opening_type: str = 'window'):
        """Add a window or door opening as a visible panel.

        Works for any wall angle by deriving the tangent and normal from
        the wall geometry.
        """
        position = opening.get('position', {})
        dimensions = opening.get('dimensions', {})
        wall = opening.get('wall', {})

        x = position.get('x', 0)
        y = position.get('y', 0)
        z = position.get('z', 0)
        width = dimensions.get('width', 1.0)
        height = dimensions.get('height', 1.5)

        wall_thickness = wall.get('thickness', 0.2)
        depth = wall_thickness + 0.1   # protrude so visible on both sides
        half_d = depth / 2

        material = 'Window' if opening_type == 'window' else 'Door'

        # Wall-tangent and normal directions
        (sx, sy), (ex, ey) = wall_endpoints(wall)
        wlen = math.hypot(ex - sx, ey - sy)
        if wlen > 1e-12:
            dx, dy = (ex - sx) / wlen, (ey - sy) / wlen
        else:
            dx, dy = 1.0, 0.0

        n = compute_wall_normal(wall)
        nx, ny = n['x'], n['y']

        # Four base corners: along wall direction × normal offset
        v = [
            (x - nx * half_d,            y - ny * half_d,            z),
            (x + dx * width - nx * half_d, y + dy * width - ny * half_d, z),
            (x + dx * width + nx * half_d, y + dy * width + ny * half_d, z),
            (x + nx * half_d,            y + ny * half_d,            z),
            (x - nx * half_d,            y - ny * half_d,            z + height),
            (x + dx * width - nx * half_d, y + dy * width - ny * half_d, z + height),
            (x + dx * width + nx * half_d, y + dy * width + ny * half_d, z + height),
            (x + nx * half_d,            y + ny * half_d,            z + height),
        ]

        base = self.vertex_count + 1
        self.vertices.extend(v)
        self.vertex_count += 8
        self.current_material = material

        faces = [
            (base+0, base+1, base+2, base+3),
            (base+4, base+7, base+6, base+5),
            (base+0, base+3, base+7, base+4),
            (base+1, base+5, base+6, base+2),
            (base+0, base+4, base+5, base+1),
            (base+3, base+2, base+6, base+7),
        ]
        for face in faces:
            self.faces.append((face, self.current_material))
    
    def add_roof(self, roof: Dict):
        """Add the roof triangle mesh.

        Parameters
        ----------
        roof : dict
            Must contain ``vertices`` (list of [x, y, z]) and
            ``faces`` (list of [i, j, k], 0-indexed).
        """
        verts = roof.get('vertices', [])
        faces = roof.get('faces', [])
        if not verts or not faces:
            return

        base = self.vertex_count + 1  # OBJ uses 1-based indices
        self.vertices.extend([(v[0], v[1], v[2]) for v in verts])
        self.vertex_count += len(verts)
        self.current_material = 'Roof'

        for tri in faces:
            face = tuple(base + idx for idx in tri)
            self.faces.append((face, self.current_material))

    def add_cut(self, cut: Dict):
        """Add a cut/opening from the cuts data."""
        position = cut.get('position', {})
        width = cut.get('width', 1.0)
        height = cut.get('height', 1.5)
        wall_ref = cut.get('wall_reference', {})

        x = position.get('x', 0)
        y = position.get('y', 0)
        z = position.get('z', 0)

        wall_thickness = wall_ref.get('thickness', 0.2)
        depth = wall_thickness + 0.1
        half_d = depth / 2

        # Determine material based on height (doors are taller and start at z=0)
        material = 'Door' if (z < 0.5 and height > 1.5) else 'Window'

        # Wall direction & normal
        (sx, sy), (ex, ey) = wall_endpoints(wall_ref)
        wlen = math.hypot(ex - sx, ey - sy)
        if wlen > 1e-12:
            dx, dy = (ex - sx) / wlen, (ey - sy) / wlen
        else:
            dx, dy = 1.0, 0.0

        n = compute_wall_normal(wall_ref)
        nx, ny = n['x'], n['y']

        v = [
            (x - nx * half_d,            y - ny * half_d,            z),
            (x + dx * width - nx * half_d, y + dy * width - ny * half_d, z),
            (x + dx * width + nx * half_d, y + dy * width + ny * half_d, z),
            (x + nx * half_d,            y + ny * half_d,            z),
            (x - nx * half_d,            y - ny * half_d,            z + height),
            (x + dx * width - nx * half_d, y + dy * width - ny * half_d, z + height),
            (x + dx * width + nx * half_d, y + dy * width + ny * half_d, z + height),
            (x + nx * half_d,            y + ny * half_d,            z + height),
        ]

        base = self.vertex_count + 1
        self.vertices.extend(v)
        self.vertex_count += 8
        self.current_material = material

        faces = [
            (base+0, base+1, base+2, base+3),
            (base+4, base+7, base+6, base+5),
            (base+0, base+3, base+7, base+4),
            (base+1, base+5, base+6, base+2),
            (base+0, base+4, base+5, base+1),
            (base+3, base+2, base+6, base+7),
        ]
        for face in faces:
            self.faces.append((face, self.current_material))

    def export_mtl(self, filepath: str):
        """Export material library file."""
        materials = {
            'Wall': (0.7, 0.7, 0.75),      # Light gray-blue
            'Floor': (0.6, 0.5, 0.4),       # Brown/wood
            'Ceiling': (0.9, 0.9, 0.9),     # White
            'Window': (0.4, 0.7, 0.9),      # Light blue (glass)
            'Door': (0.5, 0.35, 0.2),       # Brown (wood)
            'Roof': (0.7, 0.35, 0.2),       # Terracotta
        }
        
        with open(filepath, 'w') as f:
            f.write("# Material Library for Scaffold\n")
            f.write("# Generated by ShellMaker\n\n")
            
            for name, (r, g, b) in materials.items():
                f.write(f"newmtl {name}\n")
                f.write(f"Kd {r:.3f} {g:.3f} {b:.3f}\n")  # Diffuse color
                f.write(f"Ka {r:.3f} {g:.3f} {b:.3f}\n")  # Ambient
                f.write(f"Ks 0.2 0.2 0.2\n")  # Specular
                f.write(f"Ns 50.0\n")  # Specular exponent
                f.write(f"d 1.0\n")  # Opacity
                f.write(f"illum 2\n\n")  # Illumination model
    
    def export_obj(self, filepath: str, mtl_filename: str = None):
        """Export to OBJ file."""
        with open(filepath, 'w') as f:
            f.write("# Scaffold OBJ Export\n")
            f.write("# Generated by ShellMaker\n")
            f.write(f"# Vertices: {len(self.vertices)}\n")
            f.write(f"# Faces: {len(self.faces)}\n\n")
            
            # Reference material library
            if mtl_filename:
                f.write(f"mtllib {mtl_filename}\n\n")
            
            # Write vertices
            f.write("# Vertices\n")
            for v in self.vertices:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            
            f.write("\n# Faces\n")
            
            # Group faces by material
            current_mat = None
            for face, material in self.faces:
                if material != current_mat:
                    current_mat = material
                    if material:
                        f.write(f"\nusemtl {material}\n")
                        f.write(f"g {material}\n")
                
                if len(face) == 4:
                    f.write(f"f {face[0]} {face[1]} {face[2]} {face[3]}\n")
                elif len(face) == 3:
                    f.write(f"f {face[0]} {face[1]} {face[2]}\n")
                else:
                    f.write('f ' + ' '.join(str(idx) for idx in face) + '\n')


def export_scaffold_to_obj(json_path: str, obj_path: str):
    """Convert scaffold JSON to OBJ file."""
    
    # Load JSON
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    scaffold = data['scaffold']
    exporter = OBJExporter()

    # ---- Group placements by wall for Boolean subtraction ----
    placements = data.get('placements', [])
    wall_openings: Dict[tuple, List[Dict]] = {}
    for p in placements:
        key = _wall_key(p.get('wall', {}))
        wall_openings.setdefault(key, []).append(p)

    # Export walls (with holes where openings are placed)
    walls = scaffold.get('walls', [])
    walls_with_holes = 0
    print(f"Processing {len(walls)} walls...")
    for wall in walls:
        key = _wall_key(wall)
        if key in wall_openings:
            exporter.add_wall_with_openings(wall, wall_openings[key])
            walls_with_holes += 1
        else:
            exporter.add_wall(wall)
    print(f"  - {walls_with_holes} walls with Boolean-subtracted openings")

    # Export floors
    floors = scaffold.get('floors', [])
    print(f"Processing {len(floors)} floor sections...")
    for floor in floors:
        exporter.add_floor(floor)

    # Export ceilings
    ceilings = scaffold.get('ceilings', [])
    height = scaffold.get('height', 3.0)
    print(f"Processing {len(ceilings)} ceiling sections...")
    for ceiling in ceilings:
        exporter.add_ceiling(ceiling, height)

    # Export openings (windows and doors) as coloured panels
    if placements:
        print(f"Processing {len(placements)} opening placements...")
        window_count = 0
        door_count = 0
        for placement in placements:
            opening_type = placement.get('opening_type', 'window')
            exporter.add_opening(placement, opening_type)
            if opening_type == 'window':
                window_count += 1
            else:
                door_count += 1
        print(f"  - {window_count} windows, {door_count} doors")
    else:
        # Fallback: use cuts data if placements not available
        cuts = data.get('cuts', [])
        if cuts:
            print(f"Processing {len(cuts)} cuts as openings...")
            for cut in cuts:
                exporter.add_cut(cut)
    
    # Export roof mesh
    roof = data.get('roof', {})
    if roof.get('vertices') and roof.get('faces'):
        print(f"Processing roof mesh: {len(roof['vertices'])} vertices, {len(roof['faces'])} faces...")
        exporter.add_roof(roof)
    else:
        print("No roof data found, skipping.")

    # Generate MTL filename
    mtl_path = obj_path.replace('.obj', '.mtl')
    mtl_filename = os.path.basename(mtl_path)
    
    # Export files
    exporter.export_mtl(mtl_path)
    exporter.export_obj(obj_path, mtl_filename)
    
    print(f"\nExport complete!")
    print(f"  OBJ file: {obj_path}")
    print(f"  MTL file: {mtl_path}")
    print(f"  Total vertices: {len(exporter.vertices)}")
    print(f"  Total faces: {len(exporter.faces)}")
    
    return obj_path, mtl_path


def main():
    script_dir = os.path.dirname(__file__)

    parser = argparse.ArgumentParser(
        description="Convert scaffold JSON to OBJ format for Blender"
    )
    parser.add_argument(
        "-i",
        "--input",
        default=os.path.join(script_dir, "output_basic.json"),
        help="Path to input JSON file",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=os.path.join(script_dir, "scaffold.obj"),
        help="Path to output OBJ file",
    )

    args = parser.parse_args()

    print("Converting scaffold to OBJ format")
    print(f"Input:  {args.input}")
    print(f"Output: {args.output}")
    print()

    export_scaffold_to_obj(args.input, args.output)
    
    # print("\n" + "="*50)
    # print("Blender Import Instructions:")
    # print("="*50)
    # print("1. Open Blender")
    # print("2. File -> Import -> Wavefront (.obj)")
    # print(f"3. Select: {os.path.basename(obj_path)}")
    # print("4. Click 'Import OBJ'")
    # print("\nNote: The .mtl file provides material colors.")
    # print("      Keep both files in the same directory.")


if __name__ == "__main__":
    main()
