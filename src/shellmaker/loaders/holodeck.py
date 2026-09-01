"""
Parse Holodeck-style JSON scenes and build a ShellMaker scaffold.

Usage:
    python -m shellmaker.loaders.holodeck \
        --input data/holodeck/a_bakery.json \
        --output results/holodeck_scaffold.json
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Any, Dict, List, Optional, Tuple


def _load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _room_centroids(rooms: List[Dict[str, Any]]) -> Dict[str, Tuple[float, float]]:
    centroids: Dict[str, Tuple[float, float]] = {}
    for room in rooms:
        pts = room.get("full_vertices") or room.get("floorPolygon") or []
        # pts may be list of [x, z] or list of dicts with x/z
        coords = []
        for p in pts:
            if isinstance(p, dict):
                coords.append((float(p.get("x", 0.0)), float(p.get("z", 0.0))))
            elif isinstance(p, (list, tuple)) and len(p) >= 2:
                coords.append((float(p[0]), float(p[1])))
        if coords:
            cx = sum(x for x, _ in coords) / len(coords)
            cz = sum(z for _, z in coords) / len(coords)
            centroids[room.get("id", "")] = (cx, cz)
    return centroids


def _extract_segment(wall: Dict[str, Any]) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    seg = wall.get("segment")
    if isinstance(seg, list) and len(seg) >= 2:
        a, b = seg[0], seg[1]
        if isinstance(a, (list, tuple)) and len(a) >= 2 and isinstance(b, (list, tuple)) and len(b) >= 2:
            return (float(a[0]), float(a[1])), (float(b[0]), float(b[1]))

    # Fallback: use polygon bottom edge if available
    poly = wall.get("polygon") or []
    if isinstance(poly, list) and len(poly) >= 2:
        # keep points with y==0 if present
        bottom = [p for p in poly if isinstance(p, dict) and float(p.get("y", 0.0)) == 0.0]
        if len(bottom) >= 2:
            p0, p1 = bottom[0], bottom[1]
            return (float(p0.get("x", 0.0)), float(p0.get("z", 0.0))), (float(p1.get("x", 0.0)), float(p1.get("z", 0.0)))
    return None


def _compute_wall_normal_inline(wall: Dict[str, Any]) -> Dict[str, float]:
    """Compute outward-facing unit normal for an axis-aligned wall.

    Uses ``interior_side`` to orient the normal away from the building
    interior.  This is a self-contained version that avoids importing
    from ``shellmaker.utils.wall_utils`` (which may not be on sys.path
    when this script is run standalone).
    """
    sp = wall.get("start_point", {})
    ep = wall.get("end_point", {})
    sx, sy = sp.get("x", 0.0), sp.get("y", 0.0)
    ex, ey = ep.get("x", 0.0), ep.get("y", 0.0)
    dx = ex - sx
    dy = ey - sy
    length = math.hypot(dx, dy)
    if length < 1e-12:
        return {"x": 1.0, "y": 0.0, "z": 0.0}

    # Candidate normal (left-hand perpendicular).
    n_x = -dy / length
    n_y = dx / length

    interior = wall.get("interior_side")
    if interior is not None:
        mid_x = (sx + ex) / 2
        mid_y = (sy + ey) / 2
        to_int_x = interior["x"] - mid_x
        to_int_y = interior["y"] - mid_y
        if n_x * to_int_x + n_y * to_int_y > 0:
            n_x, n_y = -n_x, -n_y

    return {"x": n_x, "y": n_y, "z": 0.0}


def _build_walls(data: Dict[str, Any], wall_thickness: float = 0.2) -> List[Dict[str, Any]]:
    walls_out: List[Dict[str, Any]] = []
    rooms = data.get("rooms", [])
    centroids = _room_centroids(rooms)
    eps = 1e-6

    for w in data.get("walls", []):
        seg = _extract_segment(w)
        if not seg:
            continue

        (x1, z1), (x2, z2) = seg
        room_id = w.get("roomId", "")
        cx, cz = centroids.get(room_id, ((x1 + x2) / 2.0, (z1 + z2) / 2.0))

        # Map Holodeck (x, z) -> scaffold (x, y)
        sx, sy = x1, z1
        ex, ey = x2, z2

        dx = abs(sx - ex)
        dy = abs(sy - ey)
        if dx < eps:
            wall_type = "vertical"
            position = sx
            start = min(sy, ey)
            end = max(sy, ey)
            start_point = {"x": position, "y": start}
            end_point = {"x": position, "y": end}
        elif dy < eps:
            wall_type = "horizontal"
            position = sy
            start = min(sx, ex)
            end = max(sx, ex)
            start_point = {"x": start, "y": position}
            end_point = {"x": end, "y": position}
        else:
            wall_type = "general"
            start = 0.0
            end = math.hypot(ex - sx, ey - sy)
            position = 0.0
            start_point = {"x": sx, "y": sy}
            end_point = {"x": ex, "y": ey}

        wall_height = float(w.get("height", data.get("wall_height", 3.0)))

        wall_out = {
            "id": w.get("id", ""),
            "room_id": room_id,
            "material": w.get("material", {}),
            "type": wall_type,
            "position": position,
            "start": start,
            "end": end,
            "height": wall_height,
            "thickness": wall_thickness,
            "start_point": start_point,
            "end_point": end_point,
            "interior_side": {"x": float(cx), "y": float(cz)},
        }
        wall_out["normal"] = _compute_wall_normal_inline(wall_out)
        walls_out.append(wall_out)

    return walls_out


def _build_floors_and_ceilings(data: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    floors: List[Dict[str, Any]] = []
    ceilings: List[Dict[str, Any]] = []

    wall_height = float(data.get("wall_height", 3.0))

    for room in data.get("rooms", []):
        pts = room.get("full_vertices") or room.get("floorPolygon") or []
        coords = []
        for p in pts:
            if isinstance(p, dict):
                coords.append((float(p.get("x", 0.0)), float(p.get("z", 0.0))))
            elif isinstance(p, (list, tuple)) and len(p) >= 2:
                coords.append((float(p[0]), float(p[1])))
        if not coords:
            continue

        xs = [x for x, _ in coords]
        ys = [z for _, z in coords]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        floor = {
            "x": x_min,
            "y": y_min,
            "width": x_max - x_min,
            "depth": y_max - y_min,
            "elevation": 0.0,
            "room_id": room.get("id", ""),
        }
        ceiling = {
            "x": x_min,
            "y": y_min,
            "width": x_max - x_min,
            "depth": y_max - y_min,
            "elevation": wall_height,
            "room_id": room.get("id", ""),
        }
        floors.append(floor)
        ceilings.append(ceiling)

    return floors, ceilings


def _convert_doors(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert Holodeck door entries into scaffold-format dicts.

    Each returned dict contains:
    - ``id``, ``assetId``, ``room0``, ``room1``
    - ``wall0``, ``wall1`` — wall IDs the door sits between
    - ``holePolygon`` — ``[{x_min, y_min}, {x_max, y_max}]`` in wall-local 2D
    - ``assetPosition`` — centre in wall-local 2D
    - ``world_position`` — approximate world-space centre ``{x, y, z}``
    - ``width``, ``height`` — hole dimensions in metres
    """
    doors_out: List[Dict[str, Any]] = []
    wall_height = float(data.get("wall_height", 3.0))

    # Build a lookup from wall id → wall dict so we can recover the 3D frame.
    wall_map: Dict[str, Dict[str, Any]] = {}
    for w in data.get("walls", []):
        wall_map[w.get("id", "")] = w

    for door in data.get("doors", []):
        hp = door.get("holePolygon", [])
        if len(hp) < 2:
            continue
        # holePolygon: [{x_min, y_min, z}, {x_max, y_max, z}]
        x_min = float(hp[0].get("x", 0))
        y_min = float(hp[0].get("y", 0))
        x_max = float(hp[1].get("x", 0))
        y_max = float(hp[1].get("y", 0))

        width = abs(x_max - x_min)
        height = abs(y_max - y_min)

        ap = door.get("assetPosition", {})
        center_u = float(ap.get("x", (x_min + x_max) / 2))
        center_v = float(ap.get("y", (y_min + y_max) / 2))

        # World position from the bottom-start corner of the hole.
        # The assembler (_transform_part) anchors bb_min at the
        # translation point, so this must be the scaffold-space min
        # corner, NOT the centre.
        #
        # When the wall's û direction is negative in scaffold coords
        # (e.g., east walls where p3.z < p0.z), wall-local x_min maps
        # to the scaffold-max coordinate, not scaffold-min.  Compute
        # both horizontal corners and pick the scaffold-space minimum.
        corner_a = _hole_to_world(wall_map, door.get("wall0", ""), x_min, y_min)
        corner_b = _hole_to_world(wall_map, door.get("wall0", ""), x_max, y_min)
        # Scaffold coords: sx = holo_x, sy = holo_z, sz = holo_y.
        # Pick the corner whose scaffold (x, y) values are both ≤ the other.
        world_pos = _pick_scaffold_min_corner(corner_a, corner_b)

        doors_out.append({
            "id": door.get("id", ""),
            "assetId": door.get("assetId", ""),
            "room0": door.get("room0", ""),
            "room1": door.get("room1", ""),
            "wall0": door.get("wall0", ""),
            "wall1": door.get("wall1", ""),
            "holePolygon": [
                {"x": x_min, "y": y_min},
                {"x": x_max, "y": y_max},
            ],
            "assetPosition": {"x": center_u, "y": center_v},
            "world_position": world_pos,
            "width": width,
            "height": height,
        })
    return doors_out


def _convert_windows(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert Holodeck window entries into scaffold-format dicts.

    Same schema as ``_convert_doors`` but for windows.
    """
    windows_out: List[Dict[str, Any]] = []

    wall_map: Dict[str, Dict[str, Any]] = {}
    for w in data.get("walls", []):
        wall_map[w.get("id", "")] = w

    for win in data.get("windows", []):
        hp = win.get("holePolygon", [])
        if len(hp) < 2:
            continue
        x_min = float(hp[0].get("x", 0))
        y_min = float(hp[0].get("y", 0))
        x_max = float(hp[1].get("x", 0))
        y_max = float(hp[1].get("y", 0))

        width = abs(x_max - x_min)
        height = abs(y_max - y_min)

        ap = win.get("assetPosition", {})
        center_u = float(ap.get("x", (x_min + x_max) / 2))
        center_v = float(ap.get("y", (y_min + y_max) / 2))

        # Bottom-start corner, not centre (see _convert_doors comment).
        # When the wall's û direction is negative in scaffold coords,
        # wall-local x_min maps to the scaffold-max coordinate.  Compute
        # both horizontal corners and pick the scaffold-space minimum.
        corner_a = _hole_to_world(wall_map, win.get("wall0", ""), x_min, y_min)
        corner_b = _hole_to_world(wall_map, win.get("wall0", ""), x_max, y_min)
        world_pos = _pick_scaffold_min_corner(corner_a, corner_b)

        windows_out.append({
            "id": win.get("id", ""),
            "assetId": win.get("assetId", ""),
            "room0": win.get("room0", ""),
            "room1": win.get("room1", win.get("roomId", "")),
            "wall0": win.get("wall0", ""),
            "wall1": win.get("wall1", ""),
            "holePolygon": [
                {"x": x_min, "y": y_min},
                {"x": x_max, "y": y_max},
            ],
            "assetPosition": {"x": center_u, "y": center_v},
            "world_position": world_pos,
            "width": width,
            "height": height,
            "roomId": win.get("roomId", ""),
        })
    return windows_out


def _convert_furniture(data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert Holodeck objects (furniture / equipment) into scaffold-format dicts.

    Each dict contains:
    - ``id``, ``assetId``, ``roomId``
    - ``position`` — ``{x, y, z}`` in world space (Y-up)
    - ``rotation`` — ``{x, y, z}`` in degrees
    - ``bounding_box`` — ``{width, depth, height}`` in *metres*
      (derived from ``vertices`` footprint in cm if available)
    """
    furniture_out: List[Dict[str, Any]] = []
    for obj in data.get("objects", []):
        pos = obj.get("position", {})
        rot = obj.get("rotation", {})

        # Derive bounding box from ``vertices`` (cm footprint on XZ floor).
        verts = obj.get("vertices", [])
        if verts and len(verts) >= 2:
            xs = [v[0] for v in verts]
            zs = [v[1] for v in verts]
            width_cm = max(xs) - min(xs)
            depth_cm = max(zs) - min(zs)
            bbox = {
                "width": width_cm / 100.0,
                "depth": depth_cm / 100.0,
                "height": float(pos.get("y", 0.5)) * 2,  # rough estimate
            }
        else:
            bbox = {"width": 0.2, "depth": 0.2, "height": 0.1}

        furniture_out.append({
            "id": obj.get("id", ""),
            "assetId": obj.get("assetId", ""),
            "roomId": obj.get("roomId", ""),
            "position": {
                "x": float(pos.get("x", 0)),
                "y": float(pos.get("y", 0)),
                "z": float(pos.get("z", 0)),
            },
            "rotation": {
                "x": float(rot.get("x", 0)),
                "y": float(rot.get("y", 0)),
                "z": float(rot.get("z", 0)),
            },
            "bounding_box": bbox,
            "object_name": obj.get("object_name", obj.get("id", "")),
        })
    return furniture_out


def _pick_scaffold_min_corner(
    a: Dict[str, float], b: Dict[str, float]
) -> Dict[str, float]:
    """Return whichever Holodeck Y-up corner gives the smaller scaffold position.

    The assembler treats ``world_position`` as the bottom-left start of
    the opening and extends in the positive scaffold direction.
    Scaffold coords: ``sx = holo_x, sy = holo_z, sz = holo_y``.
    We need the corner with the minimum ``(sx, sy)`` — i.e. the minimum
    ``(holo_x, holo_z)`` — so the opening extends toward the other corner.
    Both corners share the same ``holo_y`` (height) because they differ
    only along the wall.
    """
    # Along-wall axes in scaffold space.
    a_xy = (a["x"], a["z"])     # scaffold (x, y)
    b_xy = (b["x"], b["z"])
    # Compare the axis that actually differs (the along-wall one).
    if a_xy <= b_xy:
        return a
    return b


def _hole_to_world(
    wall_map: Dict[str, Dict[str, Any]],
    wall_id: str,
    center_u: float,
    center_v: float,
) -> Dict[str, float]:
    """Map a wall-local ``(u, v)`` position to approximate world ``{x, y, z}``.

    Uses the wall's ``polygon`` (4-vertex 3D quad) to build the local
    frame ``û, v̂`` described in coordinate_transform_summary.md.
    Falls back to ``{0, 0, 0}`` if the wall is not found.
    """
    wall = wall_map.get(wall_id)
    if not wall:
        return {"x": 0.0, "y": 0.0, "z": 0.0}

    poly = wall.get("polygon", [])
    if len(poly) < 4:
        # Fall back: use the wall segment on the XZ floor plane.
        seg = _extract_segment(wall)
        if seg:
            (sx, sz), (ex, ez) = seg
            t = center_u / max(math.hypot(ex - sx, ez - sz), 1e-6)
            return {
                "x": sx + t * (ex - sx),
                "y": center_v,
                "z": sz + t * (ez - sz),
            }
        return {"x": 0.0, "y": 0.0, "z": 0.0}

    def _v(p):
        if isinstance(p, dict):
            return (float(p.get("x", 0)), float(p.get("y", 0)), float(p.get("z", 0)))
        return (float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0)

    p0 = _v(poly[0])
    p1 = _v(poly[1])
    p3 = _v(poly[3])

    # û = normalize(p3 - p0), v̂ = normalize(p1 - p0)
    def _sub(a, b):
        return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

    def _norm(v):
        ln = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
        if ln < 1e-12:
            return (0, 0, 0)
        return (v[0] / ln, v[1] / ln, v[2] / ln)

    u_hat = _norm(_sub(p3, p0))
    v_hat = _norm(_sub(p1, p0))

    return {
        "x": p0[0] + center_u * u_hat[0] + center_v * v_hat[0],
        "y": p0[1] + center_u * u_hat[1] + center_v * v_hat[1],
        "z": p0[2] + center_u * u_hat[2] + center_v * v_hat[2],
    }


def _get_floor_polygons_2d(data: Dict[str, Any]) -> List[List[Tuple[float, float]]]:
    """Extract 2D floor polygons (XZ projection) from Holodeck rooms.

    Returns a list of polygons, each a list of ``(x, z)`` tuples.
    """
    polys: List[List[Tuple[float, float]]] = []
    for room in data.get("rooms", []):
        pts = room.get("floorPolygon") or room.get("full_vertices") or []
        coords: List[Tuple[float, float]] = []
        for p in pts:
            if isinstance(p, dict):
                coords.append((float(p.get("x", 0)), float(p.get("z", 0))))
            elif isinstance(p, (list, tuple)) and len(p) >= 2:
                coords.append((float(p[0]), float(p[1])))
        if coords:
            polys.append(coords)
    return polys


def build_scaffold(data: Dict[str, Any], wall_thickness: float = 0.2) -> Dict[str, Any]:
    walls = _build_walls(data, wall_thickness=wall_thickness)
    floors, ceilings = _build_floors_and_ceilings(data)
    wall_height = float(data.get("wall_height", 3.0))

    scaffold = {
        "walls": walls,
        "floors": floors,
        "ceilings": ceilings,
        "height": wall_height,
        "wall_thickness": wall_thickness,
        "metadata": {
            "source": "holodeck",
        },
    }
    return scaffold


def build_scaffold_full(data: Dict[str, Any], wall_thickness: float = 0.2) -> Dict[str, Any]:
    """Build scaffold with doors, windows, furniture, and floor polygons.

    Returns the same scaffold dict as :func:`build_scaffold` plus:
    - ``existing_doors`` — converted door placements
    - ``existing_windows`` — converted window placements
    - ``existing_furniture`` — converted furniture objects
    - ``floor_polygons_2d`` — list of 2D ``(x, z)`` floor polygons
    - ``holodeck_query`` — original scene description if available
    - ``room_materials`` — per-room wall / floor materials
    """
    scaffold = build_scaffold(data, wall_thickness=wall_thickness)
    scaffold["existing_doors"] = _convert_doors(data)
    scaffold["existing_windows"] = _convert_windows(data)
    scaffold["existing_furniture"] = _convert_furniture(data)
    scaffold["floor_polygons_2d"] = _get_floor_polygons_2d(data)

    # Preserve scene query / description for style inference.
    scaffold["holodeck_query"] = data.get("query", "")

    # Per-room materials (wallMaterial / floorMaterial).
    room_mats: Dict[str, Dict[str, Any]] = {}
    for room in data.get("rooms", []):
        rid = room.get("id", "")
        room_mats[rid] = {
            "wallMaterial": room.get("wallMaterial") or room.get("wall_design", {}).get("material"),
            "floorMaterial": room.get("floorMaterial") or room.get("floor_design", {}).get("material"),
        }
    scaffold["room_materials"] = room_mats

    return scaffold


def analyze(path: str) -> Dict[str, Any]:
    data = _load_json(path)
    doors = data.get("doors", [])
    windows = data.get("windows", [])
    rooms = data.get("rooms", [])
    walls = data.get("walls", [])

    print(f"Doors: {len(doors)}")
    print(f"Windows: {len(windows)}")
    print(f"Rooms: {len(rooms)}")
    print(f"Walls: {len(walls)}")

    if doors:
        print("Door[0] keys:", sorted(doors[0].keys()))
    if windows:
        print("Window[0] keys:", sorted(windows[0].keys()))
    if rooms:
        print("Room[0] keys:", sorted(rooms[0].keys()))
    if walls:
        print("Wall[0] keys:", sorted(walls[0].keys()))

    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Holodeck JSON and build a scaffold")
    parser.add_argument("--input", "-i", required=True, help="Path to Holodeck JSON")
    parser.add_argument("--output", "-o", required=True, help="Output scaffold JSON")
    parser.add_argument("--wall_thickness", type=float, default=0.2, help="Wall thickness (m)")
    args = parser.parse_args()

    data = analyze(args.input)
    scaffold = build_scaffold(data, wall_thickness=args.wall_thickness)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"scaffold": scaffold}, f, indent=2)

    print(f"Saved scaffold to: {args.output}")


if __name__ == "__main__":
    main()