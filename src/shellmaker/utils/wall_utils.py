"""
Wall geometry helpers: endpoints, normals, and parametric position.

Every wall can be represented in two ways:

1. **General format** – explicit ``start_point`` / ``end_point`` dicts
   with ``x`` and ``y`` keys.  Works for *any* wall angle (axis-aligned,
   diagonal, hexagonal, curved-approximation, …).

2. **Legacy axis-aligned format** – ``type`` ("vertical" / "horizontal"),
   ``position`` (the constant coordinate), ``start`` / ``end`` (the
   varying coordinate range).

The helpers below accept either representation and convert internally.
"""

import math
from typing import Dict, Tuple


def wall_endpoints(wall: Dict) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Return the 2D *(x, y)* start and end points of a wall segment.

    Supports both the general format (``start_point`` / ``end_point``)
    and the legacy axis-aligned format (``type`` / ``position`` /
    ``start`` / ``end``).
    """
    if "start_point" in wall and "end_point" in wall:
        sp = wall["start_point"]
        ep = wall["end_point"]
        return (sp["x"], sp["y"]), (ep["x"], ep["y"])

    # Legacy axis-aligned representation
    if wall.get("type") == "vertical":
        x = wall["position"]
        return (x, wall["start"]), (x, wall["end"])
    else:  # horizontal
        y = wall["position"]
        return (wall["start"], y), (wall["end"], y)


def wall_length(wall: Dict) -> float:
    """Compute the Euclidean length of a wall segment."""
    (sx, sy), (ex, ey) = wall_endpoints(wall)
    return math.hypot(ex - sx, ey - sy)


def compute_wall_normal(wall: Dict) -> Dict:
    """Derive the outward-facing unit normal for a wall.

    Resolution order
    ----------------
    1. Explicit ``normal`` already stored on the wall dict → returned as-is.
    2. ``start_point`` / ``end_point`` present → perpendicular of the
       direction vector, oriented using the ``interior_side`` hint when
       available so the normal points **away** from the building interior.
    3. Legacy axis-aligned format only → inferred from ``type``.

    Returns
    -------
    dict with keys ``x``, ``y``, ``z`` (``z`` is always 0).
    """
    # 1. Pre-computed normal ------------------------------------------------
    if "normal" in wall:
        n = wall["normal"]
        return {"x": float(n.get("x", 0.0)),
                "y": float(n.get("y", 0.0)),
                "z": float(n.get("z", 0.0))}

    # 2. Derive from endpoints ----------------------------------------------
    (sx, sy), (ex, ey) = wall_endpoints(wall)
    dx = ex - sx
    dy = ey - sy
    length = math.hypot(dx, dy)

    if length < 1e-12:
        # Degenerate wall – fall back to +X
        return {"x": 1.0, "y": 0.0, "z": 0.0}

    # Two candidate normals (perpendicular to direction):
    #   n_a = (-dy,  dx) / length   (left-hand side walking start→end)
    #   n_b = ( dy, -dx) / length   (right-hand side)
    # Default to n_a; flip if an interior_side hint tells us n_a points
    # *toward* the interior.
    n_x = -dy / length
    n_y =  dx / length

    interior = wall.get("interior_side")
    if interior is not None:
        mid_x = (sx + ex) / 2
        mid_y = (sy + ey) / 2
        to_interior_x = interior["x"] - mid_x
        to_interior_y = interior["y"] - mid_y
        dot = n_x * to_interior_x + n_y * to_interior_y
        if dot > 0:
            # n_a points toward interior → flip
            n_x, n_y = -n_x, -n_y

    return {"x": n_x, "y": n_y, "z": 0.0}


def position_along_wall(
    wall: Dict,
    t: float,
) -> Tuple[float, float]:
    """Map a 1-D *along-wall* parameter to a 2-D *(x, y)* point.

    ``t`` is in the same coordinate space as ``wall["start"]`` /
    ``wall["end"]`` — i.e. it ranges from ``wall["start"]`` to
    ``wall["end"]``.

    For general (non-axis-aligned) walls ``start`` / ``end`` should be set
    to ``0`` and ``wall_length`` respectively.
    """
    (sx, sy), (ex, ey) = wall_endpoints(wall)
    start = wall.get("start", 0.0)
    end = wall.get("end", wall_length(wall))
    span = end - start
    if abs(span) < 1e-12:
        return sx, sy
    frac = (t - start) / span
    return sx + frac * (ex - sx), sy + frac * (ey - sy)
