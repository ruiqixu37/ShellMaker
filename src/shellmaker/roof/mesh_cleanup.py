"""
Mesh cleanup utilities for roof generation.

Provides self-intersection detection and resolution for merged roof meshes.
Uses ``trimesh`` for robust mesh repair and triangle-triangle intersection
checks.

The main entry point is :func:`clean_roof_mesh`, which takes a raw
``{vertices, faces}`` dict and returns a cleaned version with:

* Fixed normals and consistent winding.
* Degenerate (zero-area) faces removed.
* Duplicate vertices welded.
* Self-intersecting faces detected and resolved.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ====================================================================
# Triangle-triangle intersection (pure numpy, no trimesh needed)
# ====================================================================

def _triangle_normal(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Compute the unit normal of a triangle."""
    e1 = v1 - v0
    e2 = v2 - v0
    n = np.cross(e1, e2)
    length = np.linalg.norm(n)
    if length < 1e-15:
        return np.zeros(3)
    return n / length


def _triangle_area(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> float:
    """Compute the area of a triangle."""
    return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0))


def _triangles_share_edge(f1: List[int], f2: List[int]) -> bool:
    """Return True if two face index lists share at least 2 vertex indices."""
    return len(set(f1) & set(f2)) >= 2


def _triangles_share_vertex(f1: List[int], f2: List[int]) -> bool:
    """Return True if two face index lists share at least 1 vertex index."""
    return len(set(f1) & set(f2)) >= 1


def _ray_triangle_intersect(
    origin: np.ndarray,
    direction: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    eps: float = 1e-8,
) -> Optional[float]:
    """Möller-Trumbore ray-triangle intersection.  Returns *t* or None."""
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(direction, e2)
    a = np.dot(e1, h)
    if abs(a) < eps:
        return None
    f = 1.0 / a
    s = origin - v0
    u = f * np.dot(s, h)
    if u < -eps or u > 1.0 + eps:
        return None
    q = np.cross(s, e1)
    v = f * np.dot(direction, q)
    if v < -eps or u + v > 1.0 + eps:
        return None
    t = f * np.dot(e2, q)
    if t > eps:
        return t
    return None


# ====================================================================
# Self-intersection detection
# ====================================================================

def _detect_self_intersections_bruteforce(
    vertices: np.ndarray,
    faces: np.ndarray,
    skip_adjacent: bool = True,
) -> List[Tuple[int, int]]:
    """Brute-force pairwise triangle intersection check.

    Returns a list of ``(face_i, face_j)`` pairs that intersect.

    This is O(n²) and intended for meshes with < ~10 000 faces (typical
    for procedural roofs).  For larger meshes a BVH is recommended.

    Two faces that share an edge are skipped by default — they are
    topologically adjacent and their shared edge is not a self-intersection.
    """
    n_faces = len(faces)
    intersecting: List[Tuple[int, int]] = []

    for i in range(n_faces):
        fi = faces[i]
        vi = vertices[fi]
        ni = _triangle_normal(vi[0], vi[1], vi[2])
        if np.linalg.norm(ni) < 1e-12:
            continue  # degenerate

        for j in range(i + 1, n_faces):
            fj = faces[j]
            if skip_adjacent and _triangles_share_vertex(fi.tolist(), fj.tolist()):
                continue
            vj = vertices[fj]

            # Quick bounding-box overlap check.
            min_i = vi.min(axis=0)
            max_i = vi.max(axis=0)
            min_j = vj.min(axis=0)
            max_j = vj.max(axis=0)
            if np.any(min_i > max_j + 1e-8) or np.any(min_j > max_i + 1e-8):
                continue

            # Check if any edge of triangle j pierces triangle i (and vice-versa).
            hit = False
            for edge in [(0, 1), (1, 2), (2, 0)]:
                origin = vj[edge[0]]
                direction = vj[edge[1]] - vj[edge[0]]
                length = np.linalg.norm(direction)
                if length < 1e-12:
                    continue
                direction /= length
                t = _ray_triangle_intersect(origin, direction, vi[0], vi[1], vi[2])
                # Scale-adaptive tolerance: 2% of edge length avoids
                # false positives from near-endpoint grazing at boolean
                # union cut lines.
                eps = max(1e-6, length * 0.02)
                if t is not None and eps < t < length - eps:
                    hit = True
                    break
            if not hit:
                for edge in [(0, 1), (1, 2), (2, 0)]:
                    origin = vi[edge[0]]
                    direction = vi[edge[1]] - vi[edge[0]]
                    length = np.linalg.norm(direction)
                    if length < 1e-12:
                        continue
                    direction /= length
                    t = _ray_triangle_intersect(origin, direction, vj[0], vj[1], vj[2])
                    eps = max(1e-6, length * 0.02)
                    if t is not None and eps < t < length - eps:
                        hit = True
                        break
            if hit:
                intersecting.append((i, j))

    return intersecting


# ====================================================================
# Trimesh-based cleanup
# ====================================================================

def _repair_with_trimesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    fix_normals: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Use trimesh to clean a mesh and optionally fix normals/winding.

    Parameters
    ----------
    fix_normals : bool
        If True, run ``fix_inversion``, ``fix_normals``, ``fix_winding``.
        Set to False for open (non-watertight) meshes where these
        heuristics can incorrectly flip face winding.

    Falls back gracefully if trimesh is not installed.
    """
    try:
        import trimesh

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

        # Remove degenerate and duplicate faces.
        if hasattr(mesh, 'remove_degenerate_faces'):
            mesh.remove_degenerate_faces()
        if hasattr(mesh, 'remove_duplicate_faces'):
            mesh.remove_duplicate_faces()

        # Merge close vertices.
        if hasattr(mesh, 'merge_vertices'):
            try:
                mesh.merge_vertices(merge_tex=True, merge_norm=True)
            except TypeError:
                mesh.merge_vertices()

        # Fix normals and winding (only for watertight meshes).
        if fix_normals:
            if hasattr(trimesh.repair, 'fix_inversion'):
                trimesh.repair.fix_inversion(mesh)
            if hasattr(trimesh.repair, 'fix_normals'):
                trimesh.repair.fix_normals(mesh)
            if hasattr(trimesh.repair, 'fix_winding'):
                trimesh.repair.fix_winding(mesh)

        # Remove unreferenced vertices.
        if hasattr(mesh, 'remove_unreferenced_vertices'):
            mesh.remove_unreferenced_vertices()

        return np.array(mesh.vertices), np.array(mesh.faces)
    except ImportError:
        logger.warning("trimesh not installed — skipping trimesh-based repair")
        return vertices, faces
    except Exception as e:
        logger.warning("trimesh repair failed: %s — returning original mesh", e)
        return vertices, faces


def _verify_roof_normals(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Verify that roof faces have outward-pointing normals.

    For roof meshes, non-vertical faces (those with a significant Z
    component in their normal) should generally point **upward** (+Z).
    Vertical or near-vertical faces (skirts, gable end walls) are
    excluded from the vote.

    For flat roofs with both a top cap and bottom cap, we use the
    Z-position of face centroids to distinguish the upper cap from
    the lower cap so the bottom cap's downward normals don't cancel
    the top cap's upward normals.

    For sloped roofs (gable, hip) where faces may not be horizontal,
    we include all upward-tilted faces (|nz| > 0.3) in the vote.
    """
    if len(faces) == 0:
        return vertices, faces

    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths = np.where(lengths < 1e-12, 1.0, lengths)
    normals = normals / lengths

    # Select non-vertical faces (any face with |nz| > 0.3).
    non_vertical_mask = np.abs(normals[:, 2]) > 0.3
    if non_vertical_mask.sum() == 0:
        return vertices, faces

    nv_indices = np.where(non_vertical_mask)[0]
    nv_centroids_z = (v0[nv_indices, 2] + v1[nv_indices, 2] + v2[nv_indices, 2]) / 3.0
    median_z = np.median(nv_centroids_z)

    # Only vote with faces at or above median Z (the "upper" surface).
    upper_mask = nv_centroids_z >= median_z
    upper_normals_z = normals[nv_indices[upper_mask], 2]

    n_up = np.sum(upper_normals_z > 0)
    n_down = np.sum(upper_normals_z < 0)

    if n_down > n_up:
        faces = faces[:, ::-1].copy()

    return vertices, faces


# ====================================================================
# Intersection resolution
# ====================================================================

def _remove_intersecting_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    intersecting_pairs: List[Tuple[int, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Remove the smaller face from each intersecting pair.

    For each pair ``(i, j)``, the face with the smaller area is removed.
    This is a simple heuristic — a full CSG split would be more accurate
    but is much more complex.
    """
    to_remove = set()
    for i, j in intersecting_pairs:
        vi = vertices[faces[i]]
        vj = vertices[faces[j]]
        area_i = _triangle_area(vi[0], vi[1], vi[2])
        area_j = _triangle_area(vj[0], vj[1], vj[2])
        # Remove the smaller face.
        to_remove.add(j if area_j <= area_i else i)

    keep_mask = np.ones(len(faces), dtype=bool)
    for idx in to_remove:
        keep_mask[idx] = False
    new_faces = faces[keep_mask]

    return vertices, new_faces


def _weld_and_clean(
    vertices: List[List[float]],
    faces: List[List[int]],
    eps: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Weld duplicate vertices, remove degenerate faces, return arrays."""
    if not vertices:
        return np.empty((0, 3)), np.empty((0, 3), dtype=int)

    arr = np.array(vertices)
    quantised = np.round(arr / eps).astype(np.int64)
    _, unique_idx, inverse = np.unique(
        quantised, axis=0, return_index=True, return_inverse=True,
    )
    new_verts = arr[unique_idx]
    remap = inverse.tolist()
    new_faces = []
    for f in faces:
        rf = [remap[i] for i in f]
        if len(set(rf)) == len(rf):  # not degenerate
            new_faces.append(rf)

    return new_verts, np.array(new_faces, dtype=int) if new_faces else np.empty((0, 3), dtype=int)


# ====================================================================
# Public API
# ====================================================================

def clean_roof_mesh(
    mesh: Dict,
    resolve_intersections: bool = True,
    use_trimesh: bool = True,
    weld_eps: float = 1e-4,
) -> Dict:
    """Clean a roof mesh: weld, repair, detect & resolve self-intersections.

    Parameters
    ----------
    mesh : dict
        Must contain ``"vertices"`` (list of [x,y,z]) and ``"faces"``
        (list of [i,j,k]).  Additional keys are preserved.
    resolve_intersections : bool
        If True, detect self-intersecting face pairs and remove the offending
        (smaller) face from each pair.
    use_trimesh : bool
        If True and ``trimesh`` is installed, use it for normals / winding
        repair.
    weld_eps : float
        Vertex welding tolerance.

    Returns
    -------
    dict
        Cleaned mesh with same schema as input, plus:
        - ``"self_intersections_found"`` (int)
        - ``"self_intersections_resolved"`` (int)
        - ``"faces_removed"`` (int)
    """
    raw_verts = mesh.get("vertices", [])
    raw_faces = mesh.get("faces", [])

    if not raw_verts or not raw_faces:
        result = dict(mesh)
        result["self_intersections_found"] = 0
        result["self_intersections_resolved"] = 0
        result["faces_removed"] = 0
        return result

    is_flat = mesh.get("type") == "flat" or "_flat_roof_poly_2d" in mesh

    # Step 1: weld duplicate vertices + remove degenerate faces.
    verts, faces = _weld_and_clean(raw_verts, raw_faces, eps=weld_eps)
    n_before = len(faces)

    # Step 2: trimesh-based repair (deduplication only).
    # Skip fix_inversion / fix_normals / fix_winding — those heuristics
    # assume watertight volumes and consistently flip open roof meshes.
    # Our generators already produce correct winding.
    if use_trimesh and not is_flat:
        verts, faces = _repair_with_trimesh(verts, faces, fix_normals=False)
        verts, faces = _verify_roof_normals(verts, faces)

    # Step 3: detect self-intersections.
    n_intersections = 0
    n_resolved = 0
    if resolve_intersections and not is_flat and len(faces) > 0:
        pairs = _detect_self_intersections_bruteforce(verts, faces)
        n_intersections = len(pairs)
        if pairs:
            logger.info("Found %d self-intersecting face pairs — resolving", n_intersections)
            verts, faces = _remove_intersecting_faces(verts, faces, pairs)
            n_resolved = n_intersections

            # Re-run trimesh repair after removal (dedup only).
            if use_trimesh:
                verts, faces = _repair_with_trimesh(verts, faces, fix_normals=False)
                verts, faces = _verify_roof_normals(verts, faces)

            # Verify no remaining intersections (one pass).
            remaining = _detect_self_intersections_bruteforce(verts, faces)
            if remaining:
                logger.warning(
                    "%d self-intersections remain after first pass — "
                    "running a second removal pass", len(remaining),
                )
                verts, faces = _remove_intersecting_faces(verts, faces, remaining)
                n_resolved += len(remaining)
                if use_trimesh:
                    verts, faces = _repair_with_trimesh(verts, faces, fix_normals=False)
                    verts, faces = _verify_roof_normals(verts, faces)

    n_after = len(faces)

    # Build result dict, preserving extra keys from the original.
    result = dict(mesh)
    result["vertices"] = verts.tolist() if isinstance(verts, np.ndarray) else verts
    result["faces"] = faces.tolist() if isinstance(faces, np.ndarray) else faces
    result["self_intersections_found"] = n_intersections
    result["self_intersections_resolved"] = n_resolved
    result["faces_removed"] = n_before - n_after

    return result


def validate_mesh(mesh: Dict) -> Dict:
    """Run validation checks on a roof mesh without modifying it.

    Returns a report dict with:
    - ``"n_vertices"``
    - ``"n_faces"``
    - ``"n_degenerate_faces"``
    - ``"n_self_intersections"``
    - ``"is_clean"`` — True if no degenerate faces and no self-intersections.
    """
    verts = np.array(mesh.get("vertices", []))
    faces_raw = mesh.get("faces", [])

    if len(verts) == 0 or len(faces_raw) == 0:
        return {
            "n_vertices": 0,
            "n_faces": 0,
            "n_degenerate_faces": 0,
            "n_self_intersections": 0,
            "is_clean": True,
        }

    faces = np.array(faces_raw, dtype=int)

    # Count degenerate faces.
    n_degen = 0
    for f in faces:
        if len(set(f.tolist())) < 3:
            n_degen += 1
        elif _triangle_area(verts[f[0]], verts[f[1]], verts[f[2]]) < 1e-10:
            n_degen += 1

    # Count self-intersections.
    pairs = _detect_self_intersections_bruteforce(verts, faces)

    return {
        "n_vertices": len(verts),
        "n_faces": len(faces),
        "n_degenerate_faces": n_degen,
        "n_self_intersections": len(pairs),
        "is_clean": n_degen == 0 and len(pairs) == 0,
    }


# ====================================================================
# Boolean merge of skeleton sub-roof cycles
# ====================================================================

def _cycle_to_closed_volume(
    verts_3d: List[List[float]],
    z_bottom: float,
):
    """Create a watertight trimesh from a skeleton cycle polygon + extrusion.

    The cycle polygon (a convex skeleton face in 3D) is extruded straight
    down to ``z_bottom`` to form a closed prism.

    Returns a ``trimesh.Trimesh`` or *None* if the input is degenerate.
    """
    import trimesh

    n = len(verts_3d)
    if n < 3:
        return None

    top = np.array(verts_3d, dtype=float)          # (n, 3)
    bottom = top.copy()
    bottom[:, 2] = z_bottom                         # project to floor

    all_verts = np.vstack([top, bottom])             # (2n, 3)

    faces = []

    # Top cap — fan from vertex 0 (CCW ⇒ outward normal points up).
    for i in range(1, n - 1):
        faces.append([0, i, i + 1])

    # Bottom cap — fan from vertex n (CW viewed from above ⇒ normal down).
    for i in range(1, n - 1):
        faces.append([n, n + i + 1, n + i])

    # Side walls — one quad (2 tris) per edge.
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])

    mesh = trimesh.Trimesh(
        vertices=all_verts,
        faces=np.array(faces, dtype=int),
        process=False,
    )

    # Ensure consistent outward normals.
    try:
        trimesh.repair.fix_normals(mesh)
    except Exception:
        pass

    return mesh


def boolean_merge_roof_cycles(
    cycle_vertices_3d: List[List[List[float]]],
    base_z: float,
    z_offset: float = 1.0,
    min_face_area: float = 1e-8,
) -> Optional[Dict]:
    """Boolean-union per-cycle sub-roof prisms and extract the roof surface.

    For concave floor plans the straight-skeleton produces cycle polygons
    whose 3-D roof surfaces intersect at valley lines.  This function
    resolves those intersections cleanly:

    1. Each skeleton cycle polygon is extruded downward to ``base_z − z_offset``
       to form a watertight prism.
    2. All prisms are boolean-unioned (via ``trimesh`` / manifold).
    3. Only the upward-facing faces above the extrusion floor are kept —
       these are the merged roof surface with valleys properly cut.

    Parameters
    ----------
    cycle_vertices_3d : list of per-cycle 3-D vertex lists
        (as produced by ``skeleton_to_roof_mesh`` with ``cycle_vertices_3d``).
    base_z : eave height (Z of boundary vertices).
    z_offset : depth below ``base_z`` for the extrusion floor.
    min_face_area : discard faces smaller than this (cleanup).

    Returns
    -------
    Mesh dict ``{"vertices", "faces", "type"}`` or *None* on failure.
    """
    try:
        import trimesh
    except ImportError:
        logger.warning("trimesh not available — cannot boolean-merge sub-roofs")
        return None

    z_bottom = base_z - z_offset

    # 1. Build one closed volume per skeleton cycle.
    volumes: list = []
    for cv in cycle_vertices_3d:
        vol = _cycle_to_closed_volume(cv, z_bottom)
        if vol is not None and vol.is_volume:
            volumes.append(vol)

    if not volumes:
        logger.warning("No valid volumes produced for boolean merge")
        return None

    # 2. Boolean-union all volumes.
    if len(volumes) == 1:
        merged = volumes[0]
    else:
        try:
            merged = trimesh.boolean.union(volumes)
        except Exception as exc:
            logger.warning("Boolean union failed (%s) — falling back", exc)
            return None

    if merged is None or len(merged.faces) == 0:
        return None

    # 3. Extract roof surface (upward-facing faces above extrusion floor).
    normals = merged.face_normals
    verts = np.array(merged.vertices)
    faces = np.array(merged.faces, dtype=int)

    keep_indices: List[int] = []
    for idx in range(len(faces)):
        # Only upward-facing faces.
        if normals[idx, 2] <= 0.01:
            continue
        # Skip faces entirely at or below the extrusion floor.
        face_z = verts[faces[idx], 2]
        if np.all(face_z < z_bottom + 0.01):
            continue
        # Skip degenerate tiny faces.
        v0, v1, v2 = verts[faces[idx][0]], verts[faces[idx][1]], verts[faces[idx][2]]
        area = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0))
        if area < min_face_area:
            continue
        keep_indices.append(idx)

    if not keep_indices:
        return None

    kept_faces = faces[keep_indices]

    # Re-index vertices to remove unused ones.
    used_verts = np.unique(kept_faces.ravel())
    remap = {int(old): new for new, old in enumerate(used_verts)}
    new_verts = verts[used_verts]
    new_faces = np.array([[remap[int(v)] for v in f] for f in kept_faces], dtype=int)

    logger.info(
        "Boolean merge: %d cycles → %d verts, %d faces (from %d union faces)",
        len(cycle_vertices_3d), len(new_verts), len(new_faces), len(faces),
    )

    return {
        "vertices": new_verts.tolist(),
        "faces": new_faces.tolist(),
        "type": "skeleton-hip-boolean",
    }
