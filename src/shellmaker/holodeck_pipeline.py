"""
Holodeck partial-house pipeline.

Replaces door/window placeholders in a Holodeck scene (JSON + optional GLB)
with Trellis-generated assets, adds wall textures and roof structures.

This module is extracted from ``pipeline.py`` so that the main
``BuildingExteriorPipeline`` stays focused on the occupancy-grid path.
"""

from __future__ import annotations

import logging
import math
import os
import time
from typing import Dict, List, Optional

from .models import BuildingDataDict
from .utils.prompt_utils import build_trellis_prompt, extract_part_style

logger = logging.getLogger(__name__)


# ======================================================================
# Holodeck helper functions (stateless, operate on pipeline instance)
# ======================================================================

def _generate_replacement_asset(
    pipeline,
    asset_id: str,
    category: str,
    style: str,
    width: float,
    height: float,
    cache: Dict[str, Dict],
) -> Dict:
    """Generate (or retrieve from cache) a Trellis asset for a door/window.

    Resolution order:
    1. In-memory cache hit → return immediately.
    2. Existing GLB in ``output_dir`` matching the category/size → reuse.
    3. Trellis text-to-3D generation (if enabled) → generate new GLB.
    4. Fallback → placeholder with no GLB.

    Returns an asset dict with ``"glb"`` path (or *None* if nothing is
    available).
    """
    cache_key = f"{category}_{asset_id}"
    if cache_key in cache:
        return cache[cache_key]

    # Determine a size hint from the Holodeck assetId.
    # assetId examples: "Doorway_Double_1", "Window_Fixed_96x72"
    asset_lower = asset_id.lower()
    if "double" in asset_lower or "wide" in asset_lower:
        size = "double" if category == "door" else "large"
    elif "small" in asset_lower or "narrow" in asset_lower:
        size = "small" if category == "window" else "standard"
    elif "large" in asset_lower or "panoramic" in asset_lower:
        size = "large"
    else:
        size = "standard"

    prompt = build_trellis_prompt(style=style, category=category, size=size)
    if category == "door":
        try:
            door_prompts, _ = pipeline.parts_generator.get_door_entrance_prompt_bundle(
                style_prompt=style,
            )
            prompt = door_prompts.get(size, prompt)
        except Exception as exc:
            logger.debug("Door entrance prompt refinement unavailable: %s", exc)

    asset: Dict = {"glb": None, "prompt": prompt, "source": "placeholder"}

    # ------------------------------------------------------------------
    # Try to recycle an existing GLB from the output (pretrained_parts)
    # directory.  Match by category and pick the best size variant.
    # ------------------------------------------------------------------
    recycled = _find_existing_glb(pipeline, category, width, height)
    if recycled:
        asset = {
            "glb": recycled,
            "prompt": prompt,
            "source": "recycled",
        }
        logger.info("Recycled existing GLB for %s → %s", cache_key, recycled)
        cache[cache_key] = asset
        return asset

    # ------------------------------------------------------------------
    # Fall back to Trellis generation if enabled.
    # ------------------------------------------------------------------
    can_generate = (
        pipeline.parts_generator.model_path
        or pipeline.parts_generator.backend == "trellis2"
    )
    if pipeline.parts_generator.use_pretrained and can_generate:
        try:
            client = pipeline.parts_generator._get_trellis_client()
            result = client.generate(
                prompt=prompt,
                tag=cache_key,
                save_video=pipeline.parts_generator.save_video,
            )
            asset = result
            asset["source"] = "trellis"
            logger.info("Generated Trellis asset for %s → %s", cache_key, result.get("glb"))
        except Exception as exc:
            logger.error(
                "Trellis generation FAILED for asset_id='%s' prompt='%s': %s",
                asset_id, prompt, exc,
                exc_info=True,
            )
            # Write error record next to output.json for traceability.
            import json as _json
            err_path = os.path.join(
                os.path.abspath(pipeline.parts_generator.output_dir),
                "..",
                "generation_errors.json",
            )
            err_entry = {
                "asset_id": asset_id,
                "category": category,
                "prompt": prompt,
                "error": str(exc),
            }
            existing: list = []
            if os.path.exists(err_path):
                try:
                    with open(err_path) as _f:
                        existing = _json.load(_f)
                except Exception:
                    existing = []
            existing.append(err_entry)
            os.makedirs(os.path.dirname(err_path), exist_ok=True)
            with open(err_path, "w") as _f:
                _json.dump(existing, _f, indent=2)
            raise
    else:
        logger.info("Trellis not enabled and no recycled GLB found for %s", cache_key)

    cache[cache_key] = asset
    return asset


def _find_existing_glb(
    pipeline, category: str, width: float, height: float
) -> Optional[str]:
    """Search ``output_dir`` for a pre-generated GLB that matches *category*.

    Looks for subdirectories whose name starts with ``<category>_`` and
    contain a ``.glb`` file.  When multiple candidates exist, pick the
    one whose name is the best match for the requested size (standard /
    wide / large / small / double) based on simple heuristics.

    Returns the absolute GLB path, or *None*.
    """
    output_dir = os.path.abspath(pipeline.parts_generator.output_dir)
    if not os.path.isdir(output_dir):
        return None

    candidates: list = []
    for entry in os.listdir(output_dir):
        entry_lower = entry.lower()
        if not entry_lower.startswith(f"{category}_"):
            continue
        sub = os.path.join(output_dir, entry)
        if not os.path.isdir(sub):
            continue
        glbs = [f for f in os.listdir(sub) if f.endswith(".glb")]
        if glbs:
            candidates.append((entry_lower, os.path.join(sub, glbs[0])))

    if not candidates:
        return None

    # Heuristic size matching: pick a "standard" variant by default,
    # "wide"/"double" for wide doors, "large" for big windows, etc.
    aspect = width / max(height, 1e-6)
    if category == "door":
        if aspect > 1.2 or width > 1.8:
            preferred = ["double", "wide", "standard"]
        else:
            preferred = ["standard", "wide", "double"]
    else:  # window
        if width > 1.5 or height > 1.5:
            preferred = ["large", "standard", "small"]
        elif width < 0.6 and height < 0.6:
            preferred = ["small", "standard", "large"]
        else:
            preferred = ["standard", "large", "small"]

    for pref in preferred:
        for name, path in candidates:
            if pref in name:
                return path

    # No preference matched — return the first candidate.
    return candidates[0][1]


def _build_holodeck_placement(
    opening: Dict,
    category: str,
    world_pos: Dict,
    trellis_asset: Dict,
    scaffold: Dict,
) -> Dict:
    """Build an ``inserted_parts``-compatible placement dict.

    The transform places the part at the world position derived from
    the Holodeck wall-local frame, matching the schema expected by
    ``assemble_scene.place_parts``.
    """
    width = opening["width"]
    height = opening["height"]

    # Find the scaffold wall that this opening belongs to.
    wall0_id = opening.get("wall0", "")
    matched_wall = None
    for w in scaffold.get("walls", []):
        if w.get("id", "") == wall0_id:
            matched_wall = w
            break

    # Compute rotation: align part face normal with wall normal.
    rx = math.pi / 2  # pitch: Y-up → Z-up
    ry = 0.0
    rz = 0.0

    if matched_wall:
        normal = matched_wall.get("normal", {})
        nx = float(normal.get("x", 0))
        ny = float(normal.get("y", 0))
        if abs(nx) > 1e-9 or abs(ny) > 1e-9:
            rz = math.atan2(nx, -ny)

    # world_pos is in Holodeck Y-up coords (x=right, y=up, z=forward).
    # Convert to scaffold Z-up coords: scaffold_x = holo_x,
    # scaffold_y = holo_z, scaffold_z = holo_y.
    hx = float(world_pos.get("x", 0))
    hy = float(world_pos.get("y", 0))  # Holodeck height (up)
    hz = float(world_pos.get("z", 0))  # Holodeck forward
    wx = hx       # scaffold x = holodeck x
    wy = hz       # scaffold y = holodeck z (forward)
    wz = hy       # scaffold z = holodeck y (height)

    return {
        "opening_type": category,
        "wall_id": wall0_id,
        "position": {"x": wx, "y": wy, "z": wz},
        "dimensions": {"width": width, "height": height},
        "transform": {
            "translation": [wx, wy, wz],
            "rotation": [rx, ry, rz],
            "scale": [1.0, 1.0, 1.0],
        },
        "part": {
            "type": category,
            "name": opening.get("id", f"{category}_holodeck"),
            "width": width,
            "height": height,
            "assets": trellis_asset,
            "source": trellis_asset.get("source", "placeholder"),
            "holodeck_asset_id": opening.get("assetId", ""),
        },
    }


def _build_holodeck_cut(
    opening: Dict, scaffold: Dict, opening_type: str,
) -> Optional[Dict]:
    """Build a ``cuts``-compatible dict for wall boolean subtraction.

    Returns *None* if the matching wall cannot be found.
    """
    wall0_id = opening.get("wall0", "")
    matched_wall = None
    for w in scaffold.get("walls", []):
        if w.get("id", "") == wall0_id:
            matched_wall = w
            break

    if not matched_wall:
        return None

    world_pos = opening.get("world_position", {"x": 0, "y": 0, "z": 0})
    # Convert Holodeck Y-up to scaffold Z-up:
    # scaffold_x = holo_x, scaffold_y = holo_z, scaffold_z = holo_y
    hx = float(world_pos.get("x", 0))
    hy = float(world_pos.get("y", 0))
    hz = float(world_pos.get("z", 0))
    return {
        "wall_reference": {
            "type": matched_wall.get("type", ""),
            "position": matched_wall.get("position", 0),
            "start": matched_wall.get("start", 0),
            "end": matched_wall.get("end", 0),
        },
        "position": {
            "x": hx,
            "y": hz,
            "z": hy,
        },
        "width": opening["width"],
        "height": opening["height"],
        "opening_type": opening_type,
    }


# ======================================================================
# Main Holodeck pipeline entry point
# ======================================================================

def generate_from_holodeck(
    pipeline,
    holodeck_json_path: str,
    style_prompt: str,
    holodeck_glb_path: Optional[str] = None,
    wall_texture_dir: Optional[str] = None,
    roof_texture_dir: Optional[str] = None,
    roof_type: Optional[str] = None,
    roof_mode: Optional[str] = None,
    roof_shape: Optional[str] = None,
    holodeck_roof: bool = False,
    shell_only: bool = False,
    dry_run: bool = False,
    exterior_only: bool = False,
) -> BuildingDataDict:
    """Generate a building from a Holodeck scene (JSON + optional GLB).

    Replaces door/window placeholders with Trellis-generated assets.
    Adds wall textures and roof structures.

    This is a free function that operates on a ``BuildingExteriorPipeline``
    instance passed as *pipeline*.

    Args:
        pipeline: A ``BuildingExteriorPipeline`` instance.
        holodeck_json_path: Path to the Holodeck scene JSON.
        style_prompt: Text description of desired architectural style.
        holodeck_glb_path: Path to the pre-built Holodeck GLB file.
            If *None*, only the JSON is used (no mesh preservation).
        wall_texture_dir: Explicit wall texture directory override.
        roof_texture_dir: Explicit roof texture directory override
            (skips CLIP selection for roof).
        roof_type: Force a roof type (flat/gable/hip/pyramid/half-hip).
        roof_mode: Override roof mode ("whole" / "subdivided" / None).
            None = use constructor default.
        roof_shape: Override roof shape ("bbox" / "conformal" / None).
            None = use constructor default.
        holodeck_roof: If True, generate a roof from the Holodeck
            floor polygons.  If False (default), skip roof.

    Returns:
        Dictionary containing the complete building data, compatible
        with the existing ``export_to_json`` and ``assemble_scene``
        pipeline.
    """
    from .loaders.holodeck import (
        _load_json,
        build_scaffold_full,
    )

    logger.info("Starting Holodeck partial-house pipeline...")
    _t_pipeline_start = time.perf_counter()
    _step_times: List[tuple] = []
    pipeline._reset_texture_selection_state()

    # ------------------------------------------------------------------
    # Step H1: Load Holodeck JSON → scaffold + doors/windows/furniture
    # ------------------------------------------------------------------
    _t0 = time.perf_counter()
    logger.info("Step H1: Loading Holodeck scene and building scaffold...")
    holodeck_data = _load_json(holodeck_json_path)
    scaffold = build_scaffold_full(holodeck_data)

    all_doors = scaffold.pop("existing_doors", [])
    existing_windows = scaffold.pop("existing_windows", [])
    existing_furniture = scaffold.pop("existing_furniture", [])
    floor_polygons_2d = scaffold.pop("floor_polygons_2d", [])
    holodeck_query = scaffold.pop("holodeck_query", "")
    room_materials = scaffold.pop("room_materials", {})

    # When roof generation is disabled, clear ceiling slabs so they don't
    # appear as a flat roof in the assembled output.
    if not holodeck_roof:
        n_ceilings = len(scaffold.get("ceilings", []))
        if n_ceilings:
            logger.info("  holodeck_roof=False: clearing %d ceiling slabs", n_ceilings)
        scaffold["ceilings"] = []

    # Skip purely interior doors (those connecting two interior rooms).
    # Keep entrance / exterior doors where one side is "exterior".
    existing_doors = [
        d for d in all_doors
        if d.get("room0") == "exterior" or d.get("room1") == "exterior"
    ]
    n_skipped = len(all_doors) - len(existing_doors)
    if n_skipped:
        logger.info("  Skipped %d interior doors (kept %d entrance doors)",
                     n_skipped, len(existing_doors))

    # Tag purely interior walls with a flat neutral color.
    exterior_ids = {
        w.get("id", "") for w in scaffold["walls"]
        if "|exterior" in w.get("id", "")
    }
    n_interior = 0
    for w in scaffold["walls"]:
        wid = w.get("id", "")
        if "|exterior" not in wid and (wid + "|exterior") not in exterior_ids:
            w["flat_color"] = [217, 209, 199, 255]  # neutral off-white
            n_interior += 1
    if n_interior:
        logger.info("  Tagged %d purely interior walls with flat color", n_interior)

    # In flat-color mode, discard interior objects — keep only shell + placements.
    if pipeline.flat_color:
        logger.info("  Flat-color mode: discarding %d furniture objects", len(existing_furniture))
        existing_furniture = []
        room_materials = {}

    # In exterior-only mode, discard furniture and interior materials so the
    # output contains only the exterior shell (walls, roof, Trellis parts).
    if exterior_only:
        logger.info("  exterior_only: discarding %d furniture objects and interior materials",
                     len(existing_furniture))
        existing_furniture = []
        room_materials = {}

    logger.info("  %d walls", len(scaffold['walls']))
    logger.info("  %d floor segments", len(scaffold['floors']))
    logger.info("  %d doors to replace", len(existing_doors))
    logger.info("  %d windows to replace", len(existing_windows))
    logger.info("  %d furniture objects to preserve", len(existing_furniture))

    _step_times.append(("H1: Load scene & build scaffold", time.perf_counter() - _t0))

    # ------------------------------------------------------------------
    # Step H2: Select wall textures via CLIP
    # ------------------------------------------------------------------
    _t0 = time.perf_counter()
    logger.info("Step H2: Selecting wall textures...")
    pipeline._select_and_apply_wall_textures(
        scaffold,
        style_prompt,
        wall_texture_dir,
        joint_roof_expected=holodeck_roof,
    )

    # If an explicit roof texture directory was provided, override any
    # coherent/CLIP-based roof selection so it is used directly.
    if roof_texture_dir:
        pipeline._pending_roof_texture_dir = os.path.abspath(roof_texture_dir)
        logger.info("  Roof texture overridden by --roof_texture_dir: %s",
                     pipeline._pending_roof_texture_dir)

    # Determine effective style for Trellis prompts.
    # Clean the prompt to extract only the architectural style, stripping
    # wall / roof / floor descriptions that are irrelevant for parts.
    raw_style = style_prompt or holodeck_query or "modern"
    scene_style = extract_part_style(raw_style)

    _step_times.append(("H2: Select wall textures", time.perf_counter() - _t0))

    # ------------------------------------------------------------------
    # Step H3: Generate replacement door/window assets via Trellis
    # ------------------------------------------------------------------
    _t0 = time.perf_counter()
    if dry_run:
        logger.info("Step H3: dry_run=True — generating prompts only (no Trellis)")
        inserted_parts = []
        cuts = []

        # Collect unique prompts per asset type for display.
        seen_prompts: Dict[str, str] = {}
        for opening in existing_doors:
            asset_id = opening["assetId"]
            key = f"door_{asset_id}"
            if key not in seen_prompts:
                asset_lower = asset_id.lower()
                if "double" in asset_lower or "wide" in asset_lower:
                    size = "double"
                elif "small" in asset_lower or "narrow" in asset_lower:
                    size = "standard"
                else:
                    size = "standard"
                seen_prompts[key] = build_trellis_prompt(
                    style=scene_style, category="door", size=size,
                )
        for opening in existing_windows:
            asset_id = opening["assetId"]
            key = f"window_{asset_id}"
            if key not in seen_prompts:
                asset_lower = asset_id.lower()
                if "large" in asset_lower or "panoramic" in asset_lower:
                    size = "large"
                elif "small" in asset_lower or "narrow" in asset_lower:
                    size = "small"
                else:
                    size = "standard"
                seen_prompts[key] = build_trellis_prompt(
                    style=scene_style, category="window", size=size,
                )

        # Also try LLM-enhanced prompts if available.
        door_llm_prompts: Dict[str, str] = {}
        door_source = "fallback"
        window_llm_prompts: Dict[str, str] = {}
        window_source = "fallback"
        try:
            door_llm_prompts, door_source = pipeline.parts_generator.get_door_entrance_prompt_bundle(
                style_prompt=raw_style,
            )
        except Exception:
            pass
        try:
            window_llm_prompts, window_source = pipeline.parts_generator.get_window_prompt_bundle(
                style_prompt=raw_style,
            )
        except Exception:
            pass

        print("\n" + "=" * 60)
        print("DRY RUN — Holodeck Part-Level Style Prompts")
        print("=" * 60)
        print(f"\nInput style: {raw_style}")
        print(f"Extracted style: {scene_style}")
        print(f"\nPer-asset template prompts ({len(seen_prompts)} unique):")
        for key, prompt in seen_prompts.items():
            print(f"  [{key}] {prompt}")
        if door_llm_prompts:
            print(f"\nDoor LLM prompts (source: {door_source}):")
            for size, prompt in door_llm_prompts.items():
                print(f"  [{size}] {prompt}")
        if window_llm_prompts:
            print(f"\nWindow LLM prompts (source: {window_source}):")
            for size, prompt in window_llm_prompts.items():
                print(f"  [{size}] {prompt}")
    elif shell_only:
        logger.info("Step H3: shell_only=True — skipping Trellis asset generation")
        inserted_parts: List[Dict] = []
        cuts: List[Dict] = []
    else:
        logger.info("Step H3: Generating replacement door/window assets...")
        inserted_parts = []
        cuts = []

        # Deduplicate by assetId — generate one GLB per unique asset type.
        asset_glb_cache: Dict[str, Dict] = {}

        # --- doors ---
        for door in existing_doors:
            asset_id = door["assetId"]
            width = door["width"]
            height = door["height"]

            # Generate or retrieve the GLB for this asset type.
            trellis_asset = _generate_replacement_asset(
                pipeline,
                asset_id=asset_id,
                category="door",
                style=scene_style,
                width=width,
                height=height,
                cache=asset_glb_cache,
            )

            if not trellis_asset.get("glb"):
                logger.warning(
                    "Skipping Holodeck door '%s': no GLB asset was generated; "
                    "the wall will remain uncut.",
                    asset_id,
                )
                continue

            # Build a placement dict compatible with the existing assembler.
            world_pos = door.get("world_position", {"x": 0, "y": 0, "z": 0})
            placement = _build_holodeck_placement(
                opening=door,
                category="door",
                world_pos=world_pos,
                trellis_asset=trellis_asset,
                scaffold=scaffold,
            )
            inserted_parts.append(placement)

            # Also emit a cut (for scaffold wall boolean subtraction).
            cut = _build_holodeck_cut(door, scaffold, "door")
            if cut:
                cut["part_index"] = len(inserted_parts) - 1
                cuts.append(cut)

        # --- windows ---
        for window in existing_windows:
            asset_id = window["assetId"]
            width = window["width"]
            height = window["height"]

            trellis_asset = _generate_replacement_asset(
                pipeline,
                asset_id=asset_id,
                category="window",
                style=scene_style,
                width=width,
                height=height,
                cache=asset_glb_cache,
            )

            if not trellis_asset.get("glb"):
                logger.warning(
                    "Skipping Holodeck window '%s': no GLB asset was generated; "
                    "the wall will remain uncut.",
                    asset_id,
                )
                continue

            world_pos = window.get("world_position", {"x": 0, "y": 0, "z": 0})
            placement = _build_holodeck_placement(
                opening=window,
                category="window",
                world_pos=world_pos,
                trellis_asset=trellis_asset,
                scaffold=scaffold,
            )
            inserted_parts.append(placement)

            cut = _build_holodeck_cut(window, scaffold, "window")
            if cut:
                cut["part_index"] = len(inserted_parts) - 1
                cuts.append(cut)

        logger.info("  Generated %d unique Trellis assets", len(asset_glb_cache))
        logger.info("  Created %d inserted parts", len(inserted_parts))
        logger.info("  Created %d wall cuts", len(cuts))

    _step_times.append(("H3: Generate door/window assets", time.perf_counter() - _t0))

    # ------------------------------------------------------------------
    # Step H4: Generate roof from floor polygons
    # ------------------------------------------------------------------
    _t0 = time.perf_counter()
    if holodeck_roof and floor_polygons_2d:
        logger.info("Step H4: Generating roof from floor polygons...")
        roof_data = pipeline.roof_generator.generate_from_polygons(
            polygons_2d=floor_polygons_2d,
            cell_size=1.0,
            base_z=scaffold["height"],
            roof_type=roof_type,
            roof_mode=roof_mode,
            roof_shape=roof_shape,
            debug_dir=pipeline.debug_dir,
        )
        pipeline._log_roof_summary(roof_data)
        pipeline._select_and_apply_roof_texture(style_prompt, roof_data)
        if dry_run:
            roof_ornaments = None
            if pipeline.enable_roof_ornaments and pipeline.roof_ornament_module is not None:
                roof_texture_hint = None
                tex = roof_data.get("textures") or {}
                tex_dir = tex.get("dir", "")
                if tex_dir:
                    roof_texture_hint = os.path.basename(tex_dir).replace("_", " ")
                ornament_prompts, ornament_source = pipeline.roof_ornament_module.generate_prompts(
                    style_prompt=style_prompt,
                    roof_type_hint=roof_type or roof_data.get("type"),
                    roof_texture_hint=roof_texture_hint,
                )
                print(f"\nRoof ornament prompts (source: {ornament_source}):")
                for i, p in enumerate(ornament_prompts):
                    print(f"  [{i}] {p}")
            print("=" * 60 + "\n")
        elif shell_only:
            roof_ornaments = None
        else:
            roof_ornaments = pipeline._maybe_generate_roof_ornaments(
                roof_data=roof_data,
                style_prompt=style_prompt,
                roof_type_hint=roof_type or roof_data.get("type"),
            )
    else:
        reason = "disabled" if not holodeck_roof else "no floor polygons"
        logger.info("Step H4: Roof generation skipped (%s).", reason)
        roof_data = {"vertices": [], "faces": [], "type": "empty",
                     "sub_roofs": [], "regions": [], "skeleton_data": []}
        roof_ornaments = None

    _step_times.append(("H4: Generate roof", time.perf_counter() - _t0))

    # ------------------------------------------------------------------
    # Combine everything
    # ------------------------------------------------------------------
    building_data: BuildingDataDict = {
        "scaffold": scaffold,
        "kit_spec": {"style_name": scene_style, "source": "holodeck"},
        "parts_library": {},
        "placements": [],
        "cuts": cuts,
        "frames": [],
        "inserted_parts": inserted_parts,
        "roof": roof_data,
        "existing_furniture": existing_furniture,
        "room_materials": room_materials,
        "metadata": {
            "style_prompt": style_prompt,
            "holodeck_json": os.path.abspath(holodeck_json_path),
            "holodeck_glb": os.path.abspath(holodeck_glb_path) if holodeck_glb_path else None,
            "holodeck_query": holodeck_query,
            "source": "holodeck",
            "flat_color": pipeline.flat_color,
            "exterior_only": exterior_only,
            "num_doors_replaced": len(existing_doors),
            "num_windows_replaced": len(existing_windows),
            "num_furniture_preserved": len(existing_furniture),
            "texture_selection": pipeline.get_texture_selection_metadata(),
        },
    }
    if roof_ornaments is not None:
        building_data["roof_ornaments"] = roof_ornaments

    _t_total = time.perf_counter() - _t_pipeline_start
    logger.info("generate_from_holodeck timing:")
    for name, dt in _step_times:
        logger.info("  %-40s %7.2fs", name, dt)
    logger.info("  %-40s %7.2fs", "TOTAL", _t_total)

    logger.info("Holodeck partial-house pipeline complete!")
    return building_data
