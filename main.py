"""
Main entrypoint: generate building from a PNG occupancy grid.

White pixels (above threshold) are treated as occupied cells (1).
Black pixels are treated as empty cells (0).  Pass ``--invert`` for
floor plans drawn the other way around (black = occupied).

Usage:
    python3 main.py --input examples/floor_plan_l_shaped.png --output output.json
"""

import argparse
import logging
import os
import sys
from typing import Tuple

import numpy as np
import yaml
from PIL import Image

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from shellmaker import BuildingExteriorPipeline


def load_occupancy_grid(
    image_path: str,
    threshold: int = 128,
    invert: bool = False,
    target_size: Tuple[int, int] | None = None,
) -> np.ndarray:
    """Load a PNG and convert it to a 2D occupancy grid.

    Args:
        image_path: Path to the PNG file.
        threshold: Grayscale threshold (0-255). Above = occupied.
        invert: If True, swap occupied/empty.
        target_size: Optional (width, height) to resize image.

    Returns:
        2D numpy array with 1 = occupied, 0 = empty.
    """
    img = Image.open(image_path).convert("L")

    if target_size:
        img = img.resize(target_size, Image.NEAREST)

    arr = np.array(img)
    grid = (arr > threshold).astype(np.int32)

    if invert:
        grid = 1 - grid

    return grid


def apply_yaml_config(parser: argparse.ArgumentParser, config_path: str) -> None:
    """Load a YAML config file and apply it as argparse defaults.

    Keys are flattened one level (e.g. ``roof.roof_type`` becomes
    ``roof_type``) so they map directly to argparse destinations.
    Unknown keys are warned about and ignored.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f) or {}
    if not isinstance(config_data, dict):
        raise ValueError("YAML config must be a mapping of arg name to value")

    # Flatten one level of nesting.
    flat: dict = {}
    for key, value in config_data.items():
        if isinstance(value, dict):
            flat.update(value)
        else:
            flat[key] = value

    # Only apply keys that exist in argparse destinations.
    valid_keys = {action.dest for action in parser._actions}
    filtered = {k: v for k, v in flat.items() if k in valid_keys}
    ignored = sorted(set(flat.keys()) - set(filtered.keys()))
    if ignored:
        print(f"Warning: ignoring unknown config keys: {', '.join(ignored)}")
    parser.set_defaults(**filtered)


def _render_and_compare(
    output_glb: str,
    holodeck_glb: str | None = None,
    produced_only: bool = False,
) -> None:
    """Render turntable video(s) and optional side-by-side comparison.

    When *produced_only* is True, only the produced-mesh video is rendered
    (holodeck and comparison videos are skipped).
    """
    repo_root = os.path.dirname(os.path.abspath(__file__))
    viz_dir = os.path.join(repo_root, "visualization_utils")
    for p in (repo_root, viz_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    from visualization_utils.produce_video import render_turntable_video
    from visualization_utils.concat_video import concat_videos_side_by_side

    glb_base, _ = os.path.splitext(output_glb)

    produced_video = glb_base + "_produced.mp4"
    print(f"\nRendering turntable video of produced mesh...")
    render_turntable_video(output_glb, produced_video)
    print(f"Produced mesh video: {produced_video}")

    if holodeck_glb and not produced_only:
        holodeck_video = glb_base + "_holodeck.mp4"
        print(f"\nRendering turntable video of original holodeck mesh...")
        render_turntable_video(holodeck_glb, holodeck_video)
        print(f"Holodeck mesh video: {holodeck_video}")

        comparison_video = glb_base + "_comparison.mp4"
        print(f"\nCreating side-by-side comparison video...")
        concat_videos_side_by_side(holodeck_video, produced_video, comparison_video)
        print(f"Comparison video: {comparison_video}")


def main():
    parser = argparse.ArgumentParser(description="Generate building from PNG occupancy grid")
    parser.add_argument("--input", "-i", help="Path to PNG occupancy grid")
    parser.add_argument("--output", "-o", default="output.json", help="Output JSON path")
    parser.add_argument("--wall_texture_dir", default=None, help="Directory of wall textures for scaffold")
    parser.add_argument("--roof_texture_dir", default=None,
                        help="Explicit roof texture directory (skips CLIP selection)")
    parser.add_argument("--cell_size", type=float, default=2.0, help="Cell size in meters")
    parser.add_argument("--threshold", type=int, default=128, help="Grayscale threshold 0-255")
    parser.add_argument("--invert", action=argparse.BooleanOptionalAction, default=False,
                        help="Invert occupancy (default: white=occupied; "
                             "--invert makes black=occupied)")
    parser.add_argument("--style", default="Modern minimalist building with large glass windows",
                        help="Style prompt")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--height", type=float, default=20.0, help="Default wall height")
    parser.add_argument("--thickness", type=float, default=0.2, help="Wall thickness")
    parser.add_argument("--resize", nargs=2, type=int, metavar=("W", "H"),
                        help="Resize image to W H using nearest-neighbor")
    parser.add_argument("--model_path", default=None,
                        help="Path or HF repo id for Trellis 3D model")
    parser.add_argument("--trellis2_model_path", default=None,
                        help="HF repo id for TRELLIS.2 model (default: microsoft/TRELLIS.2-4B)")
    parser.add_argument("--backend", default="trellis", choices=["trellis", "trellis2"],
                        help="3D generation backend: 'trellis' (text-to-3D) or "
                             "'trellis2' (Gemini + image-to-3D)")
    parser.add_argument("--gemini_model", default="gemini-2.5-flash-image",
                        help="Google Gemini model name for image generation "
                             "(only used with --backend=trellis2)")
    parser.add_argument("--mesh_simplify_faces", type=int, default=4_000_000,
                        help="Triangle cap for mesh.simplify() in trellis2 "
                             "(default: 4000000)")
    parser.add_argument("--trellis2_pipeline_type", default=None,
                        choices=["512", "1024", "1024_cascade", "1536_cascade"],
                        help="TRELLIS.2 decode pipeline. Lower resolutions "
                             "reduce peak GPU memory (use '512' on 16 GB "
                             "cards or when hitting CUDA OOM). Default: "
                             "model default (1024_cascade).")
    parser.add_argument("--use_pretrained", action=argparse.BooleanOptionalAction, default=False,
                        help="Generate parts with Trellis text-to-3D model")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                        help="Device for Trellis inference")
    parser.add_argument("--save_video", action=argparse.BooleanOptionalAction, default=False,
                        help="Render preview videos for pretrained parts")
    parser.add_argument("--roof_type", default=None,
                        choices=["flat", "gable", "hip", "pyramid", "half-hip"],
                        help="Force a specific roof type for all regions")
    parser.add_argument("--roof_pitch", type=float, default=30.0,
                        help="Roof pitch angle in degrees (default: 30)")
    parser.add_argument("--roof_overhang", default="auto",
                        help="Eave overhang in metres, or 'auto' to sample "
                             "one per region from the building size "
                             "(default: auto)")
    parser.add_argument("--roof_mode", default=None,
                        choices=["whole", "subdivided"],
                        help="Roof generation mode: 'whole' = one big roof, "
                             "'subdivided' = decompose into sub-regions. "
                             "Default: legacy two-tier heuristic.")
    parser.add_argument("--roof_shape", default=None,
                        choices=["bbox", "conformal"],
                        help="Roof footprint shape (whole mode only): "
                             "'bbox' = OBB rectangle + soffit fill faces, "
                             "'conformal' = follow actual floor-plan outline. "
                             "Default: conformal.")
    parser.add_argument("--enable_roof_ornaments", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable optional roof ornament generation stage.")
    parser.add_argument("--roof_ornament_prompt_count", type=int, default=3,
                        choices=[2, 3],
                        help="Number of roof ornament prompts to generate (2 or 3).")
    parser.add_argument("--roof_ornament_llm_model", default="gpt-4.1-mini",
                        help="OpenAI model used for roof ornament prompt generation.")
    parser.add_argument("--roof_ornament_clip",
                        action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Clip ornaments to the roof plane and footprint.")
    parser.add_argument("--roof_ornament_min_spacing", type=float, default=1.5,
                        help="Minimum XY spacing between roof ornament placements (m).")
    parser.add_argument("--roof_ornament_target_height", type=float, default=1.0,
                        help="Target ornament height after placement scaling (m).")
    parser.add_argument("--door_entrance_prompt_llm",
                        action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Use LLM-based door entrance prompt refinement.")
    parser.add_argument("--door_entrance_llm_model", default="gpt-4.1-mini",
                        help="OpenAI model used for door entrance prompt generation.")
    parser.add_argument("--window_prompt_llm",
                        action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Use LLM-based window prompt refinement.")
    parser.add_argument("--window_llm_model", default="gpt-4.1-mini",
                        help="OpenAI model used for window prompt generation.")
    parser.add_argument("--wall_texture_db_path", default="data/wall_textures/texture_db.pt",
                        help="Path to pre-computed CLIP wall texture embeddings (.pt)")
    parser.add_argument("--wall_textures_root", default="data/wall_textures/textures",
                        help="Root directory for wall texture subfolders")
    parser.add_argument("--roof_texture_db_path", default="data/roof_textures/texture_db.pt",
                        help="Path to pre-computed CLIP roof texture embeddings (.pt)")
    parser.add_argument("--roof_textures_root", default="data/roof_textures/textures",
                        help="Root directory for roof texture subfolders")
    parser.add_argument("--texture_selection_mode", default="joint",
                        choices=["joint", "independent"],
                        help="Texture selection mode: coherent joint pair selection "
                             "or legacy independent CLIP picks.")
    parser.add_argument("--texture_pair_top_k_wall", type=int, default=64,
                        help="Top-K wall candidates shortlisted for joint pairing.")
    parser.add_argument("--texture_pair_top_k_roof", type=int, default=16,
                        help="Top-K roof candidates shortlisted for joint pairing.")
    parser.add_argument("--texture_pair_top_m", type=int, default=8,
                        help="Sample from top-M compatible wall/roof pairs.")
    parser.add_argument("--texture_pair_temperature", type=float, default=0.12,
                        help="Softmax temperature for seeded top-M pair sampling.")
    parser.add_argument("--texture_compat_db_path", default="data/textures/wall_roof_compat.pt",
                        help="Path to precomputed wall-roof compatibility DB.")
    parser.add_argument("--texture_taxonomy_path", default="configs/texture_taxonomy.yaml",
                        help="Path to texture taxonomy YAML used for suitability fallback.")
    parser.add_argument("--texture_coherence",
                        dest="texture_coherence_enabled",
                        action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Use coherent joint wall/roof texture selection.")
    parser.add_argument("--exterior_wall_thickness", type=float, default=0.1,
                        help="Thickness of exterior wall slab in metres (default: 0.1)")
    parser.add_argument("--config", default=None,
                        help="Path to YAML config file with hyperparams")
    parser.add_argument("--recycle_output_parts", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="Try to recycle existing parts instead of regenerating")
    parser.add_argument("--debug_dir", default=None,
                        help="Directory to save intermediate debug artefacts "
                             "(skeleton overlays, layout mesh). Default: disabled.")
    # --- Holodeck partial-house inputs ---
    parser.add_argument("--holodeck_json", default=None,
                        help="Path to Holodeck scene JSON (enables partial-house mode)")
    parser.add_argument("--holodeck_glb", default=None,
                        help="Path to pre-built Holodeck GLB file")
    parser.add_argument("--holodeck_roof", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable roof generation in Holodeck mode "
                             "(uses floor polygons from the scene)")
    parser.add_argument("--exterior_only", action=argparse.BooleanOptionalAction, default=False,
                        help="Skip interior elements (furniture, interior walls, "
                             "interior doors) and output only the exterior shell.")
    parser.add_argument("--output_glb", default=None,
                        help="Output GLB path (assembles scene.glb after JSON export)")
    parser.add_argument("--render_video", action=argparse.BooleanOptionalAction, default=False,
                        help="Render turntable MP4 video(s) for the assembled GLB. "
                             "Requires --output_glb. Generates: a video of the produced "
                             "mesh, a video of the original holodeck mesh (if --holodeck_glb "
                             "is given), and a side-by-side comparison of the two.")
    parser.add_argument("--shell_only", action=argparse.BooleanOptionalAction, default=False,
                        help="Export only wall massing + roof + floor "
                             "(no openings or parts)")
    parser.add_argument("--dry_run", action=argparse.BooleanOptionalAction, default=False,
                        help="Quick verification: build scaffold and generate all "
                             "LLM style prompts (doors, windows, roof ornaments) "
                             "but skip Trellis 3D generation. Prints prompts to console.")
    parser.add_argument("--flat_color", action=argparse.BooleanOptionalAction, default=False,
                        help="Use flat solid colors for walls and roof instead of "
                             "CLIP-selected textures. Placements (doors/windows) "
                             "are still generated via Trellis.")
    parser.add_argument("--produced_only", action=argparse.BooleanOptionalAction, default=False,
                        help="Only render the produced-mesh video; skip the "
                             "holodeck video and side-by-side comparison.")
    parser.add_argument("--wall_uv_scale", type=float, default=1.0,
                        help="Multiplier for wall texture tiling "
                             "(higher = more repetitions, default: 1.0)")
    parser.add_argument("--wall_uv_auto_scale", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="Auto-adjust wall UV tiling based on FFT "
                             "texture analysis (default: off)")

    # Apply YAML config defaults (if provided).
    pre_args, _ = parser.parse_known_args()
    if pre_args.config:
        apply_yaml_config(parser, pre_args.config)

    args = parser.parse_args()

    # Convert roof_overhang: "auto" → None, numeric string → float
    if isinstance(args.roof_overhang, str):
        args.roof_overhang = None if args.roof_overhang.lower() == "auto" else float(args.roof_overhang)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logging.getLogger(__name__).info("CLI args: %s", vars(args))

    # Derive output directory for pretrained assets next to the output JSON.
    if args.recycle_output_parts:
        output_parts_dir = 'results/pretrained_parts'
    else:
        output_parts_dir = os.path.join(os.path.dirname(args.output) or ".", "pretrained_parts")

    # Resolve model_path: for trellis2 backend, prefer trellis2_model_path.
    effective_model_path = args.model_path
    if args.backend == "trellis2" and args.trellis2_model_path:
        effective_model_path = args.trellis2_model_path

    pipeline = BuildingExteriorPipeline(
        default_height=args.height,
        wall_thickness=args.thickness,
        seed=args.seed,
        model_path=effective_model_path,
        use_pretrained=args.use_pretrained,
        output_dir=output_parts_dir,
        device=args.device,
        save_video=args.save_video,
        wall_texture_dir=args.wall_texture_dir,
        wall_texture_db_path=args.wall_texture_db_path,
        wall_textures_root=args.wall_textures_root,
        roof_texture_db_path=args.roof_texture_db_path,
        roof_textures_root=args.roof_textures_root,
        roof_type=args.roof_type,
        roof_pitch=args.roof_pitch,
        roof_overhang=args.roof_overhang,
        roof_mode=args.roof_mode,
        roof_shape=args.roof_shape,
        debug_dir=args.debug_dir,
        backend=args.backend,
        gemini_model=args.gemini_model,
        mesh_simplify_faces=args.mesh_simplify_faces,
        trellis2_pipeline_type=args.trellis2_pipeline_type,
        flat_color=args.flat_color,
        texture_coherence_enabled=args.texture_coherence_enabled,
        texture_selection_mode=args.texture_selection_mode,
        texture_pair_top_k_wall=args.texture_pair_top_k_wall,
        texture_pair_top_k_roof=args.texture_pair_top_k_roof,
        texture_pair_top_m=args.texture_pair_top_m,
        texture_pair_temperature=args.texture_pair_temperature,
        texture_compat_db_path=args.texture_compat_db_path,
        texture_taxonomy_path=args.texture_taxonomy_path,
        enable_roof_ornaments=args.enable_roof_ornaments,
        roof_ornament_prompt_count=args.roof_ornament_prompt_count,
        roof_ornament_llm_model=args.roof_ornament_llm_model,
        roof_ornament_clip=args.roof_ornament_clip,
        roof_ornament_min_spacing=args.roof_ornament_min_spacing,
        roof_ornament_target_height=args.roof_ornament_target_height,
        door_entrance_prompt_llm=args.door_entrance_prompt_llm,
        door_entrance_llm_model=args.door_entrance_llm_model,
        window_prompt_llm=args.window_prompt_llm,
        window_llm_model=args.window_llm_model,
        recycle=args.recycle_output_parts,
    )

    # ---- choose pipeline mode ----
    if args.holodeck_json:
        building = pipeline.generate_from_holodeck(
            holodeck_json_path=args.holodeck_json,
            style_prompt=args.style,
            holodeck_glb_path=args.holodeck_glb,
            wall_texture_dir=args.wall_texture_dir,
            roof_texture_dir=args.roof_texture_dir,
            roof_type=args.roof_type,
            roof_mode=args.roof_mode,
            roof_shape=args.roof_shape,
            holodeck_roof=args.holodeck_roof,
            shell_only=args.shell_only,
            dry_run=args.dry_run,
            exterior_only=args.exterior_only,
        )
    else:
        if not args.input:
            parser.error("Either --input (PNG) or --holodeck_json is required.")
        grid = load_occupancy_grid(
            args.input,
            threshold=args.threshold,
            invert=args.invert,
            target_size=tuple(args.resize) if args.resize else None,
        )
        building = pipeline.generate(
            occupancy_grid=grid,
            style_prompt=args.style,
            cell_size=args.cell_size,
            roof_texture_dir=args.roof_texture_dir,
            shell_only=args.shell_only,
            dry_run=args.dry_run,
        )

    pipeline.export_to_json(building, args.output)
    print(f"\nSaved output to: {args.output}")

    # ---- optional GLB assembly step ----
    if args.output_glb and not args.dry_run:
        print(f"\nAssembling scene GLB...")
        repo_root = os.path.dirname(os.path.abspath(__file__))
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from visualization_utils.assemble_scene import assemble
        assemble(args.output, args.output_glb,
                exterior_wall_thickness=args.exterior_wall_thickness,
                shell_only=args.shell_only,
                exterior_only=args.exterior_only,
                wall_uv_scale=args.wall_uv_scale,
                wall_uv_auto_scale=args.wall_uv_auto_scale)
        print(f"Saved GLB to: {args.output_glb}")

    # ---- optional turntable video rendering ----
    if args.render_video and not args.dry_run:
        if not args.output_glb:
            print("\nWarning: --render_video requires --output_glb. Skipping video rendering.")
        else:
            _render_and_compare(
                args.output_glb,
                args.holodeck_glb,
                produced_only=args.produced_only or args.flat_color or args.shell_only,
            )


if __name__ == "__main__":

    import time
    s = time.time()
    main()
    print(f"Total execution time: {(time.time() - s) / 60:.2f} minutes")
