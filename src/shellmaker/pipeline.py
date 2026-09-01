"""
Main Pipeline Orchestrator

Orchestrates the 5-step building exterior generation process.
Supports two input modes:
  1. PNG occupancy grid  → full procedural pipeline
  2. Holodeck JSON + GLB → partial-house pipeline (preserve massing &
     furniture, replace door/window placeholders with Trellis assets,
     add wall textures & roof)
"""

from copy import deepcopy
from typing import Any, Dict, List, Optional
import json
import logging
import numpy as np
import os

from .models import (
    BuildingDataDict,
    CutResultDict,
    KitSpecDict,
    PartsLibraryDict,
    PlacementDict,
    ScaffoldDict,
)
from .scaffold import OccupancyGridToScaffold
from .kit_spec import TextToKitSpec
from .parts_generator import PartsLibraryGenerator
from .layout import OpeningLayoutEngine
from .cutting import OpeningCutter
from .roof import RoofGenerator, RoofOrnamentModule
from .utils.serialization import convert_for_json
from .utils.coherent_texture_selector import select_coherent_texture_pair
from .utils.texture_selector import select_texture_by_style

logger = logging.getLogger(__name__)


class BuildingExteriorPipeline:
    """
    Main pipeline for generating building exteriors.
    
    Orchestrates the complete 5-step process:
    1. Turn occupancy grid into a hard 3D scaffold
    2. Convert text style prompt into a kit spec
    3. Use pretrained 3D model to generate a parts library
    4. Procedurally lay out openings on each wall
    5. Cut openings + place frames
    (plus roof generation, texturing, and optional ornaments)
    """
    
    def __init__(
        self,
        default_height: float = 20.0,
        wall_thickness: float = 0.2,
        model_path: Optional[str] = None,
        use_pretrained: bool = False,
        seed: Optional[int] = None,
        output_dir: str = "results/pretrained_parts",
        device: str = "cuda",
        save_video: bool = False,
        wall_texture_dir: Optional[str] = None,
        wall_texture_db_path: Optional[str] = None,
        wall_textures_root: Optional[str] = None,
        roof_texture_db_path: Optional[str] = None,
        roof_textures_root: Optional[str] = None,
        roof_type: Optional[str] = None,
        roof_pitch: float = 30.0,
        roof_overhang: Optional[float] = None,
        roof_mode: Optional[str] = None,
        roof_shape: Optional[str] = None,
        debug_dir: Optional[str] = None,
        backend: str = "trellis",
        gemini_model: str = "gemini-2.5-flash-image",
        mesh_simplify_faces: int = 16_777_216,
        trellis2_pipeline_type: Optional[str] = None,
        flat_color: bool = False,
        texture_coherence_enabled: bool = True,
        texture_selection_mode: str = "joint",
        texture_pair_top_k_wall: int = 64,
        texture_pair_top_k_roof: int = 16,
        texture_pair_top_m: int = 8,
        texture_pair_temperature: float = 0.12,
        texture_compat_db_path: Optional[str] = "data/textures/wall_roof_compat.pt",
        texture_taxonomy_path: Optional[str] = "configs/texture_taxonomy.yaml",
        enable_roof_ornaments: bool = False,
        roof_ornament_prompt_count: int = 3,
        roof_ornament_llm_model: str = "gpt-4.1-mini",
        roof_ornament_clip: bool = True,
        roof_ornament_min_spacing: float = 2.0,
        roof_ornament_target_height: float = 2.5,
        door_entrance_prompt_llm: bool = True,
        door_entrance_llm_model: str = "gpt-4.1-mini",
        window_prompt_llm: bool = True,
        window_llm_model: str = "gpt-4.1-mini",
        recycle: bool = True,
    ):
        """
        Initialize the pipeline.
        
        Args:
            default_height: Default wall height in meters
            wall_thickness: Wall thickness in meters
            model_path: Path to pretrained 3D generation model
            use_pretrained: Whether to include pretrained parts in addition to procedural parts
            seed: Random seed for reproducible results
            output_dir: Directory for generated pretrained 3D assets
            device: Torch device for Trellis ("cuda" or "cpu")
            save_video: Whether to render preview videos for pretrained parts
            wall_texture_dir: Directory containing wall texture maps
            wall_texture_db_path: Path to pre-computed CLIP wall texture embeddings (.pt file)
            wall_textures_root: Root directory for wall texture subfolders
            roof_texture_db_path: Path to pre-computed CLIP roof texture embeddings (.pt file)
            roof_textures_root: Root directory for roof texture subfolders
            roof_type: Roof type for all regions (flat/gable/hip/pyramid/half-hip).
                       None = auto-select per region based on shape.
            roof_pitch: Default roof pitch angle in degrees
            roof_overhang: Eave overhang distance in metres (None = auto)
            roof_mode: Roof generation mode ("whole" / "subdivided" / None).
                       "whole" = one big roof per outline.
                       "subdivided" = decompose into sub-regions + per-region roofs.
                       None = defaults to "subdivided".
            roof_shape: Roof footprint shape ("bbox" / "conformal" / None).
                        "bbox" = use OBB rectangle + soffit fill faces.
                        "conformal" = follow actual floor-plan outline.
                        None = defaults to conformal.
            debug_dir: Directory to save debug images/videos for each region
            backend: 3D generation backend ("trellis" or "trellis2")
            gemini_model: Google Gemini model name for image generation
                (trellis2 backend only).
            mesh_simplify_faces: Triangle cap for mesh.simplify() in
                trellis2 (default: 16_777_216 = nvdiffrast limit).
            trellis2_pipeline_type: TRELLIS.2 decode pipeline ("512",
                "1024", "1024_cascade", "1536_cascade").  Lower values
                reduce peak GPU memory.  None keeps the model default.
            texture_coherence_enabled: Enable coherent joint wall/roof selection.
            texture_selection_mode: "joint" (compatibility-aware) or
                "independent" (legacy CLIP-per-component selection).
            texture_pair_top_k_wall: Number of wall candidates shortlisted by CLIP.
            texture_pair_top_k_roof: Number of roof candidates shortlisted by CLIP.
            texture_pair_top_m: Number of top joint pairs used for seeded sampling.
            texture_pair_temperature: Softmax temperature for top-M sampling.
            texture_compat_db_path: Path to precomputed wall-roof compatibility DB.
            texture_taxonomy_path: Path to texture taxonomy YAML (fallback filtering).
            enable_roof_ornaments: Enable optional roof ornament generation.
            roof_ornament_prompt_count: Number of LLM prompts (2-3).
            roof_ornament_llm_model: OpenAI model for prompt generation.
            roof_ornament_clip: Clip ornaments to roof plane/footprint.
            roof_ornament_min_spacing: Min XY spacing between ornament placements.
            roof_ornament_target_height: Target ornament height in metres.
            door_entrance_prompt_llm: Use LLM-enhanced door entrance prompts.
            door_entrance_llm_model: OpenAI model for door entrance prompt generation.
            window_prompt_llm: Use LLM-enhanced window prompts.
            window_llm_model: OpenAI model for window prompt generation.
        """
        # Initialize all components
        self.scaffold_converter = OccupancyGridToScaffold(
            default_height=default_height,
            wall_thickness=wall_thickness
        )
        self.kit_spec_converter = TextToKitSpec()
        self.parts_generator = PartsLibraryGenerator(
            model_path=model_path,
            use_pretrained=use_pretrained,
            output_dir=output_dir,
            device=device,
            seed=seed,
            save_video=save_video,
            backend=backend,
            door_entrance_prompt_llm=door_entrance_prompt_llm,
            door_entrance_llm_model=door_entrance_llm_model,
            window_prompt_llm=window_prompt_llm,
            window_llm_model=window_llm_model,
            gemini_model=gemini_model,
            mesh_simplify_faces=mesh_simplify_faces,
            trellis2_pipeline_type=trellis2_pipeline_type,
            recycle=recycle,
        )
        self.layout_engine = OpeningLayoutEngine(seed=seed)
        self.opening_cutter = OpeningCutter()
        self.roof_generator = RoofGenerator(
            pitch_angle=roof_pitch,
            overhang=roof_overhang,
            default_type=roof_type,
            seed=seed,
            roof_mode=roof_mode,
            roof_shape=roof_shape,
        )
        self.wall_texture_dir = wall_texture_dir
        self.wall_texture_db_path = wall_texture_db_path
        self.wall_textures_root = wall_textures_root
        self.roof_texture_db_path = roof_texture_db_path
        self.roof_textures_root = roof_textures_root
        self.seed = seed
        self.device = device
        self.debug_dir = debug_dir
        self.flat_color = flat_color
        self.texture_coherence_enabled = texture_coherence_enabled
        self.texture_selection_mode = (texture_selection_mode or "joint").lower()
        if self.texture_selection_mode not in {"joint", "independent"}:
            raise ValueError(
                "texture_selection_mode must be 'joint' or 'independent'"
            )
        self.texture_pair_top_k_wall = texture_pair_top_k_wall
        self.texture_pair_top_k_roof = texture_pair_top_k_roof
        self.texture_pair_top_m = texture_pair_top_m
        self.texture_pair_temperature = texture_pair_temperature
        self.texture_compat_db_path = texture_compat_db_path
        self.texture_taxonomy_path = texture_taxonomy_path
        self.enable_roof_ornaments = bool(enable_roof_ornaments)
        self.roof_ornament_prompt_count = max(1, min(3, int(roof_ornament_prompt_count)))
        self.roof_ornament_llm_model = roof_ornament_llm_model
        self.roof_ornament_clip = bool(roof_ornament_clip)
        self.roof_ornament_min_spacing = float(roof_ornament_min_spacing)
        self.roof_ornament_target_height = float(roof_ornament_target_height)
        self.door_entrance_prompt_llm = bool(door_entrance_prompt_llm)
        self.door_entrance_llm_model = door_entrance_llm_model
        self.window_prompt_llm = bool(window_prompt_llm)
        self.window_llm_model = window_llm_model
        self._pending_roof_texture_dir: Optional[str] = None
        self._texture_fallback_to_flat_color = False
        self._texture_selection_info: Dict[str, Any] = {}
        self.roof_ornament_module: Optional[RoofOrnamentModule] = None
        if self.enable_roof_ornaments:
            ornament_output_dir = os.path.join(
                os.path.dirname(os.path.abspath(output_dir)),
                "roof_ornaments",
            )
            self.roof_ornament_module = RoofOrnamentModule(
                output_dir=ornament_output_dir,
                seed=seed,
                prompt_count=self.roof_ornament_prompt_count,
                llm_model=self.roof_ornament_llm_model,
                clip_enabled=self.roof_ornament_clip,
                min_spacing=self.roof_ornament_min_spacing,
                target_height=self.roof_ornament_target_height,
            )

    def _reset_texture_selection_state(self) -> None:
        """Reset per-run texture selection tracking."""
        base_mode = (
            "joint"
            if self.texture_coherence_enabled and self.texture_selection_mode == "joint"
            else "independent"
        )
        self._pending_roof_texture_dir = None
        self._texture_fallback_to_flat_color = False
        self._texture_selection_info = {
            "mode": base_mode,
            "wall_dir": None,
            "roof_dir": None,
            "pair_rank": None,
            "score_total": None,
            "score_components": {},
            "fallback_used": False,
        }

    @staticmethod
    def _texture_resources_exist(
        texture_db_path: Optional[str], textures_root: Optional[str]
    ) -> bool:
        """Return whether an embedding DB and its texture root are usable."""
        return bool(
            texture_db_path
            and os.path.isfile(texture_db_path)
            and textures_root
            and os.path.isdir(textures_root)
        )

    def _apply_flat_wall_color(
        self, scaffold: dict, *, fallback_reason: Optional[str] = None
    ) -> None:
        for wall in scaffold.get("walls", []):
            wall["flat_color"] = [210, 195, 170, 255]
        self._pending_roof_texture_dir = None
        self._texture_selection_info.update({
            "mode": "flat_color",
            "wall_dir": None,
            "roof_dir": None,
            "pair_rank": None,
            "score_total": None,
            "score_components": (
                {"reason": fallback_reason} if fallback_reason else {}
            ),
            "fallback_used": bool(fallback_reason),
        })
        if fallback_reason:
            self._texture_fallback_to_flat_color = True

    def _apply_flat_roof_color(
        self, roof_data: dict, *, fallback_reason: Optional[str] = None
    ) -> None:
        roof_data["flat_color"] = [178, 100, 72, 255]
        self._texture_selection_info.update({
            "mode": "flat_color",
            "roof_dir": None,
        })
        if fallback_reason:
            self._texture_selection_info["fallback_used"] = True
            self._texture_selection_info["score_components"] = {
                "reason": fallback_reason,
            }

    def get_texture_selection_metadata(self) -> Dict[str, Any]:
        """Return the current texture-selection diagnostics payload."""
        if not self._texture_selection_info:
            self._reset_texture_selection_state()
        return deepcopy(self._texture_selection_info)

    def _resolve_wall_textures(self, texture_dir: Optional[str]) -> Optional[Dict[str, str]]:
        if not texture_dir:
            return None

        texture_dir = os.path.abspath(texture_dir)
        if not os.path.isdir(texture_dir):
            logger.warning("Wall texture directory not found: %s", texture_dir)
            return None

        # Auto-detect a 'textures' subfolder (common in .blend-derived packs).
        sub = os.path.join(texture_dir, "textures")
        if os.path.isdir(sub):
            texture_dir = sub

        def _find(*patterns: str) -> Optional[str]:
            """Return the first file matching any of the given suffix patterns."""
            for pattern in patterns:
                matches = [f for f in os.listdir(texture_dir) if f.endswith(pattern)]
                if matches:
                    matches.sort()
                    return os.path.join(texture_dir, matches[0])
            return None

        textures = {
            "dir": texture_dir,
            "diffuse": _find("_diff_4k.jpg", "_diffuse_4k.jpg", "_diff_4k.png", "_diffuse_4k.png"),
            "displacement": _find("_disp_4k.jpg", "_disp_4k.png", "_displacement_4k.jpg", "_displacement_4k.png"),
            "normal": _find("_nor_gl_4k.exr", "_nor_gl_4k.jpg", "_nor_gl_4k.png"),
            "roughness": _find("_rough_4k.jpg", "_rough_4k.exr", "_rough_4k.png"),
        }

        # Drop missing entries to keep JSON clean.
        return {k: v for k, v in textures.items() if v}

    def _get_llm_texture_prompts(
        self, style_prompt: str,
    ) -> tuple[Optional[str], Optional[str]]:
        """Query the LLM for refined wall/roof texture descriptions.

        Returns (wall_texture_prompt, roof_texture_prompt).  Either may be
        ``None`` if the query fails or no API key is set.
        """
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            return None, None

        pg = self.parts_generator
        wall_prompt: Optional[str] = None
        roof_prompt: Optional[str] = None

        try:
            raw = pg._request_openai_wall_texture_response_text(
                api_key=api_key, style_prompt=style_prompt,
            )
            wall_prompt = pg._parse_wall_texture_from_response_text(raw)
            logger.info("  LLM wall texture prompt: %s", wall_prompt)
        except Exception as exc:
            logger.warning("  LLM wall texture query failed: %s", exc)

        try:
            raw = pg._request_openai_roof_texture_response_text(
                api_key=api_key, style_prompt=style_prompt,
            )
            roof_prompt = pg._parse_roof_texture_from_response_text(raw)
            logger.info("  LLM roof texture prompt: %s", roof_prompt)
        except Exception as exc:
            logger.warning("  LLM roof texture query failed: %s", exc)

        return wall_prompt, roof_prompt

    def _select_and_apply_wall_textures(
        self,
        scaffold: dict,
        style_prompt: str,
        wall_texture_dir: Optional[str] = None,
        joint_roof_expected: bool = True,
    ) -> None:
        """Select and apply wall textures, optionally with joint wall/roof coherence."""
        if not self._texture_selection_info:
            self._reset_texture_selection_state()

        if self.flat_color:
            logger.info("  Flat-color mode: applying solid wall color (warm beige)")
            self._apply_flat_wall_color(scaffold)
            return

        effective_texture_dir = wall_texture_dir or self.wall_texture_dir
        wall_resources_exist = self._texture_resources_exist(
            self.wall_texture_db_path, self.wall_textures_root
        )
        roof_resources_exist = self._texture_resources_exist(
            self.roof_texture_db_path, self.roof_textures_root
        )
        compat_db_exists = bool(
            self.texture_compat_db_path
            and os.path.isfile(self.texture_compat_db_path)
        )

        if effective_texture_dir is None and not wall_resources_exist:
            logger.warning(
                "Wall texture database or texture root is missing; falling back "
                "to flat colors for this run (db=%s, root=%s).",
                self.wall_texture_db_path,
                self.wall_textures_root,
            )
            self._apply_flat_wall_color(
                scaffold, fallback_reason="wall_texture_resources_missing"
            )
            return

        # Query LLM for refined wall/roof texture descriptions to improve
        # CLIP matching.  Results are cached on the instance for the roof
        # selection stage that runs later.
        llm_wall, llm_roof = self._get_llm_texture_prompts(style_prompt)
        self._llm_wall_texture_prompt = llm_wall
        self._llm_roof_texture_prompt = llm_roof

        joint_enabled = (
            joint_roof_expected
            and self.texture_coherence_enabled
            and self.texture_selection_mode == "joint"
            and wall_resources_exist
            and roof_resources_exist
            and compat_db_exists
        )

        if joint_enabled:
            try:
                logger.info("  Selecting coherent wall/roof texture pair...")
                selection = select_coherent_texture_pair(
                    style_prompt=style_prompt,
                    wall_texture_db_path=self.wall_texture_db_path,
                    wall_textures_root=self.wall_textures_root,
                    roof_texture_db_path=self.roof_texture_db_path,
                    roof_textures_root=self.roof_textures_root,
                    texture_compat_db_path=self.texture_compat_db_path,
                    texture_taxonomy_path=self.texture_taxonomy_path,
                    device=self.device,
                    seed=self.seed or 0,
                    top_k_wall=self.texture_pair_top_k_wall,
                    top_k_roof=self.texture_pair_top_k_roof,
                    top_m=self.texture_pair_top_m,
                    temperature=self.texture_pair_temperature,
                    locked_wall_dir=effective_texture_dir,
                    wall_style_prompt=llm_wall,
                    roof_style_prompt=llm_roof,
                )
                effective_texture_dir = selection["wall_dir"]
                self._pending_roof_texture_dir = selection["roof_dir"]
                self._texture_selection_info.update({
                    "mode": selection.get("mode", "joint"),
                    "wall_dir": selection["wall_dir"],
                    "roof_dir": selection["roof_dir"],
                    "pair_rank": selection.get("pair_rank"),
                    "score_total": selection.get("score_total"),
                    "score_components": selection.get("score_components", {}),
                })
                for pair in selection.get("shortlisted_pairs", [])[:3]:
                    logger.info(
                        "    pair rank=%d wall=%s roof=%s score=%.4f",
                        pair["pair_rank"],
                        os.path.basename(os.path.dirname(pair["wall_folder"])),
                        os.path.basename(os.path.dirname(pair["roof_folder"])),
                        pair["score_total"],
                    )
            except FileNotFoundError:
                logger.warning(
                    "  Coherent texture DB missing; falling back to independent CLIP selection. "
                    "Generate it with: python3 scripts/build_texture_compat_db.py "
                    "--output_path data/textures/wall_roof_compat.pt"
                )
                self._pending_roof_texture_dir = None
                self._texture_selection_info.update({
                    "mode": "independent",
                    "fallback_used": True,
                    "score_components": {
                        "reason": "compat_db_missing",
                    },
                })
            except Exception as exc:
                logger.warning(
                    "  Coherent texture selection failed; using legacy independent mode: %s",
                    exc,
                )
                self._pending_roof_texture_dir = None
                self._texture_selection_info.update({
                    "mode": "independent",
                    "fallback_used": True,
                    "score_components": {
                        "reason": "joint_selection_failed",
                    },
                })
        else:
            self._pending_roof_texture_dir = None
            if self._texture_selection_info.get("mode") != "flat_color":
                self._texture_selection_info["mode"] = "independent"
            wanted_joint = (
                joint_roof_expected
                and self.texture_coherence_enabled
                and self.texture_selection_mode == "joint"
            )
            if wanted_joint:
                logger.warning(
                    "Coherent texture resources are incomplete; falling back to "
                    "independent texture selection."
                )
                self._texture_selection_info["fallback_used"] = True
                self._texture_selection_info["score_components"] = {
                    "reason": "joint_mode_missing_resources",
                }

        if effective_texture_dir is None and wall_resources_exist:
            logger.info("  Selecting wall texture via CLIP...")
            try:
                effective_texture_dir = select_texture_by_style(
                    style_prompt=llm_wall or style_prompt,
                    texture_db_path=self.wall_texture_db_path,
                    textures_root=self.wall_textures_root,
                    device=self.device,
                    seed=self.seed,
                    prompt_suffix="Exterior wall material texture, seamless, PBR, close-up.",
                )
            except Exception as exc:
                logger.warning(
                    "Wall texture selection failed; falling back to flat colors: %s",
                    exc,
                )
                self._apply_flat_wall_color(
                    scaffold, fallback_reason="wall_texture_selection_failed"
                )
                return

        textures = self._resolve_wall_textures(effective_texture_dir)
        if textures:
            for wall in scaffold.get("walls", []):
                wall["textures"] = textures
            logger.info("  Applied wall texture from: %s", effective_texture_dir)
            self._texture_selection_info["wall_dir"] = textures.get("dir", effective_texture_dir)
        else:
            logger.warning(
                "Wall texture directory is unusable; falling back to flat colors."
            )
            self._apply_flat_wall_color(
                scaffold, fallback_reason="wall_texture_directory_unusable"
            )

    def _select_and_apply_roof_texture(
        self, style_prompt: str, roof_data: dict
    ) -> None:
        """Apply roof texture using coherent pair state or independent CLIP selection."""
        if not self._texture_selection_info:
            self._reset_texture_selection_state()

        if self.flat_color or self._texture_fallback_to_flat_color:
            logger.info("  Flat-color mode: applying solid roof color (terracotta)")
            self._apply_flat_roof_color(roof_data)
            return

        roof_texture_dir = self._pending_roof_texture_dir
        self._pending_roof_texture_dir = None

        if roof_texture_dir:
            logger.info("  Using coherent roof texture selected with wall.")
        elif not self._texture_resources_exist(
            self.roof_texture_db_path, self.roof_textures_root
        ):
            logger.warning(
                "Roof texture database or texture root is missing; falling back "
                "to a flat roof color (db=%s, root=%s).",
                self.roof_texture_db_path,
                self.roof_textures_root,
            )
            self._apply_flat_roof_color(
                roof_data, fallback_reason="roof_texture_resources_missing"
            )
            return

        llm_roof = getattr(self, "_llm_roof_texture_prompt", None)

        if roof_texture_dir is None:
            logger.info("  Selecting roof texture via CLIP...")
            try:
                roof_texture_dir = select_texture_by_style(
                    style_prompt=llm_roof or style_prompt,
                    texture_db_path=self.roof_texture_db_path,
                    textures_root=self.roof_textures_root,
                    device=self.device,
                    seed=self.seed,
                    prompt_suffix="Roof material texture, seamless, PBR, close-up.",
                )
            except Exception as exc:
                logger.warning(
                    "Roof texture selection failed; falling back to a flat color: %s",
                    exc,
                )
                self._apply_flat_roof_color(
                    roof_data, fallback_reason="roof_texture_selection_failed"
                )
                return

        roof_textures = self._resolve_wall_textures(roof_texture_dir)
        if roof_textures is None and self._texture_resources_exist(
            self.roof_texture_db_path, self.roof_textures_root
        ):
            # Coherent selector gave an invalid path; fall back to independent roof CLIP.
            logger.warning(
                "  Coherent roof texture path invalid. Falling back to independent roof CLIP."
            )
            self._texture_selection_info["fallback_used"] = True
            try:
                fallback_dir = select_texture_by_style(
                    style_prompt=llm_roof or style_prompt,
                    texture_db_path=self.roof_texture_db_path,
                    textures_root=self.roof_textures_root,
                    device=self.device,
                    seed=self.seed,
                    prompt_suffix="Roof material texture, seamless, PBR, close-up.",
                )
            except Exception as exc:
                logger.warning(
                    "Independent roof texture fallback failed; using a flat color: %s",
                    exc,
                )
                self._apply_flat_roof_color(
                    roof_data, fallback_reason="roof_texture_selection_failed"
                )
                return
            roof_textures = self._resolve_wall_textures(fallback_dir)
            if roof_textures:
                roof_texture_dir = fallback_dir

        if roof_textures:
            roof_data["textures"] = roof_textures
            logger.info("  Applied roof texture from: %s", roof_texture_dir)
            self._texture_selection_info["roof_dir"] = roof_textures.get("dir", roof_texture_dir)
        else:
            logger.warning(
                "Roof texture directory is unusable; falling back to a flat color."
            )
            self._apply_flat_roof_color(
                roof_data, fallback_reason="roof_texture_directory_unusable"
            )

    def _maybe_generate_roof_ornaments(
        self,
        roof_data: Dict[str, Any],
        style_prompt: str,
        roof_type_hint: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Optionally generate and place roof ornaments."""
        if not self.enable_roof_ornaments or self.roof_ornament_module is None:
            return None

        if not roof_data.get("vertices") or not roof_data.get("faces"):
            logger.info("  Roof ornaments enabled, but roof mesh is empty; skipping.")
            return None

        logger.info("Step 5c: Generating roof ornaments...")
        # Extract roof texture description for ornament color coherence.
        roof_texture_hint = None
        tex = roof_data.get("textures") or {}
        tex_dir = tex.get("dir", "")
        if tex_dir:
            roof_texture_hint = os.path.basename(tex_dir).replace("_", " ")

        try:
            ornaments = self.roof_ornament_module.generate(
                roof_data=roof_data,
                style_prompt=style_prompt,
                parts_generator=self.parts_generator,
                roof_type_hint=roof_type_hint or roof_data.get("type"),
                roof_texture_hint=roof_texture_hint,
            )
            logger.info(
                "  Roof ornaments: %d prompt(s), %d asset(s), %d placement(s)",
                len(ornaments.get("prompts", [])),
                len(ornaments.get("assets", [])),
                len(ornaments.get("placements", [])),
            )
            return ornaments
        except Exception as exc:
            logger.warning("  Roof ornament generation failed; continuing: %s", exc)
            return {
                "prompts": [],
                "assets": [],
                "placements": [],
                "stats": {
                    "enabled": True,
                    "reason": "exception",
                    "error": str(exc),
                    "generated_count": 0,
                    "placed_count": 0,
                },
            }

    @staticmethod
    def _log_roof_summary(roof_data: dict) -> None:
        """Log a short summary of roof mesh statistics."""
        n_verts = len(roof_data.get("vertices", []))
        n_faces = len(roof_data.get("faces", []))
        n_sub = len(roof_data.get("sub_roofs", []))
        r_mode = roof_data.get("roof_mode", "legacy")
        n_si = roof_data.get("self_intersections_found", 0)
        logger.info("  Generated roof mesh: %d vertices, %d faces", n_verts, n_faces)
        logger.info("  %d sub-roof region(s), mode=%s", n_sub, r_mode)
        if n_si > 0:
            logger.info(
                "  Self-intersections detected: %d (resolved: %d)",
                n_si, roof_data.get("self_intersections_resolved", 0),
            )

    def generate(
        self,
        occupancy_grid,
        style_prompt: str,
        cell_size: float = 1.0,
        wall_texture_dir: Optional[str] = None,
        roof_texture_dir: Optional[str] = None,
        roof_type: Optional[str] = None,
        roof_mode: Optional[str] = None,
        roof_shape: Optional[str] = None,
        shell_only: bool = False,
        dry_run: bool = False,
    ) -> BuildingDataDict:
        """
        Generate a building exterior from inputs.

        Args:
            occupancy_grid: 2D numpy array representing the floor plan
            style_prompt: Text description of desired architectural style
            cell_size: Size of each grid cell in meters
            wall_texture_dir: Directory containing wall texture maps
            roof_texture_dir: Explicit roof texture directory; overrides
                              coherent/CLIP-based roof texture selection.
            roof_type: Override roof type (flat/gable/hip/pyramid/half-hip).
                       None = use constructor default or auto-select.
            roof_mode: Override roof mode ("whole" / "subdivided" / None).
                       None = use constructor default.
            roof_shape: Override roof shape ("bbox" / "conformal" / None).
                        None = use constructor default.
            dry_run: If True, build scaffold and generate LLM prompts but
                     skip Trellis 3D generation.  Prints prompts to console.

        Returns:
            Dictionary containing the complete building data
        """
        logger.info("Starting building exterior generation pipeline...")
        self._reset_texture_selection_state()
        
        # Step 1: Convert occupancy grid to 3D scaffold
        logger.info("Step 1/5: Converting occupancy grid to 3D scaffold...")
        scaffold = self.scaffold_converter.convert(occupancy_grid, cell_size)
        logger.info("  Generated %d walls", len(scaffold['walls']))
        logger.info("  Generated %d floor segments", len(scaffold['floors']))
        logger.info("  Generated %d ceiling segments", len(scaffold['ceilings']))

        # Resolve wall textures: explicit dir > CLIP selection > none
        self._select_and_apply_wall_textures(scaffold, style_prompt, wall_texture_dir)

        # If an explicit roof texture directory was provided, override any
        # coherent/CLIP-based roof selection so it is used directly.
        if roof_texture_dir:
            self._pending_roof_texture_dir = os.path.abspath(roof_texture_dir)
            logger.info("  Roof texture overridden by --roof_texture_dir: %s",
                        self._pending_roof_texture_dir)


        if dry_run:
            logger.info("dry_run=True: generating prompts only (no Trellis)")

            # Step 2: Convert text prompt to kit spec
            logger.info("Step 2/5: Converting style prompt to kit specification...")
            kit_spec = self.kit_spec_converter.convert(style_prompt)
            logger.info("  Detected style: %s", kit_spec.get('style_name', 'unknown'))
            logger.info("  Window ratio: %s", kit_spec.get('window_ratio', 0.3))
            logger.info("  Keywords: %s", ', '.join(kit_spec.get('keywords', [])))
            kit_spec["wall_height"] = scaffold["height"]

            # Step 3: Generate prompts only (skip Trellis)
            door_prompts, door_source = self.parts_generator.get_door_entrance_prompt_bundle(
                style_prompt=style_prompt,
            )
            window_prompts, window_source = self.parts_generator.get_window_prompt_bundle(
                style_prompt=style_prompt,
                material=kit_spec.get("material", ""),
            )

            print("\n" + "=" * 60)
            print("DRY RUN — Part-Level Style Prompts")
            print("=" * 60)
            print(f"\nInput style: {style_prompt}")
            print(f"\nDoor prompts (source: {door_source}):")
            for size, prompt in door_prompts.items():
                print(f"  [{size}] {prompt}")
            print(f"\nWindow prompts (source: {window_source}):")
            for size, prompt in window_prompts.items():
                print(f"  [{size}] {prompt}")

            parts_library = {"windows": [], "doors": [], "frames": []}
            placements = []
            cut_result = {"cuts": [], "frames": [], "inserted_parts": []}
        elif shell_only:
            logger.info("shell_only=True: skipping steps 2-5 (kit spec, parts, layout, cutting)")
            kit_spec = {"style_prompt": style_prompt, "wall_height": scaffold["height"]}
            parts_library = {"windows": [], "doors": [], "frames": []}
            placements = []
            cut_result = {"cuts": [], "frames": [], "inserted_parts": []}
        else:
            # Step 2: Convert text prompt to kit spec
            logger.info("Step 2/5: Converting style prompt to kit specification...")
            kit_spec = self.kit_spec_converter.convert(style_prompt)
            logger.info("  Detected style: %s", kit_spec.get('style_name', 'unknown'))
            logger.info("  Window ratio: %s", kit_spec.get('window_ratio', 0.3))
            logger.info("  Keywords: %s", ', '.join(kit_spec.get('keywords', [])))

            # Inject wall height into kit_spec so downstream steps can scale
            kit_spec["wall_height"] = scaffold["height"]

            # Step 3: Generate parts library
            logger.info("Step 3/5: Generating 3D parts library...")
            parts_library = self.parts_generator.generate_library(kit_spec)
            logger.info("  Generated %d window types", len(parts_library['windows']))
            logger.info("  Generated %d door types", len(parts_library['doors']))
            logger.info("  Generated %d frame types", len(parts_library['frames']))

            # Step 4: Layout openings on walls
            logger.info("Step 4/5: Laying out openings on walls...")
            placements = self.layout_engine.layout_openings(
                scaffold, parts_library, kit_spec
            )
            logger.info("  Placed %d openings", len(placements))
            door_count = sum(1 for p in placements if p.get("opening_type") == "door")
            window_count = sum(1 for p in placements if p.get("opening_type") == "window")
            logger.info("  %d doors, %d windows", door_count, window_count)

            # Step 5: Cut openings and place frames
            logger.info("Step 5/5: Cutting openings and placing frames...")
            cut_result = self.opening_cutter.cut_and_frame(
                scaffold, placements, parts_library
            )
            logger.info("  Created %d cuts", len(cut_result['cuts']))
            logger.info("  Placed %d frames", len(cut_result['frames']))

        # Step 5b: Generate roof
        logger.info("Step 5b: Generating roof mesh...")
        roof_data = self.roof_generator.generate(
            occupancy_grid,
            cell_size=cell_size,
            base_z=scaffold["height"],
            roof_type=roof_type,
            roof_mode=roof_mode,
            roof_shape=roof_shape,
            debug_dir=self.debug_dir,
        )
        self._log_roof_summary(roof_data)
        self._select_and_apply_roof_texture(style_prompt, roof_data)
        if dry_run:
            roof_ornaments = None
            if self.enable_roof_ornaments and self.roof_ornament_module is not None:
                roof_texture_hint = None
                tex = roof_data.get("textures") or {}
                tex_dir = tex.get("dir", "")
                if tex_dir:
                    roof_texture_hint = os.path.basename(tex_dir).replace("_", " ")
                ornament_prompts, ornament_source = self.roof_ornament_module.generate_prompts(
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
            roof_ornaments = self._maybe_generate_roof_ornaments(
                roof_data=roof_data,
                style_prompt=style_prompt,
                roof_type_hint=roof_type or roof_data.get("type"),
            )

        # Combine all data
        building_data = {
            "scaffold": scaffold,
            "kit_spec": kit_spec,
            "parts_library": parts_library,
            "placements": placements,
            "cuts": cut_result["cuts"],
            "frames": cut_result["frames"],
            "inserted_parts": cut_result["inserted_parts"],
            "roof": roof_data,
            "metadata": {
                "style_prompt": style_prompt,
                "cell_size": cell_size,
                "grid_shape": list(occupancy_grid.shape),
                "texture_selection": self.get_texture_selection_metadata(),
            }
        }
        if roof_ornaments is not None:
            building_data["roof_ornaments"] = roof_ornaments
        
        # Save intermediate layout mesh to debug directory
        if self.debug_dir:
            os.makedirs(self.debug_dir, exist_ok=True)
            debug_obj = os.path.join(self.debug_dir, "layout.obj")
            try:
                logger.info("Saving layout mesh to %s...", debug_obj)
                import importlib
                import tempfile

                # Import from project root without mutating sys.path.
                _repo_root = os.path.abspath(
                    os.path.join(os.path.dirname(__file__), '..', '..')
                )
                spec = importlib.util.spec_from_file_location(
                    "visualization_utils.layout_to_obj",
                    os.path.join(_repo_root, "visualization_utils", "layout_to_obj.py"),
                )
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                export_scaffold_to_obj = mod.export_scaffold_to_obj
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".json", delete=False
                ) as tmp:
                    json.dump(convert_for_json(building_data), tmp, indent=2)
                    tmp_path = tmp.name
                export_scaffold_to_obj(tmp_path, debug_obj)
                os.remove(tmp_path)
                logger.info("  Layout mesh saved: %s", debug_obj)
            except Exception as exc:
                logger.warning("Failed to save layout mesh: %s", exc)

        logger.info("Building exterior generation complete!")
        
        return building_data

    # ==================================================================
    # Holodeck partial-house pipeline (delegated to holodeck_pipeline)
    # ==================================================================

    def generate_from_holodeck(
        self,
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

        Delegates to :func:`holodeck_pipeline.generate_from_holodeck`.
        See that module for full documentation.
        """
        from .holodeck_pipeline import generate_from_holodeck as _holodeck_generate

        return _holodeck_generate(
            pipeline=self,
            holodeck_json_path=holodeck_json_path,
            style_prompt=style_prompt,
            holodeck_glb_path=holodeck_glb_path,
            wall_texture_dir=wall_texture_dir,
            roof_texture_dir=roof_texture_dir,
            roof_type=roof_type,
            roof_mode=roof_mode,
            roof_shape=roof_shape,
            holodeck_roof=holodeck_roof,
            shell_only=shell_only,
            dry_run=dry_run,
            exterior_only=exterior_only,
        )

    def export_to_json(self, building_data: BuildingDataDict, filepath: str):
        """
        Export building data to JSON file.
        
        Args:
            building_data: Building data from generate()
            filepath: Path to save JSON file
        """
        json_data = convert_for_json(building_data)
        
        dirpath = os.path.dirname(filepath)
        if dirpath:
            os.makedirs(dirpath, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(json_data, f, indent=2)
        
        logger.info("Building data exported to: %s", filepath)
