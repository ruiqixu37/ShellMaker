"""
3D Parts Library Generator using pretrained models.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from collections.abc import Sequence
from collections import defaultdict
from typing import Any, Dict, List, Optional

from ..utils.llm import parse_json_loose, request_openai_responses_text
from ..utils.prompt_utils import (
    DEFAULT_TRELLIS_TEMPLATES,
    build_trellis_prompt,
    extract_part_style,
)

logger = logging.getLogger(__name__)

# Reference wall height used to define base part dimensions.
# All part sizes scale proportionally when the actual wall height differs.
REFERENCE_HEIGHT = 3.0

# Default text-prompt templates keyed by "<category>_<size>".
# These are fed to the Trellis text-to-3D pipeline when ``use_pretrained``
# is enabled.  Override or extend via ``prompt_templates`` init arg.
DEFAULT_PROMPT_TEMPLATES: Dict[str, str] = DEFAULT_TRELLIS_TEMPLATES

DOOR_PROMPT_SIZES = ("standard", "wide", "double")
WINDOW_PROMPT_SIZES = ("standard", "large", "small")


class PartsLibraryGenerator:
    """Generates 3D parts library using pretrained models."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        use_pretrained: bool = False,
        output_dir: str | Path = "results/pretrained_parts",
        device: str = "cuda",
        seed: Optional[int] = None,
        prompt_templates: Optional[Dict[str, str]] = None,
        save_video: bool = False,
        backend: str = "trellis",
        door_entrance_prompt_llm: bool = True,
        door_entrance_llm_model: str = "gpt-4.1-mini",
        window_prompt_llm: bool = True,
        window_llm_model: str = "gpt-4.1-mini",
        gemini_model: str = "gemini-2.5-flash-image",
        mesh_simplify_faces: int = 16_777_216,
        trellis2_pipeline_type: Optional[str] = None,
        recycle: bool = True,
    ):
        """
        Initialize the parts generator.

        Args:
            model_path: Path or HF repo id for the Trellis model (optional).
            use_pretrained: Whether to include pretrained parts in addition
                to procedural parts.
            output_dir: Directory where generated GLB/PLY files are stored.
            device: Torch device string ("cuda" or "cpu").
            seed: Random seed forwarded to Trellis.
            prompt_templates: Override the default text prompts sent to
                Trellis keyed by ``"<category>_<size>"``.
            save_video: Whether to render preview videos when generating
                pretrained parts.
            backend: Which 3D generation backend to use
                (``"trellis"`` or ``"trellis2"``).
            door_entrance_prompt_llm: Whether to query an LLM for richer
                door entrance prompts (fallback templates still apply).
            door_entrance_llm_model: OpenAI model used for door-entrance
                prompt generation.
            window_prompt_llm: Whether to query an LLM for richer window
                prompts (fallback templates still apply).
            window_llm_model: OpenAI model used for window prompt generation.
            gemini_model: Google Gemini model name for image generation
                (only used by trellis2 backend).
            mesh_simplify_faces: Triangle cap for mesh.simplify() in
                trellis2 (default: 16_777_216 = nvdiffrast limit).
            trellis2_pipeline_type: TRELLIS.2 decode pipeline ("512",
                "1024", "1024_cascade", "1536_cascade").  Lower values
                reduce peak GPU memory.  None keeps the model default.
        """
        self.model_path = model_path
        self.use_pretrained = use_pretrained
        self.output_dir = Path(output_dir)
        self.device = device
        self.seed = seed
        self.prompt_templates = {**DEFAULT_PROMPT_TEMPLATES, **(prompt_templates or {})}
        self.save_video = save_video
        self.backend = backend
        self.gemini_model = gemini_model
        self.mesh_simplify_faces = mesh_simplify_faces
        self.trellis2_pipeline_type = trellis2_pipeline_type
        self.recycle = recycle
        self.door_entrance_prompt_llm = bool(door_entrance_prompt_llm)
        self.door_entrance_llm_model = door_entrance_llm_model
        self.window_prompt_llm = bool(window_prompt_llm)
        self.window_llm_model = window_llm_model
        self.parts_cache: Dict[str, Dict] = {}
        self._door_prompt_cache: Dict[str, tuple[Dict[str, str], str]] = {}
        self._window_prompt_cache: Dict[str, tuple[Dict[str, str], str]] = {}

        # Lazy-initialised Trellis client (only when needed).
        self._trellis_client = None
    
    def generate_library(self, kit_spec: Dict) -> Dict[str, Dict]:
        """
        Generate a parts library based on kit specification.
        
        Args:
            kit_spec: Kit specification from TextToKitSpec
            
        Returns:
            Dictionary mapping part types to part definitions
        """
        library = defaultdict(list)

        if self.use_pretrained:
            pretrained = self._generate_pretrained_parts(kit_spec)
            for key in ["windows", "doors", "frames", "decorative"]:
                if pretrained.get(key):
                    library[key].extend(pretrained[key])
        else:
            library["windows"].extend(self._generate_windows(kit_spec))
            library["doors"].extend(self._generate_doors(kit_spec))
            library["frames"].extend(self._generate_frames(kit_spec))
            library["decorative"].extend(self._generate_decorative_elements(kit_spec))

        return library
    
    def _generate_windows(self, kit_spec: Dict) -> List[Dict]:
        """Generate window parts as proportions of wall height."""
        window_type = kit_spec.get("window_type", "standard")
        h = kit_spec.get("wall_height", REFERENCE_HEIGHT)
        
        windows = []
        
        # Dimensions expressed as fractions of wall height
        sizes = [
            {"width": 0.18 * h, "height": 0.20 * h, "name": "standard"},
            {"width": 0.23 * h, "height": 0.23 * h, "name": "large"},
            {"width": 0.15 * h, "height": 0.17 * h, "name": "small"},
        ]
        
        for size in sizes:
            window = {
                "type": "window",
                "subtype": window_type,
                "width": size["width"],
                "height": size["height"],
                "name": f"{window_type}_{size['name']}",
                "frame_thickness": 0.05,
                "glass_thickness": 0.02,
                "material": kit_spec.get("material", "default"),
                "frame_style": kit_spec.get("frame_style", "standard"),
            }
            windows.append(window)
        
        return windows
    
    def _generate_doors(self, kit_spec: Dict) -> List[Dict]:
        """Generate door parts as proportions of wall height."""
        door_type = kit_spec.get("door_type", "standard")
        h = kit_spec.get("wall_height", REFERENCE_HEIGHT)
        
        doors = []
        
        # Dimensions expressed as fractions of wall height
        sizes = [
            {"width": 0.17 * h, "height": 0.25 * h, "name": "standard"},
            {"width": 0.19 * h, "height": 0.25 * h, "name": "wide"},
            {"width": 0.23 * h, "height": 0.28 * h, "name": "double"},
        ]
        
        for size in sizes:
            door = {
                "type": "door",
                "subtype": door_type,
                "width": size["width"],
                "height": size["height"],
                "name": f"{door_type}_{size['name']}",
                "frame_thickness": 0.08,
                "panel_thickness": 0.04,
                "material": kit_spec.get("material", "default"),
            }
            doors.append(door)
        
        return doors
    
    def _generate_frames(self, kit_spec: Dict) -> List[Dict]:
        """Generate frame parts as proportions of wall height."""
        frame_style = kit_spec.get("frame_style", "standard")
        h = kit_spec.get("wall_height", REFERENCE_HEIGHT)
        
        frames = []
        
        # Dimensions expressed as fractions of wall height
        profiles = [
            {"width": 0.007 * h, "depth": 0.003 * h, "name": "thin"},
            {"width": 0.010 * h, "depth": 0.005 * h, "name": "standard"},
            {"width": 0.015 * h, "depth": 0.007 * h, "name": "thick"},
        ]
        
        for profile in profiles:
            frame = {
                "type": "frame",
                "style": frame_style,
                "width": profile["width"],
                "depth": profile["depth"],
                "name": f"{frame_style}_{profile['name']}",
                "material": kit_spec.get("material", "default"),
            }
            frames.append(frame)
        
        return frames
    
    def _generate_decorative_elements(self, kit_spec: Dict) -> List[Dict]:
        """Generate decorative elements based on style."""
        elements = []
        
        # Only add decorative elements for certain styles
        style = kit_spec.get("style_name", "modern")
        
        if style == "classical":
            elements.append({
                "type": "decorative",
                "subtype": "cornice",
                "name": "classical_cornice",
                "height": 0.3,
                "depth": 0.2
            })
            elements.append({
                "type": "decorative",
                "subtype": "column",
                "name": "classical_column",
                "width": 0.4,
                "height": 3.0
            })
        
        return elements
    
    # ------------------------------------------------------------------
    # Trellis integration
    # ------------------------------------------------------------------

    def _get_trellis_client(self):
        """Return a lazily-initialised Trellis client (v1 or v2)."""
        if self._trellis_client is None:
            if self.backend == "trellis2":
                from .trellis2_client import Trellis2Client

                self._trellis_client = Trellis2Client(
                    model_path=self.model_path,
                    gemini_model=self.gemini_model,
                    output_dir=self.output_dir,
                    device=self.device,
                    seed=self.seed,
                    mesh_simplify_faces=self.mesh_simplify_faces,
                    recycle=self.recycle,
                    pipeline_type=self.trellis2_pipeline_type,
                )
            else:
                from .trellis_client import TrellisClient

                self._trellis_client = TrellisClient(
                    model_path=self.model_path,
                    output_dir=self.output_dir,
                    device=self.device,
                    seed=self.seed,
                )
        return self._trellis_client

    def get_door_entrance_prompt_bundle(
        self,
        *,
        style_prompt: str,
    ) -> tuple[Dict[str, str], str]:
        """Return size-keyed door prompts, using OpenAI + fallback templates.

        Output keys are always ``standard``, ``wide``, and ``double``.
        """
        style = extract_part_style(style_prompt or "modern")
        fallback = {
            size: build_trellis_prompt(
                style=style,
                category="door",
                size=size,
                templates=self.prompt_templates,
            )
            for size in DOOR_PROMPT_SIZES
        }

        cache_key = (
            f"{style}|{self.door_entrance_prompt_llm}|{self.door_entrance_llm_model}"
        )
        cached = self._door_prompt_cache.get(cache_key)
        if cached is not None:
            return cached

        if not self.door_entrance_prompt_llm:
            out = (fallback, "fallback")
            self._door_prompt_cache[cache_key] = out
            return out

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            out = (fallback, "fallback")
            self._door_prompt_cache[cache_key] = out
            return out

        try:
            response_text = self._request_openai_door_prompt_response_text(
                api_key=api_key,
                style_prompt=style_prompt,
            )
            parsed = self._parse_door_prompt_map_from_response_text(response_text)
            prompts = {
                size: self._clean_prompt_text(parsed.get(size)) or fallback[size]
                for size in DOOR_PROMPT_SIZES
            }
            out = (prompts, "openai")
            self._door_prompt_cache[cache_key] = out
            return out
        except Exception as exc:
            logger.warning(
                "Door entrance prompt generation failed; using fallback templates: %s",
                exc,
            )
            out = (fallback, "fallback")
            self._door_prompt_cache[cache_key] = out
            return out

    def _request_openai_door_prompt_response_text(
        self,
        *,
        api_key: str,
        style_prompt: str,
    ) -> str:
        """Call OpenAI Responses API for door-entrance prompt variants."""
        system_msg = (
            "You generate concise text prompts for 3D building entrance models. "
            "Each prompt must describe a single isolated architectural element — "
            "the entrance only, with NO surrounding walls, ground plane, or environment. "
            "Clean background that is clearly distinguishable from the object, no surroundings. "
            "Each prompt must include a front door as the main object and may include "
            "surrounding details authentic to the architectural style "
            "(e.g. pointed arches and iron hardware for Gothic, flush frameless entries for Modern, "
            "wrought iron and tile accents for Mediterranean, porch stoops for farmhouse, etc.). "
            "Return ONLY JSON object with keys: standard, wide, double."
        )
        user_msg = (
            f"Building info: {style_prompt}\n"
            "Generate one text-to-3D prompt per key.\n"
            "Constraints:\n"
            "- standard: single front door entrance.\n"
            "- wide: wider entrance with a broad door or sidelights.\n"
            "- double: double-door main entrance.\n"
            "- Each prompt MUST describe an isolated architectural element with clean background and no surroundings.\n"
            "- Do NOT include walls, buildings, ground, or any environment context.\n"
            "- Choose entrance details that are authentic to the architectural style described above. "
            "Do NOT default to generic porch/awning/handrail elements unless they suit the style."
        )

        return request_openai_responses_text(
            api_key=api_key,
            model=self.door_entrance_llm_model,
            system_msg=system_msg,
            user_msg=user_msg,
            max_output_tokens=2048,
        )

    def _parse_door_prompt_map_from_response_text(self, text: str) -> Dict[str, str]:
        """Parse OpenAI output into a strict door-size prompt map."""
        parsed = parse_json_loose(text)

        if isinstance(parsed, dict) and isinstance(parsed.get("prompts"), dict):
            parsed = parsed["prompts"]

        if isinstance(parsed, Sequence) and not isinstance(parsed, (str, bytes, dict)):
            values = [self._clean_prompt_text(v) for v in parsed]
            values = [v for v in values if v]
            if len(values) >= 3:
                return {
                    "standard": values[0],
                    "wide": values[1],
                    "double": values[2],
                }
            raise ValueError("response list did not contain 3 valid prompts")

        if not isinstance(parsed, dict):
            raise ValueError("response was not a dict or list")

        out: Dict[str, str] = {}
        for size in DOOR_PROMPT_SIZES:
            value = self._clean_prompt_text(parsed.get(size))
            if value:
                out[size] = value
        if len(out) < 3:
            raise ValueError("response missing one or more door prompt keys")
        return out

    @staticmethod
    def _clean_prompt_text(value: Any) -> str:
        if not isinstance(value, str):
            return ""
        return " ".join(value.split()).strip()

    # ------------------------------------------------------------------
    # Window prompt bundle (LLM-augmented, mirrors door entrance bundle)
    # ------------------------------------------------------------------

    def get_window_prompt_bundle(
        self,
        *,
        style_prompt: str,
        material: str = "",
    ) -> tuple[Dict[str, str], str]:
        """Return size-keyed window prompts, using OpenAI + fallback templates.

        Output keys are always ``standard``, ``large``, and ``small``.
        """
        style = extract_part_style(style_prompt or "modern")
        fallback = {
            size: build_trellis_prompt(
                style=style,
                category="window",
                size=size,
                templates=self.prompt_templates,
            )
            for size in WINDOW_PROMPT_SIZES
        }

        # When the material is glass, emphasise transparency in every prompt.
        if material.lower() == "glass":
            fallback = {
                size: prompt + ", transparent glass panes, clear glazing"
                for size, prompt in fallback.items()
            }

        cache_key = (
            f"{style}|{material}|{self.window_prompt_llm}|{self.window_llm_model}"
        )
        cached = self._window_prompt_cache.get(cache_key)
        if cached is not None:
            return cached

        if not self.window_prompt_llm:
            out = (fallback, "fallback")
            self._window_prompt_cache[cache_key] = out
            return out

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            out = (fallback, "fallback")
            self._window_prompt_cache[cache_key] = out
            return out

        try:
            response_text = self._request_openai_window_prompt_response_text(
                api_key=api_key,
                style_prompt=style_prompt,
                material=material,
            )
            parsed = self._parse_window_prompt_map_from_response_text(response_text)
            prompts = {
                size: self._clean_prompt_text(parsed.get(size)) or fallback[size]
                for size in WINDOW_PROMPT_SIZES
            }
            out = (prompts, "openai")
            self._window_prompt_cache[cache_key] = out
            return out
        except Exception as exc:
            logger.warning(
                "Window prompt generation failed; using fallback templates: %s",
                exc,
            )
            out = (fallback, "fallback")
            self._window_prompt_cache[cache_key] = out
            return out

    def _request_openai_window_prompt_response_text(
        self,
        *,
        api_key: str,
        style_prompt: str,
        material: str = "",
    ) -> str:
        """Call OpenAI Responses API for window prompt variants."""
        glass_system_note = (
            " The window glass must be transparent and clear." if material.lower() == "glass" else ""
        )
        system_msg = (
            "You generate concise text prompts for 3D window models. "
            "Each prompt must describe a single isolated architectural element — "
            "the window only, with NO surrounding walls, ground plane, or environment. "
            "Clean background, no surroundings. "
            "Each prompt must include the window frame and glass as the main object and may include "
            "details authentic to the architectural style "
            "(e.g. pointed arches and tracery for Gothic, leaded diamond panes for Tudor, "
            "iron grilles and shutters for Mediterranean, clean frameless glazing for Modern, etc.)."
            + glass_system_note
            + " Return ONLY JSON object with keys: standard, large, small."
        )
        glass_user_constraint = (
            "\n- Glass must be transparent and clear." if material.lower() == "glass" else ""
        )
        user_msg = (
            f"Building info: {style_prompt}\n"
            "Generate one text-to-3D prompt per key.\n"
            "Constraints:\n"
            "- standard: typical single window.\n"
            "- large: wide or tall window.\n"
            "- small: compact accent window.\n"
            "- Each prompt MUST describe an isolated architectural element with clean background and no surroundings.\n"
            "- Do NOT include walls, buildings, ground, or any environment context.\n"
            "- Choose window details that are authentic to the architectural style described above. "
            "Do NOT default to generic muntins/shutters/sill unless they suit the style."
            + glass_user_constraint
        )

        return request_openai_responses_text(
            api_key=api_key,
            model=self.window_llm_model,
            system_msg=system_msg,
            user_msg=user_msg,
            max_output_tokens=2048,
        )

    def _parse_window_prompt_map_from_response_text(self, text: str) -> Dict[str, str]:
        """Parse OpenAI output into a strict window-size prompt map."""
        parsed = parse_json_loose(text)

        if isinstance(parsed, dict) and isinstance(parsed.get("prompts"), dict):
            parsed = parsed["prompts"]

        if isinstance(parsed, Sequence) and not isinstance(parsed, (str, bytes, dict)):
            values = [self._clean_prompt_text(v) for v in parsed]
            values = [v for v in values if v]
            if len(values) >= 3:
                return {
                    "standard": values[0],
                    "large": values[1],
                    "small": values[2],
                }
            raise ValueError("response list did not contain 3 valid prompts")

        if not isinstance(parsed, dict):
            raise ValueError("response was not a dict or list")

        out: Dict[str, str] = {}
        for size in WINDOW_PROMPT_SIZES:
            value = self._clean_prompt_text(parsed.get(size))
            if value:
                out[size] = value
        if len(out) < 3:
            raise ValueError("response missing one or more window prompt keys")
        return out

    # ------------------------------------------------------------------
    # Wall texture prompt (LLM-augmented)
    # ------------------------------------------------------------------

    def _request_openai_wall_texture_response_text(
        self,
        *,
        api_key: str,
        style_prompt: str,
    ) -> str:
        """Call OpenAI Responses API for a wall texture recommendation."""
        system_msg = (
            "You recommend a single exterior wall material and texture for a building "
            "based on its architectural style. "
            "Choose a material that is authentic to the described style "
            "(e.g. exposed red brick for industrial, white stucco plaster for Mediterranean, "
            "half-timber with wattle-and-daub for Tudor, raw concrete for Brutalist, "
            "rough-cut limestone blocks for Gothic, painted wood clapboard for Colonial, "
            "cedar shingle siding for Craftsman, smooth render for Modern). "
            'Return ONLY a JSON object with a single key "texture" whose value is a '
            "concise material description (3-8 words)."
        )
        user_msg = (
            f"Building info: {style_prompt}\n"
            "Recommend one exterior wall material/texture for this building.\n"
            "The description should be a concise PBR-style texture label "
            '(e.g. "aged red brick wall", "smooth white stucco plaster", '
            '"rough-cut grey limestone blocks").'
        )

        return request_openai_responses_text(
            api_key=api_key,
            model=self.door_entrance_llm_model,
            system_msg=system_msg,
            user_msg=user_msg,
            max_output_tokens=256,
        )

    @staticmethod
    def _parse_wall_texture_from_response_text(text: str) -> str:
        """Parse OpenAI output into a single wall texture description."""
        parsed = parse_json_loose(text)

        if isinstance(parsed, dict):
            for key in ("texture", "material", "wall", "description", "prompt"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    return " ".join(val.split()).strip()
            # Fallback: first string value
            for val in parsed.values():
                if isinstance(val, str) and val.strip():
                    return " ".join(val.split()).strip()

        raise ValueError("response did not contain a texture description")

    # ------------------------------------------------------------------
    # Roof texture prompt (LLM-augmented)
    # ------------------------------------------------------------------

    def _request_openai_roof_texture_response_text(
        self,
        *,
        api_key: str,
        style_prompt: str,
    ) -> str:
        """Call OpenAI Responses API for a roof texture recommendation."""
        system_msg = (
            "You recommend a single roofing material and texture for a building "
            "based on its architectural style. "
            "Choose a material that is authentic to the described style "
            "(e.g. terracotta clay tiles for Mediterranean, dark grey slate for Victorian, "
            "thatched reed for cottage, standing-seam metal for Modern, "
            "cedar wood shakes for Craftsman, asphalt shingles for suburban Colonial, "
            "corrugated iron for industrial). "
            'Return ONLY a JSON object with a single key "texture" whose value is a '
            "concise material description (3-8 words)."
        )
        user_msg = (
            f"Building info: {style_prompt}\n"
            "Recommend one roofing material/texture for this building.\n"
            "The description should be a concise PBR-style texture label "
            '(e.g. "terracotta clay roof tiles", "dark grey natural slate", '
            '"weathered cedar wood shakes").'
        )

        return request_openai_responses_text(
            api_key=api_key,
            model=self.door_entrance_llm_model,
            system_msg=system_msg,
            user_msg=user_msg,
            max_output_tokens=256,
        )

    @staticmethod
    def _parse_roof_texture_from_response_text(text: str) -> str:
        """Parse OpenAI output into a single roof texture description."""
        parsed = parse_json_loose(text)

        if isinstance(parsed, dict):
            for key in ("texture", "material", "roof", "description", "prompt"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    return " ".join(val.split()).strip()
            for val in parsed.values():
                if isinstance(val, str) and val.strip():
                    return " ".join(val.split()).strip()

        raise ValueError("response did not contain a texture description")

    def _generate_pretrained_parts(
        self, kit_spec: Dict
    ) -> Dict[str, List[Dict]]:
        """Generate parts using the Trellis text-to-3D pipeline.

        For each category (windows, doors) a text prompt is constructed from
        ``self.prompt_templates`` and the detected style, then sent to Trellis.
        The resulting GLB/PLY paths are embedded in the part dict under an
        ``"assets"`` key so that downstream stages can reference them.

        Returns
        -------
        dict
            Same structure as the procedural library with an extra
            ``"source": "trellis"`` tag on every part.
        """
        empty: Dict[str, List[Dict]] = {
            "windows": [],
            "doors": [],
            "frames": [],
            "decorative": [],
        }

        if not self.model_path and self.backend != "trellis2":
            logger.warning(
                "No model_path set for the Trellis backend; skipping pretrained generation."
            )
            return empty

        client = self._get_trellis_client()
        # Extract a clean style descriptor from the original user prompt,
        # stripping wall / roof / floor descriptions that are irrelevant
        # for window and door generation.
        original_prompt = kit_spec.get("original_prompt", "")
        style = extract_part_style(original_prompt) if original_prompt else kit_spec.get("style_name", "modern")
        h = kit_spec.get("wall_height", REFERENCE_HEIGHT)

        results = empty.copy()
        door_prompt_map, door_prompt_source = self.get_door_entrance_prompt_bundle(
            style_prompt=original_prompt or style,
        )
        window_prompt_map, window_prompt_source = self.get_window_prompt_bundle(
            style_prompt=original_prompt or style,
            material=kit_spec.get("material", ""),
        )

        # --- windows -------------------------------------------------------
        for size_name in WINDOW_PROMPT_SIZES:
            prompt = window_prompt_map.get(size_name) or build_trellis_prompt(
                style=style,
                category="window",
                size=size_name,
                templates=self.prompt_templates,
            )
            tag = f"window_{style}_{size_name}"

            cached = self.get_cached_part(tag)
            if cached:
                results["windows"].append(cached)
                continue

            try:
                asset = client.generate(
                    prompt, tag=tag, save_video=self.save_video
                )
            except Exception:
                logger.exception("Trellis generation failed for '%s'", prompt)
                raise

            part: Dict[str, Any] = {
                "type": "window",
                "subtype": kit_spec.get("window_type", "standard"),
                "name": tag,
                "width": {"standard": 0.18, "large": 0.23, "small": 0.15}[size_name] * h,
                "height": {"standard": 0.20, "large": 0.23, "small": 0.17}[size_name] * h,
                "source": "trellis",
                "assets": asset,
                "prompt": prompt,
                "prompt_source": window_prompt_source,
            }
            self.cache_part(tag, part)
            results["windows"].append(part)

        # --- doors ---------------------------------------------------------
        for size_name in DOOR_PROMPT_SIZES:
            prompt = door_prompt_map.get(size_name) or build_trellis_prompt(
                style=style,
                category="door",
                size=size_name,
                templates=self.prompt_templates,
            )
            tag = f"door_{style}_{size_name}"

            cached = self.get_cached_part(tag)
            if cached:
                results["doors"].append(cached)
                continue

            try:
                asset = client.generate(
                    prompt, tag=tag, save_video=self.save_video
                )
            except Exception:
                logger.exception("Trellis generation failed for '%s'", prompt)
                raise

            part = {
                "type": "door",
                "subtype": kit_spec.get("door_type", "standard"),
                "name": tag,
                "width": {"standard": 0.17, "wide": 0.19, "double": 0.23}[size_name] * h,
                "height": {"standard": 0.25, "wide": 0.25, "double": 0.28}[size_name] * h,
                "source": "trellis",
                "assets": asset,
                "prompt": prompt,
                "prompt_source": door_prompt_source,
            }
            self.cache_part(tag, part)
            results["doors"].append(part)

        logger.info(
            "Pretrained generation produced %d windows, %d doors.",
            len(results["windows"]),
            len(results["doors"]),
        )
        return results
    
    def cache_part(self, part_id: str, part_data: Dict):
        """Cache a generated part for reuse."""
        self.parts_cache[part_id] = part_data
    
    def get_cached_part(self, part_id: str) -> Optional[Dict]:
        """Retrieve a cached part."""
        return self.parts_cache.get(part_id)
