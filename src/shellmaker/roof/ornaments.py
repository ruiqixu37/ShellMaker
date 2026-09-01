"""
Roof ornament generation and placement.

This module provides an optional post-roof stage that:
1) generates 1-3 ornament prompts (OpenAI first, deterministic fallback),
2) generates ornament assets via TRELLIS/TRELLIS2 clients,
3) infers roof placement points (ridge + corners),
4) clips ornaments against roof plane and footprint, then exports placed GLBs.

Supported ornament categories: chimney, dormer, weathervane, finial, brand_sign.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..utils.geometry import ensure_ccw, is_convex
from ..utils.llm import parse_json_loose, request_openai_responses_text
from ..utils.prompt_utils import extract_part_style

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Ornament category definitions
# ---------------------------------------------------------------------------

ORNAMENT_CATEGORIES: Dict[str, Dict[str, str]] = {
    "chimney": {
        "description": "chimney stack, chimney pot, flue cap",
        "prompt_hint": "a chimney — chimney stack, pot, or flue cap",
    },
    "dormer": {
        "description": "dormer window structure protruding from a roof slope",
        "prompt_hint": "a dormer — a small windowed structure projecting from a sloped roof",
    },
    "weathervane": {
        "description": "weathervane or wind vane with decorative design",
        "prompt_hint": "a weathervane or wind vane with a decorative motif",
    },
    "finial": {
        "description": "decorative roof finial, spire, or pinnacle",
        "prompt_hint": "a decorative roof finial, spire, or pinnacle",
    },
    "brand_sign": {
        "description": "rooftop commercial sign, logo element, or brand decoration",
        "prompt_hint": "a rooftop commercial sign or brand decoration element",
    },
}

DEFAULT_CATEGORIES: Sequence[str] = ("chimney", "weathervane", "finial")


def _norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))


def _normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = _norm(v)
    if n < eps:
        return np.zeros_like(v, dtype=float)
    return v / n


def _point_to_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Distance from point *p* to the line segment *a*→*b* (all 2-D)."""
    ab = b - a
    ab_sq = float(np.dot(ab, ab))
    if ab_sq < 1e-12:
        return float(np.linalg.norm(p - a))
    t = float(np.dot(p - a, ab)) / ab_sq
    t = max(0.0, min(1.0, t))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def _sanitize_slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower())
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "ornament"


def _as_xy_pair(value: Any) -> Optional[Tuple[float, float]]:
    """Return a robust (x, y) tuple from tuple/list/dict inputs."""
    if isinstance(value, dict):
        if "x" in value and "y" in value:
            return float(value["x"]), float(value["y"])
        return None
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return float(value[0]), float(value[1])
    return None


def _point_in_tri_xy(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    """Barycentric point-in-triangle check on XY coordinates."""
    v0 = c - a
    v1 = b - a
    v2 = p - a
    den = v0[0] * v1[1] - v1[0] * v0[1]
    if abs(den) < 1e-10:
        return False
    u = (v2[0] * v1[1] - v1[0] * v2[1]) / den
    v = (v0[0] * v2[1] - v2[0] * v0[1]) / den
    return (u >= -1e-8) and (v >= -1e-8) and (u + v <= 1.0 + 1e-8)


def _plane_z_at_xy(normal: np.ndarray, p0: np.ndarray, x: float, y: float) -> float:
    """Evaluate Z for the plane through p0 with normal n at XY."""
    nz = float(normal[2])
    if abs(nz) < 1e-8:
        return float(p0[2])
    return float(
        p0[2] - (normal[0] * (x - p0[0]) + normal[1] * (y - p0[1])) / nz
    )


def _dedupe_prompts(prompts: Sequence[str], max_count: int) -> List[str]:
    out: List[str] = []
    seen = set()
    for p in prompts:
        q = " ".join((p or "").split()).strip()
        if not q:
            continue
        key = q.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(q)
        if len(out) >= max_count:
            break
    return out


@dataclass
class _FaceSample:
    face_index: int
    normal: np.ndarray
    p0: np.ndarray
    tri_xy: np.ndarray
    centroid_xy: np.ndarray
    z_hint: float


class RoofOrnamentModule:
    """End-to-end roof ornament generation and placement."""

    # category -> style -> list of fallback prompts
    _FALLBACK_TEMPLATES: Dict[str, Dict[str, List[str]]] = {
        "chimney": {
            "modern": [
                "modern rectangular chimney with clean lines, flat metal cap, isolated architectural element, clean background, no surroundings",
                "sleek minimalist chimney stack with subtle crown detail, isolated architectural element, clean background, no surroundings",
            ],
            "classical": [
                "traditional brick chimney with decorative corbelled crown, isolated architectural element, clean background, no surroundings",
                "classical stone chimney stack with ornate chimney pot, isolated architectural element, clean background, no surroundings",
            ],
            "victorian": [
                "ornate Victorian brick chimney with decorative corbelled crown and terracotta chimney pots, isolated architectural element, clean background, no surroundings",
                "tall Victorian chimney stack with moulded brick detailing and multiple flues, isolated architectural element, clean background, no surroundings",
            ],
            "gothic": [
                "Gothic stone chimney with pointed pinnacle cap and carved tracery detail, isolated architectural element, clean background, no surroundings",
                "tall Gothic chimney stack with clustered stone shafts and crocketed cap, isolated architectural element, clean background, no surroundings",
            ],
            "tudor": [
                "Tudor tall brick chimney with decorative diaper brickwork and ornamental chimney pot, isolated architectural element, clean background, no surroundings",
                "Tudor twisted brick chimney stack with herringbone pattern, isolated architectural element, clean background, no surroundings",
            ],
            "mediterranean": [
                "Mediterranean stucco chimney cap with terracotta pot and arched opening, isolated architectural element, clean background, no surroundings",
                "whitewashed Mediterranean chimney with rounded cap and clay flue, isolated architectural element, clean background, no surroundings",
            ],
            "scandinavian": [
                "simple Scandinavian brick chimney with clean metal rain cap, isolated architectural element, clean background, no surroundings",
                "Scandinavian painted chimney stack with minimal steel flue cap, isolated architectural element, clean background, no surroundings",
            ],
            "rustic": [
                "rustic fieldstone chimney with rough mortar joints and weathered metal cap, isolated architectural element, clean background, no surroundings",
                "farmhouse stone chimney stack with simple rain cap, isolated architectural element, clean background, no surroundings",
            ],
            "industrial": [
                "industrial chimney stack with weathered metal rain cap, isolated architectural element, clean background, no surroundings",
                "utilitarian brick chimney with exposed steel flue pipe, isolated architectural element, clean background, no surroundings",
            ],
            "default": [
                "brick chimney stack with rain cap, isolated architectural element, clean background, no surroundings",
                "residential chimney with chimney pot and flue, isolated architectural element, clean background, no surroundings",
            ],
        },
        "dormer": {
            "modern": [
                "modern shed dormer with flat roof and large glass pane, isolated architectural element, clean background, no surroundings",
                "sleek contemporary dormer with metal cladding and minimal frame, isolated architectural element, clean background, no surroundings",
            ],
            "classical": [
                "gabled dormer with arched window and decorative pediment, isolated architectural element, clean background, no surroundings",
                "traditional hipped dormer with wooden sash window and corbel brackets, isolated architectural element, clean background, no surroundings",
            ],
            "victorian": [
                "Victorian gabled dormer with ornate bargeboard trim and arched sash window, isolated architectural element, clean background, no surroundings",
                "Victorian dormer with decorative pediment, finial, and multi-pane window, isolated architectural element, clean background, no surroundings",
            ],
            "gothic": [
                "Gothic pointed dormer with lancet window and stone tracery surround, isolated architectural element, clean background, no surroundings",
                "steep Gothic dormer with pointed arch window and carved stone hood mould, isolated architectural element, clean background, no surroundings",
            ],
            "tudor": [
                "Tudor gabled dormer with half-timbered front and leaded casement window, isolated architectural element, clean background, no surroundings",
                "Tudor dormer with steep pitch, exposed timber frame, and diamond-pane glass, isolated architectural element, clean background, no surroundings",
            ],
            "mediterranean": [
                "Mediterranean dormer with barrel-tile roof cap and arched window opening, isolated architectural element, clean background, no surroundings",
                "stucco-clad Mediterranean dormer with terracotta tile roof and iron grille, isolated architectural element, clean background, no surroundings",
            ],
            "scandinavian": [
                "simple Scandinavian dormer with painted wood cladding and clean rectangular window, isolated architectural element, clean background, no surroundings",
                "Scandinavian shed dormer with standing-seam metal roof and timber frame, isolated architectural element, clean background, no surroundings",
            ],
            "rustic": [
                "rustic farmhouse dormer with board-and-batten siding and simple window, isolated architectural element, clean background, no surroundings",
                "weathered wood dormer with corrugated metal roof cap and plain window, isolated architectural element, clean background, no surroundings",
            ],
            "industrial": [
                "utilitarian flat-roof dormer with steel-framed window, isolated architectural element, clean background, no surroundings",
                "warehouse-style dormer with wire-glass pane and metal surround, isolated architectural element, clean background, no surroundings",
            ],
            "default": [
                "small gabled dormer with a simple window, isolated architectural element, clean background, no surroundings",
                "compact dormer with pitched roof and glazed panel, isolated architectural element, clean background, no surroundings",
            ],
        },
        "weathervane": {
            "modern": [
                "minimalist stainless-steel weathervane with abstract arrow design, isolated architectural element, clean background, no surroundings",
            ],
            "classical": [
                "ornate copper weathervane with rooster motif and cardinal directions, isolated architectural element, clean background, no surroundings",
            ],
            "victorian": [
                "ornate Victorian weathervane with scrollwork arrow and decorative finial, isolated architectural element, clean background, no surroundings",
            ],
            "gothic": [
                "Gothic wrought-iron weathervane with pointed fleur-de-lis design, isolated architectural element, clean background, no surroundings",
            ],
            "tudor": [
                "Tudor-style iron weathervane with heraldic arrow and forged base, isolated architectural element, clean background, no surroundings",
            ],
            "mediterranean": [
                "Mediterranean copper weathervane with simple arrow and patina finish, isolated architectural element, clean background, no surroundings",
            ],
            "scandinavian": [
                "Scandinavian painted metal weathervane with simple arrow design, isolated architectural element, clean background, no surroundings",
            ],
            "rustic": [
                "rustic iron weathervane with rooster silhouette and weathered finish, isolated architectural element, clean background, no surroundings",
            ],
            "industrial": [
                "heavy-duty iron weathervane with directional arrow and riveted base, isolated architectural element, clean background, no surroundings",
            ],
            "default": [
                "traditional weathervane with arrow and directional letters, isolated architectural element, clean background, no surroundings",
            ],
        },
        "finial": {
            "modern": [
                "geometric metal roof finial with polished chrome finish, isolated architectural element, clean background, no surroundings",
            ],
            "classical": [
                "ornate stone finial with acorn tip and fluted base, isolated architectural element, clean background, no surroundings",
            ],
            "victorian": [
                "Victorian cast-iron roof finial with ornate scrollwork and spiked tip, isolated architectural element, clean background, no surroundings",
            ],
            "gothic": [
                "Gothic stone pinnacle finial with crockets and cross terminal, isolated architectural element, clean background, no surroundings",
            ],
            "tudor": [
                "Tudor carved stone finial with heraldic shield and pointed cap, isolated architectural element, clean background, no surroundings",
            ],
            "mediterranean": [
                "Mediterranean ceramic roof finial with glazed terracotta finish, isolated architectural element, clean background, no surroundings",
            ],
            "scandinavian": [
                "Scandinavian simple wooden roof finial with painted tip, isolated architectural element, clean background, no surroundings",
            ],
            "rustic": [
                "rustic wrought-iron roof finial with simple forged spire, isolated architectural element, clean background, no surroundings",
            ],
            "industrial": [
                "cast-iron roof finial with simple pointed cap, isolated architectural element, clean background, no surroundings",
            ],
            "default": [
                "decorative roof finial with pointed spire, isolated architectural element, clean background, no surroundings",
            ],
        },
        "brand_sign": {
            "modern": [
                "contemporary rooftop brand sign with backlit channel letters, isolated architectural element, clean background, no surroundings",
            ],
            "classical": [
                "vintage-style rooftop sign with ornate serif lettering and gilt frame, isolated architectural element, clean background, no surroundings",
            ],
            "victorian": [
                "Victorian rooftop sign with ornate gold-leaf lettering and decorative scrollwork bracket, isolated architectural element, clean background, no surroundings",
            ],
            "gothic": [
                "Gothic rooftop sign with blackletter text and wrought-iron bracket, isolated architectural element, clean background, no surroundings",
            ],
            "tudor": [
                "Tudor rooftop sign with carved timber frame and painted lettering, isolated architectural element, clean background, no surroundings",
            ],
            "mediterranean": [
                "Mediterranean rooftop sign with hand-painted ceramic tile lettering and iron bracket, isolated architectural element, clean background, no surroundings",
            ],
            "scandinavian": [
                "Scandinavian rooftop sign with clean sans-serif lettering and painted wood board, isolated architectural element, clean background, no surroundings",
            ],
            "rustic": [
                "rustic rooftop sign with weathered wood plank and hand-painted lettering, isolated architectural element, clean background, no surroundings",
            ],
            "industrial": [
                "industrial rooftop sign with exposed neon tubing and metal bracket, isolated architectural element, clean background, no surroundings",
            ],
            "default": [
                "simple rooftop commercial sign with bold lettering, isolated architectural element, clean background, no surroundings",
            ],
        },
    }

    def __init__(
        self,
        output_dir: str | Path,
        *,
        seed: Optional[int] = None,
        prompt_count: int = 3,
        llm_model: str = "gpt-4.1-mini",
        clip_enabled: bool = True,
        min_spacing: float = 1.5,
        target_height: float = 1.0,
        ornament_categories: Optional[Sequence[str]] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.seed = seed
        self.prompt_count = max(1, min(3, int(prompt_count)))
        self.llm_model = llm_model
        self.clip_enabled = bool(clip_enabled)
        self.min_spacing = float(min_spacing)
        self.target_height = float(target_height)
        self.rng = np.random.default_rng(seed)
        cats = tuple(ornament_categories) if ornament_categories else DEFAULT_CATEGORIES
        self.ornament_categories: Tuple[str, ...] = tuple(
            c for c in cats if c in ORNAMENT_CATEGORIES
        ) or DEFAULT_CATEGORIES

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def generate(
        self,
        *,
        roof_data: Dict[str, Any],
        style_prompt: str,
        parts_generator: Any,
        roof_type_hint: Optional[str] = None,
        roof_texture_hint: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the full roof ornament pipeline and return JSON-ready output.

        The assembler handles loading, transforming, and colouring the
        original TRELLIS GLB — exactly like doors/windows.  This method
        only generates the assets, infers placement positions, and
        records the original GLB path + transform for each placement.
        """
        result: Dict[str, Any] = {
            "prompts": [],
            "assets": [],
            "placements": [],
            "stats": {
                "enabled": True,
                "llm_source": "fallback",
                "generated_count": 0,
                "placed_count": 0,
                "clip_enabled": self.clip_enabled,
                "clip_successes": 0,
                "clip_failures": 0,
                "clip_approximate_count": 0,
                "reason": "",
            },
        }

        vertices = roof_data.get("vertices", [])
        faces = roof_data.get("faces", [])
        if not vertices or not faces:
            result["stats"]["reason"] = "empty_roof_mesh"
            return result

        prompts, llm_source = self.generate_prompts(
            style_prompt=style_prompt,
            roof_type_hint=roof_type_hint or roof_data.get("type"),
            roof_texture_hint=roof_texture_hint,
        )
        result["prompts"] = prompts
        result["stats"]["llm_source"] = llm_source

        assets = self.generate_assets(
            parts_generator=parts_generator,
            prompts=prompts,
            style_prompt=style_prompt,
        )
        result["assets"] = assets
        result["stats"]["generated_count"] = len(assets)
        if not assets:
            result["stats"]["reason"] = "no_assets_generated"
            return result

        placements = self.infer_placements(
            roof_data=roof_data,
            asset_count=len(assets),
        )
        if not placements:
            result["stats"]["reason"] = "no_valid_placement_candidates"
            return result

        placed, clip_stats = self.clip_and_export_placements(
            assets=assets,
            placements=placements,
        )
        result["placements"] = placed
        result["stats"]["placed_count"] = len(placed)
        result["stats"]["clip_successes"] = clip_stats["successes"]
        result["stats"]["clip_failures"] = clip_stats["failures"]
        result["stats"]["clip_approximate_count"] = clip_stats["approximate_count"]
        if not placed:
            result["stats"]["reason"] = "placement_export_failed"
        return result

    # ------------------------------------------------------------------
    # Stage 1: Prompt generation
    # ------------------------------------------------------------------

    def generate_prompts(
        self,
        *,
        style_prompt: str,
        roof_type_hint: Optional[str] = None,
        roof_texture_hint: Optional[str] = None,
    ) -> Tuple[List[str], str]:
        """Generate ornament prompts via OpenAI, with deterministic fallback.

        The actual count is sampled uniformly from [0, prompt_count] each call.
        A count of 0 means no ornaments for this building.
        """
        count = int(self.rng.integers(0, self.prompt_count + 1))
        if count == 0:
            return [], "none"
        fallback = self._fallback_prompts(
            style_prompt, roof_type_hint, count=count,
            roof_texture_hint=roof_texture_hint,
        )
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            return fallback, "fallback"

        try:
            response_text = self._request_openai_response_text(
                api_key=api_key,
                style_prompt=style_prompt,
                roof_type_hint=roof_type_hint,
                roof_texture_hint=roof_texture_hint,
                count=count,
            )
            parsed = self._parse_prompt_list_from_response_text(response_text)
            prompts = _dedupe_prompts(parsed, count)
            if len(prompts) >= 1:
                return prompts, "openai"
            logger.warning(
                "OpenAI prompt generation returned no valid prompts; falling back."
            )
        except Exception as exc:
            logger.warning("OpenAI prompt generation failed; using fallback: %s", exc)

        return fallback, "fallback"

    def _request_openai_response_text(
        self,
        *,
        api_key: str,
        style_prompt: str,
        roof_type_hint: Optional[str],
        roof_texture_hint: Optional[str] = None,
        count: int,
    ) -> str:
        """Call OpenAI Responses API and return text content."""
        roof_type = (roof_type_hint or "roof").strip()

        # Build a category description list for the LLM.
        cat_descriptions = "; ".join(
            f"{cat} ({ORNAMENT_CATEGORIES[cat]['description']})"
            for cat in self.ornament_categories
            if cat in ORNAMENT_CATEGORIES
        )

        system_msg = (
            "You generate concise text prompts for 3D roof ornament models. "
            f"Allowed ornament categories: {cat_descriptions}. "
            "Each prompt must describe a single isolated architectural element — "
            "the ornament only, with NO roof surface, ground, walls, or surrounding environment. "
            "Clean background, no surroundings. "
            "The ornament's material, shape, and detailing must be authentic to the building's "
            "architectural style (e.g. crocketed stone pinnacles for Gothic, twisted brick chimneys for Tudor, "
            "terracotta elements for Mediterranean, clean metal for Modern/Scandinavian, weathered iron for rustic, etc.). "
            "The color palette should complement the roof material. "
            "Use a VARIETY of the allowed categories across the prompts — do NOT repeat the same category for every prompt. "
            'Return ONLY a JSON object with a single "prompts" key whose value is an array of strings. '
            'Example: {"prompts": ["prompt one", "prompt two"]}. No markdown, no prose.'
        )
        user_msg = (
            f"Building info: {style_prompt}\n"
            f"Roof type: {roof_type}\n"
        )
        if roof_texture_hint:
            user_msg += f"Roof material/texture: {roof_texture_hint}\n"
        user_msg += (
            f"Generate exactly {count} distinct roof ornament prompts, "
            f"choosing from these categories: {', '.join(self.ornament_categories)}. "
            "Each prompt MUST describe a single isolated ornament as an architectural element "
            "with clean background and no surroundings — no roof surface, no walls, no environment. "
            "Choose ornament details that are authentic to the architectural style described above. "
            "Do NOT default to generic ornament forms — match the style's characteristic materials and shapes. "
            "The color palette should complement the roof material."
        )

        return request_openai_responses_text(
            api_key=api_key,
            model=self.llm_model,
            system_msg=system_msg,
            user_msg=user_msg,
            max_output_tokens=2048,
        )

    def _parse_prompt_list_from_response_text(self, text: str) -> List[str]:
        """Parse the JSON prompt list from LLM output text."""
        logger.debug("OpenAI raw response text: %r", (text or "")[:500])
        parsed = parse_json_loose(text)

        # Unwrap dict: try "prompts" first, then any list-valued key.
        if isinstance(parsed, dict):
            for key in ("prompts", "ornaments", "chimneys", "items", "results", "data"):
                if isinstance(parsed.get(key), list):
                    parsed = parsed[key]
                    break
            else:
                for v in parsed.values():
                    if isinstance(v, list):
                        parsed = v
                        break
        if not isinstance(parsed, list):
            raise ValueError("response was not a list")

        # Accept plain strings or dicts with a text/prompt key.
        prompts: List[str] = []
        for x in parsed:
            if isinstance(x, str) and x.strip():
                prompts.append(x.strip())
            elif isinstance(x, dict):
                for k in ("text", "prompt", "description", "content"):
                    if isinstance(x.get(k), str) and x[k].strip():
                        prompts.append(x[k].strip())
                        break

        if len(prompts) < 1:
            raise ValueError(f"no valid prompts (got {len(prompts)})")
        return prompts

    def _fallback_prompts(
        self,
        style_prompt: str,
        roof_type_hint: Optional[str],
        *,
        count: int,
        roof_texture_hint: Optional[str] = None,
    ) -> List[str]:
        style = extract_part_style(style_prompt or "modern")

        style_key = "default"
        for key in ("victorian", "gothic", "tudor", "mediterranean", "scandinavian",
                     "rustic", "farmhouse", "modern", "classical", "industrial", "contemporary"):
            if key in style:
                style_key = "rustic" if key == "farmhouse" else key
                break

        # Collect one candidate from each enabled category, cycling if needed.
        pool: List[str] = []
        cats = list(self.ornament_categories)
        self.rng.shuffle(cats)
        for i in range(count):
            cat = cats[i % len(cats)]
            cat_templates = self._FALLBACK_TEMPLATES.get(cat, {})
            templates = cat_templates.get(style_key, cat_templates.get("default", []))
            if templates:
                idx = int(self.rng.integers(0, len(templates)))
                pool.append(templates[idx])

        if roof_texture_hint:
            pool = [
                p + f", color palette complementing {roof_texture_hint}"
                for p in pool
            ]
        return _dedupe_prompts(pool, count)

    # ------------------------------------------------------------------
    # Stage 2: Asset generation
    # ------------------------------------------------------------------

    def generate_assets(
        self,
        *,
        parts_generator: Any,
        prompts: Sequence[str],
        style_prompt: str,
    ) -> List[Dict[str, Any]]:
        """Generate ornament assets via existing TRELLIS/TRELLIS2 clients."""
        if not prompts:
            return []
        try:
            client = parts_generator._get_trellis_client()
        except Exception as exc:
            logger.warning("Could not initialise TRELLIS client for ornaments: %s", exc)
            return []

        style_slug = _sanitize_slug(extract_part_style(style_prompt or "modern"))
        batch = []
        for i, prompt in enumerate(prompts):
            tag = f"roof_ornament_{style_slug}_{i}"
            batch.append({"prompt": prompt, "tag": tag})

        try:
            results = client.generate_batch(batch, save_video=parts_generator.save_video)
        except Exception as exc:
            logger.warning("Batch ornament generation failed; retrying one-by-one: %s", exc)
            results = []
            for item in batch:
                try:
                    results.append(
                        client.generate(
                            prompt=item["prompt"],
                            tag=item["tag"],
                            save_video=parts_generator.save_video,
                        )
                    )
                except Exception as inner_exc:
                    logger.warning("Ornament generation failed for tag=%s: %s", item["tag"], inner_exc)
                    results.append({})

        assets: List[Dict[str, Any]] = []
        for item, result in zip(batch, results):
            glb_path = result.get("glb") if isinstance(result, dict) else None
            if not glb_path:
                continue
            assets.append(
                {
                    "asset_id": item["tag"],
                    "prompt": item["prompt"],
                    "asset": result,
                    "source": result.get("source", "trellis"),
                    "glb": glb_path,
                }
            )
        return assets

    # ------------------------------------------------------------------
    # Stage 3: Placement inference
    # ------------------------------------------------------------------

    def infer_placements(
        self,
        *,
        roof_data: Dict[str, Any],
        asset_count: int,
    ) -> List[Dict[str, Any]]:
        """Infer ornament placement candidates on the roof slope.

        Ornaments sit partway between the ridge and the eave, offset from
        the ridge line.  We interpolate between ridge endpoints / midpoint
        and region-polygon corners at a configurable blend factor (default
        0.3 = 30 % of the way from ridge toward the eave corner).
        """
        if asset_count <= 0:
            return []

        verts = np.array(roof_data.get("vertices", []), dtype=float)
        faces = np.array(roof_data.get("faces", []), dtype=int)
        if len(verts) == 0 or len(faces) == 0:
            return []

        face_samples = self._build_upward_face_samples(verts, faces)
        if not face_samples:
            return []

        # -- Detect valley edges (shared boundaries between regions) -------
        regions = roof_data.get("regions", [])
        valley_edges: List[Tuple[np.ndarray, np.ndarray]] = []
        try:
            from shapely.geometry import Polygon as SPoly

            for i in range(len(regions)):
                for j in range(i + 1, len(regions)):
                    pi = SPoly(regions[i].get("polygon", []))
                    pj = SPoly(regions[j].get("polygon", []))
                    if not pi.is_valid or not pj.is_valid:
                        continue
                    shared = pi.intersection(pj)
                    segs = []
                    if shared.geom_type == "LineString" and shared.length > 0.1:
                        segs = [shared]
                    elif shared.geom_type == "MultiLineString":
                        segs = [s for s in shared.geoms if s.length > 0.1]
                    for seg in segs:
                        coords = list(seg.coords)
                        for k in range(len(coords) - 1):
                            valley_edges.append(
                                (np.array(coords[k], dtype=float),
                                 np.array(coords[k + 1], dtype=float))
                            )
        except Exception:
            pass  # shapely unavailable; skip valley filtering

        # -- Remove faces that touch a valley edge -------------------------
        if valley_edges:
            from shapely.geometry import LineString as SLine
            from shapely.geometry import Polygon as STriPoly

            valley_face_indices: set = set()
            valley_lines = [SLine([va, vb]) for va, vb in valley_edges]
            for fi, f in enumerate(faces):
                tri_xy = [(float(verts[v][0]), float(verts[v][1])) for v in f]
                tri_poly = STriPoly(tri_xy)
                if not tri_poly.is_valid or tri_poly.area < 1e-8:
                    continue
                for vl in valley_lines:
                    if tri_poly.intersects(vl):
                        valley_face_indices.add(fi)
                        break
            if valley_face_indices:
                face_samples = [
                    s for s in face_samples
                    if s.face_index not in valley_face_indices
                ]
                if not face_samples:
                    return []

        candidates: List[Dict[str, Any]] = []

        # Only consider the largest region by area.  With no region info
        # the loop is skipped and the roof-peak fallback below applies.
        largest_idx = (
            max(range(len(regions)),
                key=lambda i: float(regions[i].get("area", 0)))
            if regions else -1
        )

        for r_idx, region in enumerate(regions):
            if r_idx != largest_idx:
                continue
            poly = np.array(region.get("polygon", []), dtype=float)
            if len(poly) < 3:
                continue
            poly_open = poly[:-1] if _norm(poly[0] - poly[-1]) < 1e-8 else poly
            ridge = region.get("ridge") or {}

            r0 = _as_xy_pair(ridge.get("start"))
            r1 = _as_xy_pair(ridge.get("end"))

            # Eave corners = polygon corners that are NOT ridge endpoints.
            eave_corners: List[Tuple[float, float]] = []
            for corner in poly_open:
                cx, cy = float(corner[0]), float(corner[1])
                on_ridge = False
                for rp in (r0, r1):
                    if rp is not None and np.hypot(cx - rp[0], cy - rp[1]) < 0.1:
                        on_ridge = True
                        break
                if not on_ridge:
                    eave_corners.append((cx, cy))

            # Generate chimney candidates spread evenly along the ridge,
            # each offset 25-40% of the way toward the nearest eave corner.
            # This avoids clustering at the ridge midpoint.
            raw_pts: List[Tuple[str, Tuple[float, float]]] = []
            if r0 is not None and r1 is not None and eave_corners:
                n_pts = max(1, asset_count)
                ts = np.linspace(0.2, 0.8, n_pts) if n_pts > 1 else np.array([0.5])
                ridge_dx = float(r1[0] - r0[0])
                ridge_dy = float(r1[1] - r0[1])
                ridge_len = np.hypot(ridge_dx, ridge_dy)
                for t in ts:
                    rx = r0[0] + t * ridge_dx
                    ry = r0[1] + t * ridge_dy
                    # Offset down slope toward nearest eave corner.
                    nearest_ec = min(
                        eave_corners,
                        key=lambda ec, _rx=rx, _ry=ry: np.hypot(ec[0] - _rx, ec[1] - _ry),
                    )
                    blend = float(self.rng.uniform(0.1, 0.4))
                    bx = rx + blend * (nearest_ec[0] - rx)
                    by = ry + blend * (nearest_ec[1] - ry)
                    # Small jitter along the ridge to avoid a perfectly rigid grid.
                    if ridge_len > 1e-6:
                        along_x = ridge_dx / ridge_len
                        along_y = ridge_dy / ridge_len
                        jitter = float(self.rng.uniform(-0.25, 0.25))
                        bx += along_x * jitter
                        by += along_y * jitter
                    raw_pts.append(("ridge_spaced", (bx, by)))
            elif r0 is not None and r1 is not None:
                # No distinct eave corners; space points along the ridge.
                n_pts = max(1, asset_count)
                ts = np.linspace(0.2, 0.8, n_pts) if n_pts > 1 else np.array([0.5])
                for t in ts:
                    rx = r0[0] + t * float(r1[0] - r0[0])
                    ry = r0[1] + t * float(r1[1] - r0[1])
                    raw_pts.append(("ridge_spaced", (rx, ry)))
            else:
                # No ridge info — place along the middle line of the
                # polygon and at inset corners.
                n_pts = max(1, asset_count)
                cx = float(np.mean(poly_open[:, 0]))
                cy = float(np.mean(poly_open[:, 1]))

                # Corners: offset 15% toward centroid so ornaments stay
                # within the roof region.
                corner_inset = 0.15
                for corner in poly_open:
                    ix = float(corner[0]) + corner_inset * (cx - float(corner[0]))
                    iy = float(corner[1]) + corner_inset * (cy - float(corner[1]))
                    raw_pts.append(("corner", (ix, iy)))

                # Middle line: spread points along the longest axis
                # through the centroid.
                min_x = float(poly_open[:, 0].min())
                max_x = float(poly_open[:, 0].max())
                min_y = float(poly_open[:, 1].min())
                max_y = float(poly_open[:, 1].max())
                span_x, span_y = max_x - min_x, max_y - min_y
                if span_x >= span_y:
                    xs = np.linspace(
                        min_x + 0.2 * span_x, min_x + 0.8 * span_x, n_pts
                    )
                    for xi in xs:
                        raw_pts.append(("mid_line", (float(xi), cy)))
                else:
                    ys = np.linspace(
                        min_y + 0.2 * span_y, min_y + 0.8 * span_y, n_pts
                    )
                    for yi in ys:
                        raw_pts.append(("mid_line", (cx, float(yi))))

            for src, (x, y) in raw_pts:
                sample = self._sample_roof_surface_at_xy(
                    x=x,
                    y=y,
                    face_samples=face_samples,
                )
                if sample is None:
                    continue
                candidates.append(
                    {
                        "region_index": r_idx,
                        "region_polygon": poly.tolist(),
                        "candidate_source": src,
                        "surface_z": sample["z"],
                        "position": {"x": x, "y": y, "z": sample["z"]},
                        "normal": sample["normal"],
                        "face_index": sample["face_index"],
                    }
                )

        # -- Reject candidates whose XY falls inside a valley face ----------
        if valley_edges and valley_face_indices:
            valley_tris_xy = []
            for fi in valley_face_indices:
                tri = verts[faces[fi]][:, :2]
                valley_tris_xy.append((tri[0], tri[1], tri[2]))
            candidates = [
                c for c in candidates
                if not any(
                    _point_in_tri_xy(
                        np.array([c["position"]["x"], c["position"]["y"]]),
                        a, b, cc_,
                    )
                    for a, b, cc_ in valley_tris_xy
                )
            ]

        if not candidates:
            peak_idx = int(np.argmax(verts[:, 2]))
            peak = verts[peak_idx]
            normal = np.array([0.0, 0.0, 1.0], dtype=float)
            candidates.append(
                {
                    "region_index": -1,
                    "region_polygon": [],
                    "candidate_source": "roof_peak",
                    "surface_z": float(peak[2]),
                    "position": {"x": float(peak[0]), "y": float(peak[1]), "z": float(peak[2])},
                    "normal": {"x": float(normal[0]), "y": float(normal[1]), "z": float(normal[2])},
                    "face_index": -1,
                }
            )


        deduped: List[Dict[str, Any]] = []
        for cand in candidates:
            px = float(cand["position"]["x"])
            py = float(cand["position"]["y"])
            keep = True
            for kept in deduped:
                kx = float(kept["position"]["x"])
                ky = float(kept["position"]["y"])
                if np.hypot(px - kx, py - ky) < self.min_spacing:
                    keep = False
                    break
            if keep:
                deduped.append(cand)

        count = min(asset_count, len(deduped))
        placements: List[Dict[str, Any]] = []
        for i in range(count):
            cand = deduped[i]
            nx = float(cand["normal"]["x"])
            ny = float(cand["normal"]["y"])
            nz = float(cand["normal"]["z"])
            rot_euler = self._normal_to_euler_xyz(np.array([nx, ny, nz], dtype=float))
            placements.append(
                {
                    "placement_id": f"roof_ornament_{i}",
                    "region_index": cand["region_index"],
                    "region_polygon": cand["region_polygon"],
                    "candidate_source": cand["candidate_source"],
                    "surface_z": float(cand["surface_z"]),
                    "position": cand["position"],
                    "normal": cand["normal"],
                    "face_index": cand["face_index"],
                    "transform": {
                        "translation": [
                            float(cand["position"]["x"]),
                            float(cand["position"]["y"]),
                            float(cand["position"]["z"]),
                        ],
                        "rotation": rot_euler,
                        "scale": [1.0, 1.0, 1.0],
                    },
                }
            )
        return placements

    def _build_upward_face_samples(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
    ) -> List[_FaceSample]:
        samples: List[_FaceSample] = []
        for fi, f in enumerate(faces):
            try:
                tri = verts[f]
            except Exception:
                continue
            e1 = tri[1] - tri[0]
            e2 = tri[2] - tri[0]
            n = _normalize(np.cross(e1, e2))
            if _norm(n) < 1e-8:
                continue
            if n[2] <= 1e-4:
                continue
            tri_xy = tri[:, :2]
            samples.append(
                _FaceSample(
                    face_index=fi,
                    normal=n,
                    p0=tri[0],
                    tri_xy=tri_xy,
                    centroid_xy=np.mean(tri_xy, axis=0),
                    z_hint=float(np.mean(tri[:, 2])),
                )
            )
        return samples

    def _sample_roof_surface_at_xy(
        self,
        *,
        x: float,
        y: float,
        face_samples: Sequence[_FaceSample],
    ) -> Optional[Dict[str, Any]]:
        p = np.array([x, y], dtype=float)
        inside_matches: List[Tuple[float, _FaceSample]] = []
        for sample in face_samples:
            a, b, c = sample.tri_xy
            if _point_in_tri_xy(p, a, b, c):
                z = _plane_z_at_xy(sample.normal, sample.p0, x, y)
                inside_matches.append((z, sample))

        if inside_matches:
            inside_matches.sort(key=lambda t: t[0], reverse=True)
            z, best = inside_matches[0]
            return {
                "z": float(z),
                "normal": {
                    "x": float(best.normal[0]),
                    "y": float(best.normal[1]),
                    "z": float(best.normal[2]),
                },
                "face_index": int(best.face_index),
            }

        best = min(
            face_samples,
            key=lambda s: float(np.linalg.norm(p - s.centroid_xy)),
            default=None,
        )
        if best is None:
            return None
        z = _plane_z_at_xy(best.normal, best.p0, x, y)
        return {
            "z": float(z),
            "normal": {
                "x": float(best.normal[0]),
                "y": float(best.normal[1]),
                "z": float(best.normal[2]),
            },
            "face_index": int(best.face_index),
        }

    def _normal_to_euler_xyz(self, normal: np.ndarray) -> List[float]:
        """Return XYZ Euler (rad) rotating local +Y up-axis to *normal*."""
        n = _normalize(normal)
        if _norm(n) < 1e-8:
            return [0.0, 0.0, 0.0]
        try:
            from scipy.spatial.transform import Rotation

            src = np.array([0.0, 1.0, 0.0], dtype=float)
            rot, _ = Rotation.align_vectors([n], [src])
            return [float(v) for v in rot.as_euler("xyz", degrees=False)]
        except Exception:
            return [0.0, 0.0, 0.0]

    # ------------------------------------------------------------------
    # Stage 4: Clip + export placed ornaments
    # ------------------------------------------------------------------

    def clip_and_export_placements(
        self,
        *,
        assets: Sequence[Dict[str, Any]],
        placements: Sequence[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        """Apply transforms, clip ornaments, and export placed GLBs."""
        clip_stats = {"successes": 0, "failures": 0, "approximate_count": 0}
        if not assets or not placements:
            return [], clip_stats

        try:
            import trimesh
        except ImportError:
            logger.warning(
                "trimesh is required for roof ornament placement; skipping stage."
            )
            clip_stats["failures"] = min(len(assets), len(placements))
            return [], clip_stats

        self.output_dir.mkdir(parents=True, exist_ok=True)
        out: List[Dict[str, Any]] = []
        # Use all placements, cycling through assets when there are fewer
        # unique designs than placement slots (the same GLB is placed at
        # multiple positions rather than discarding extra placements).
        pair_count = len(placements)

        for i in range(pair_count):
            asset = assets[i % len(assets)]
            placement = dict(placements[i])
            glb_path = asset.get("glb")
            if not glb_path:
                clip_stats["failures"] += 1
                continue
            mesh = self._load_mesh(glb_path, trimesh)
            if mesh is None or len(mesh.vertices) == 0:
                clip_stats["failures"] += 1
                continue

            normal = np.array(
                [
                    float(placement["normal"]["x"]),
                    float(placement["normal"]["y"]),
                    float(placement["normal"]["z"]),
                ],
                dtype=float,
            )
            pos = np.array(
                [
                    float(placement["position"]["x"]),
                    float(placement["position"]["y"]),
                    float(placement["position"]["z"]),
                ],
                dtype=float,
            )

            transformed, scale_factor, euler = self._transform_mesh_to_roof(
                mesh=mesh,
                normal=normal,
                position=pos,
            )
            placement["transform"] = {
                "translation": [float(pos[0]), float(pos[1]), float(pos[2])],
                "rotation": euler,
                "scale": [scale_factor, scale_factor, scale_factor],
            }

            clip_ok = False
            clip_approximate = False
            if self.clip_enabled:
                clipped = self._clip_below_plane(
                    mesh=transformed,
                    plane_origin=pos,
                    plane_normal=normal,
                    trimesh_mod=trimesh,
                )
                region_poly = placement.get("region_polygon", [])
                clipped, clip_approximate = self._clip_to_region_footprint(
                    mesh=clipped,
                    polygon_xy=region_poly,
                    trimesh_mod=trimesh,
                )
                transformed = clipped
                clip_ok = transformed is not None and len(transformed.vertices) > 0
                if clip_ok:
                    clip_stats["successes"] += 1
                else:
                    clip_stats["failures"] += 1
                if clip_approximate:
                    clip_stats["approximate_count"] += 1
            else:
                clip_ok = True
                clip_stats["successes"] += 1

            if transformed is None or len(transformed.vertices) == 0:
                continue

            out_path = self.output_dir / f"{placement['placement_id']}_{asset['asset_id']}.glb"
            transformed.export(str(out_path))

            placement["asset_id"] = asset.get("asset_id")
            placement["prompt"] = asset.get("prompt")
            placement["source"] = asset.get("source")
            placement["placed_glb"] = str(out_path.resolve())
            placement["clip_applied"] = self.clip_enabled
            placement["clip_success"] = clip_ok
            placement["clip_approximate"] = clip_approximate
            out.append(placement)

        return out, clip_stats

    def _load_mesh(self, glb_path: str, trimesh_mod) -> Optional[Any]:
        path = Path(glb_path)
        if not path.exists():
            logger.warning("Roof ornament GLB not found: %s", path)
            return None
        try:
            loaded = trimesh_mod.load(str(path), force="scene")
        except Exception as exc:
            logger.warning("Failed to load roof ornament GLB '%s': %s", path, exc)
            return None

        if isinstance(loaded, trimesh_mod.Scene):
            geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh_mod.Trimesh)]
            if not geoms:
                return None
            # Bake texture visuals into face colours before concatenating
            # so that material data survives clipping.
            for g in geoms:
                self._bake_visual_to_face_colors(g)
            return trimesh_mod.util.concatenate(geoms)
        if isinstance(loaded, trimesh_mod.Trimesh):
            self._bake_visual_to_face_colors(loaded)
            return loaded
        return None

    @staticmethod
    def _bake_visual_to_face_colors(mesh: Any) -> None:
        """Convert texture/material visuals to per-face colours in-place.

        If the mesh already has ``ColorVisuals`` this is a no-op.
        """
        try:
            if mesh.visual.kind == "face":
                return  # already face colours
            # trimesh can convert texture visuals → face colours
            fc = mesh.visual.face_colors
            if fc is not None and len(fc) == len(mesh.faces):
                import trimesh as _tm
                mesh.visual = _tm.visual.ColorVisuals(
                    mesh=mesh, face_colors=fc,
                )
        except Exception:
            pass

    def _transform_mesh_to_roof(
        self,
        *,
        mesh: Any,
        normal: np.ndarray,  # noqa: ARG002 — kept for API compat
        position: np.ndarray,
    ) -> Tuple[Any, float, List[float]]:
        """Scale to target height, keep vertical, and place on roof surface.

        TRELLIS meshes are Y-up but the roof coordinate system is Z-up.
        This method converts the mesh to Z-up, scales it so its tallest
        extent matches ``target_height``, and places the base on the roof
        contact point.  The assembler later applies swap_yz_and_flip_winding
        to convert the whole scene to Y-up.
        """
        placed = mesh.copy()

        # Uniform scale by the tallest extent (before coord swap).
        extents = placed.bounding_box.extents
        max_extent = float(np.max(extents))
        scale = self.target_height / max(max_extent, 1e-6)
        placed.apply_scale(scale)

        # Convert from TRELLIS Y-up to pipeline Z-up: swap Y↔Z and flip
        # face winding to keep consistent normals.
        placed.vertices = placed.vertices[:, [0, 2, 1]]
        placed.faces = placed.faces[:, ::-1]

        # Move base to z=0 (Z-up).
        bmin = placed.bounds[0].copy()
        placed.apply_translation([0.0, 0.0, -float(bmin[2])])

        # No rotation — chimneys stay vertical.
        euler = [0.0, 0.0, 0.0]

        # Place on roof surface (Z-up position).
        placed.apply_translation(position)
        return placed, float(scale), euler

    def _clip_below_plane(
        self,
        *,
        mesh: Any,
        plane_origin: np.ndarray,
        plane_normal: np.ndarray,
        trimesh_mod,
    ) -> Any:
        """Keep only geometry on/above the host roof plane."""
        n = _normalize(plane_normal)
        if _norm(n) < 1e-8:
            return mesh
        return self._halfspace_filter_mesh(
            mesh=mesh,
            origin=plane_origin,
            normal=n,
            trimesh_mod=trimesh_mod,
        )

    def _clip_to_region_footprint(
        self,
        *,
        mesh: Any,
        polygon_xy: Sequence[Sequence[float]],
        trimesh_mod,
    ) -> Tuple[Any, bool]:
        """Clip by vertical half-spaces from region polygon edges."""
        if mesh is None or len(mesh.vertices) == 0:
            return mesh, False
        if not polygon_xy or len(polygon_xy) < 3:
            return mesh, False

        poly = np.array(polygon_xy, dtype=float)
        if len(poly) < 3:
            return mesh, False
        if _norm(poly[0] - poly[-1]) < 1e-8:
            poly = poly[:-1]
        if len(poly) < 3:
            return mesh, False

        approximate = False
        poly_ccw = ensure_ccw(poly)
        if not is_convex(poly_ccw):
            approximate = True
            try:
                from scipy.spatial import ConvexHull

                hull = ConvexHull(poly_ccw)
                poly_ccw = poly_ccw[hull.vertices]
            except Exception:
                pass

        clipped = mesh
        n = len(poly_ccw)
        for i in range(n):
            a = poly_ccw[i]
            b = poly_ccw[(i + 1) % n]
            edge = b - a
            if _norm(edge) < 1e-8:
                continue
            # For CCW polygons interior is to the left of each edge.
            inward = _normalize(np.array([-edge[1], edge[0], 0.0], dtype=float))
            origin = np.array([a[0], a[1], 0.0], dtype=float)
            clipped = self._halfspace_filter_mesh(
                mesh=clipped,
                origin=origin,
                normal=inward,
                trimesh_mod=trimesh_mod,
            )
            if clipped is None or len(clipped.vertices) == 0:
                break
        return clipped, approximate

    def _halfspace_filter_mesh(
        self,
        *,
        mesh: Any,
        origin: np.ndarray,
        normal: np.ndarray,
        trimesh_mod,
        eps: float = 1e-6,
    ) -> Any:
        """Simple half-space cut: keep faces fully on positive side.

        Preserves per-face colour data from the source mesh when present.
        """
        if mesh is None or len(mesh.vertices) == 0:
            return mesh
        verts = np.array(mesh.vertices, dtype=float)
        faces = np.array(mesh.faces, dtype=int)
        if len(faces) == 0:
            return mesh

        dist = (verts - origin) @ normal
        keep = np.all(dist[faces] >= -eps, axis=1)
        kept_faces = faces[keep]
        if len(kept_faces) == 0:
            return None

        out = trimesh_mod.Trimesh(vertices=verts.copy(), faces=kept_faces, process=False)

        # Carry over per-face colours if the source mesh has them.
        try:
            src_fc = mesh.visual.face_colors
            if src_fc is not None and len(src_fc) == len(faces):
                out.visual.face_colors = src_fc[keep]
        except Exception:
            pass

        if hasattr(out, "remove_unreferenced_vertices"):
            out.remove_unreferenced_vertices()
        return out
