"""
Trellis Text-to-3D client.

Wraps the third-party Trellis pipeline so that the rest of ShellMaker can
request 3D assets from text prompts without knowing Trellis internals.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base_client import BaseTrellisClient

logger = logging.getLogger(__name__)

# Default Hugging Face model identifier used when no local path is given.
DEFAULT_MODEL_ID = "microsoft/TRELLIS-text-xlarge"

# Trellis-specific env variables – set *before* first import.
os.environ.setdefault("SPCONV_ALGO", "native")


def _lazy_import_trellis():
    """Import trellis modules lazily so the rest of ShellMaker works without
    them installed (e.g. during unit tests or when ``use_pretrained=False``)."""
    # Allow importing from third_party/trellis if it's not installed as a
    # package (i.e. added as a git submodule).
    import sys
    trellis_root = os.path.join(
        os.path.dirname(__file__), os.pardir, os.pardir, os.pardir,
        "third_party", "trellis",
    )
    trellis_root = os.path.normpath(trellis_root)
    if trellis_root not in sys.path:
        sys.path.insert(0, trellis_root)

    from trellis.pipelines import TrellisTextTo3DPipeline          # type: ignore
    from trellis.utils import postprocessing_utils, render_utils    # type: ignore
    return TrellisTextTo3DPipeline, postprocessing_utils, render_utils


class TrellisClient(BaseTrellisClient):
    """Manages a single Trellis text-to-3D pipeline instance and exposes a
    simple ``generate`` method that returns file paths of saved assets.

    Parameters
    ----------
    model_path : str or None
        Local folder **or** Hugging Face repo id.  Falls back to
        ``DEFAULT_MODEL_ID`` when *None*.
    output_dir : str or Path
        Directory where generated GLB / PLY files are stored.
    device : str
        Torch device string (``"cuda"`` or ``"cpu"``).
    simplify : float
        Triangle-simplification ratio passed to ``to_glb`` (0–1).
    texture_size : int
        Texture resolution for the GLB export.
    seed : int or None
        Default seed for reproducibility.
    sparse_structure_sampler_params : dict or None
        Optional sampler overrides for the sparse-structure stage.
    slat_sampler_params : dict or None
        Optional sampler overrides for the SLAT stage.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        output_dir: str | Path = "results/pretrained_parts",
        device: str = "cuda",
        simplify: float = 0.95,
        texture_size: int = 1024,
        seed: Optional[int] = None,
        sparse_structure_sampler_params: Optional[Dict[str, Any]] = None,
        slat_sampler_params: Optional[Dict[str, Any]] = None,
    ):
        self.model_id = model_path or DEFAULT_MODEL_ID
        self.output_dir = Path(output_dir)
        self.device = device
        self.simplify = simplify
        self.texture_size = texture_size
        self.seed = seed
        self.sparse_structure_sampler_params = sparse_structure_sampler_params or {}
        self.slat_sampler_params = slat_sampler_params or {}

        # Lazy-loaded pipeline (heavy GPU init only on first use).
        self._pipeline = None

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------

    def _ensure_pipeline(self):
        """Load the Trellis pipeline on first use."""
        if self._pipeline is not None:
            return
        TrellisTextTo3DPipeline, _, _ = _lazy_import_trellis()
        logger.info("Loading Trellis model from '%s' …", self.model_id)
        self._pipeline = TrellisTextTo3DPipeline.from_pretrained(self.model_id)
        if self.device == "cuda":
            self._pipeline.cuda()
        logger.info("Trellis pipeline ready on %s.", self.device)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        *,
        tag: str = "",
        seed: Optional[int] = None,
        save_video: bool = False,
    ) -> Dict[str, Any]:
        """Run text-to-3D generation and persist the result.

        Parameters
        ----------
        prompt : str
            Text description of the part to generate
            (e.g. ``"a modern glass window frame"``).
        tag : str
            Human-friendly label used in the file name.  When empty a hash of
            *prompt* is used instead.
        seed : int or None
            Per-call seed override.  Falls back to ``self.seed``.
        save_video : bool
            If *True*, also render and save preview videos.

        Returns
        -------
        dict
            ``{"glb": <path>, "ply": <path>, "videos": [...], "prompt": ...,
              "seed": ..., "source": "trellis"}``
        """
        effective_seed = seed if seed is not None else self.seed

        # ---- determine output paths ---------------------------------------
        slug = tag or self._slug(prompt)
        part_dir = self.output_dir / slug
        glb_path = part_dir / f"{slug}.glb"
        ply_path = part_dir / f"{slug}.ply"

        # ---- skip if already generated ------------------------------------
        if glb_path.exists():
            logger.info(
                "GLB '%s' already exists – skipping generation for '%s'.",
                glb_path, slug,
            )
            return {
                "glb": str(glb_path),
                "ply": str(ply_path),
                "videos": [],
                "prompt": prompt,
                "seed": effective_seed,
                "source": "trellis",
            }

        # ---- run inference ------------------------------------------------
        self._ensure_pipeline()
        _, postprocessing_utils, render_utils = _lazy_import_trellis()

        run_kwargs: Dict[str, Any] = {}
        if effective_seed is not None:
            run_kwargs["seed"] = effective_seed
        if self.sparse_structure_sampler_params:
            run_kwargs["sparse_structure_sampler_params"] = (
                self.sparse_structure_sampler_params
            )
        if self.slat_sampler_params:
            run_kwargs["slat_sampler_params"] = self.slat_sampler_params

        logger.info("Generating 3D asset for prompt: '%s'", prompt)
        outputs = self._pipeline.run(prompt, **run_kwargs)

        part_dir.mkdir(parents=True, exist_ok=True)

        # ---- export GLB ---------------------------------------------------
        glb = postprocessing_utils.to_glb(
            outputs["gaussian"][0],
            outputs["mesh"][0],
            simplify=self.simplify,
            texture_size=self.texture_size,
        )
        glb.export(str(glb_path))
        logger.info("Saved GLB  → %s", glb_path)

        # # ---- export PLY ---------------------------------------------------
        # outputs["gaussian"][0].save_ply(str(ply_path))
        # logger.info("Saved PLY  → %s", ply_path)

        # ---- optional preview videos --------------------------------------
        video_paths: List[str] = []
        if save_video:
            import imageio  # type: ignore

            for kind, key in [
                ("gs_color", "gaussian"),
                ("rf_color", "radiance_field"),
                ("mesh_normal", "mesh"),
            ]:
                render_key = "normal" if "normal" in kind else "color"
                video = render_utils.render_video(outputs[key][0])[render_key]
                vpath = part_dir / f"{slug}_{kind}.mp4"
                imageio.mimsave(str(vpath), video, fps=30)
                video_paths.append(str(vpath))
                logger.info("Saved video → %s", vpath)

        return {
            "glb": str(glb_path),
            "ply": str(ply_path),
            "videos": video_paths,
            "prompt": prompt,
            "seed": effective_seed,
            "source": "trellis",
        }

