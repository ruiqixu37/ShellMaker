"""
Trellis-2 Image-to-3D client with Google Gemini text-to-image frontend.

Uses Google Gemini to generate a reference image from a text prompt,
then feeds it to the TRELLIS.2 image-to-3D pipeline for mesh generation.
Drop-in alternative for :class:`TrellisClient` with the same public API.
"""

from __future__ import annotations

import logging
import io
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from .base_client import BaseTrellisClient

logger = logging.getLogger(__name__)

# Default Hugging Face model identifier.
DEFAULT_TRELLIS2_MODEL_ID = "microsoft/TRELLIS.2-4B"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash-image"

# Trellis-2 / o-voxel env vars – set before first import.
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _lazy_import_trellis2():
    """Import trellis2 modules lazily from the git submodule."""
    import sys

    trellis2_root = os.path.join(
        os.path.dirname(__file__), os.pardir, os.pardir, os.pardir,
        "third_party", "trellis2",
    )
    trellis2_root = os.path.normpath(trellis2_root)
    if trellis2_root not in sys.path:
        sys.path.insert(0, trellis2_root)

    # NOTE: Do NOT add o-voxel source dir to sys.path.  o_voxel must be
    # imported from site-packages where _C.so (the compiled CUDA extension)
    # is installed.  Putting the source tree first shadows the installed
    # package and causes a circular-import error for _C.

    from trellis2.pipelines import Trellis2ImageTo3DPipeline  # type: ignore
    from trellis2.utils import render_utils                    # type: ignore
    import o_voxel                                             # type: ignore

    return Trellis2ImageTo3DPipeline, render_utils, o_voxel


class Trellis2Client(BaseTrellisClient):
    """Manages a Gemini + TRELLIS.2 pipeline and exposes the same
    ``generate`` interface as :class:`TrellisClient`.

    Parameters
    ----------
    model_path : str or None
        Hugging Face repo id for the TRELLIS.2 model.
    gemini_model : str
        Google Gemini model name for image generation.
    output_dir : str or Path
        Directory where generated GLB files are stored.
    device : str
        Torch device string (``"cuda"`` or ``"cpu"``).
    simplify : int
        Decimation target for the GLB export.
    texture_size : int
        Texture resolution for the GLB export.
    seed : int or None
        Default seed for reproducibility.
    mesh_simplify_faces : int
        Triangle cap passed to ``mesh.simplify()`` before GLB export.
    pipeline_type : str or None
        TRELLIS.2 decode pipeline: ``"512"``, ``"1024"``, ``"1024_cascade"``
        or ``"1536_cascade"``.  Lower resolutions use substantially less
        GPU memory during decoding.  ``None`` keeps the model default
        (``"1024_cascade"`` for TRELLIS.2-4B).
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        gemini_model: str = DEFAULT_GEMINI_MODEL,
        output_dir: str | Path = "results/pretrained_parts",
        device: str = "cuda",
        simplify: int = 1_000_000,
        texture_size: int = 4096,
        seed: Optional[int] = None,
        mesh_simplify_faces: int = 16_777_216,
        recycle: bool = True,
        pipeline_type: Optional[str] = None,
    ):
        self.trellis2_model_id = model_path or DEFAULT_TRELLIS2_MODEL_ID
        self.gemini_model = gemini_model
        self.output_dir = Path(output_dir)
        self.device = device
        self.simplify = simplify
        self.texture_size = texture_size
        self.seed = seed
        self.mesh_simplify_faces = mesh_simplify_faces
        self.recycle = recycle
        self.pipeline_type = pipeline_type

        # Lazy-loaded pipeline (heavy GPU init only on first use).
        self._trellis2_pipeline = None

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------

    def _ensure_trellis2(self):
        """Load the TRELLIS.2 pipeline on first use."""
        if self._trellis2_pipeline is not None:
            return
        Trellis2ImageTo3DPipeline, _, _ = _lazy_import_trellis2()
        logger.info("Loading TRELLIS.2 model from '%s' …", self.trellis2_model_id)
        self._trellis2_pipeline = Trellis2ImageTo3DPipeline.from_pretrained(
            self.trellis2_model_id
        )
        if self.device == "cuda":
            self._trellis2_pipeline.cuda()
        logger.info("TRELLIS.2 pipeline ready on %s.", self.device)

    @staticmethod
    def _coerce_pil_image(image_obj: Any, inline_data: Any = None) -> Any:
        """Return a PIL-compatible image from Gemini SDK objects."""
        from PIL import Image

        def _from_raw(raw: Any) -> Any:
            if isinstance(raw, str):
                # Some SDK versions expose inline bytes as base64 strings.
                import base64
                raw = base64.b64decode(raw)
            if isinstance(raw, (bytes, bytearray)):
                return Image.open(io.BytesIO(raw))
            return None

        candidate = image_obj
        if candidate is not None:
            if hasattr(candidate, "mode") and hasattr(candidate, "save"):
                return candidate
            for attr in ("image", "pil_image", "_pil_image", "image_bytes", "bytes", "data"):
                converted = _from_raw(getattr(candidate, attr, None))
                if converted is not None:
                    return converted
                nested = getattr(candidate, attr, None)
                if nested is not None and hasattr(nested, "mode") and hasattr(nested, "save"):
                    return nested

        if inline_data is not None:
            converted = _from_raw(getattr(inline_data, "data", None))
            if converted is not None:
                return converted

        raise TypeError("Could not convert Gemini image output to a PIL image")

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
        """Run text→image→3D generation and persist the result.

        Parameters
        ----------
        prompt : str
            Text description of the part to generate.
        tag : str
            Human-friendly label used in the file name.
        seed : int or None
            Per-call seed override.
        save_video : bool
            If *True*, also render and save a preview video.

        Returns
        -------
        dict
            ``{"glb": <path>, "ply": <path>, "videos": [...], "prompt": ...,
              "seed": ..., "source": "trellis2"}``
        """
        effective_seed = seed if seed is not None else self.seed

        # ---- determine output paths -----------------------------------------
        slug = tag or self._slug(prompt)
        part_dir = self.output_dir / slug
        glb_path = part_dir / f"{slug}.glb"
        ply_path = part_dir / f"{slug}.ply"
        image_path = part_dir / f"{slug}_ref.png"

        # ---- skip if already generated --------------------------------------
        if self.recycle and glb_path.exists():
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
                "source": "trellis2",
            }

        part_dir.mkdir(parents=True, exist_ok=True)

        # ---- Stage 1: text → image (Gemini) --------------------------------
        if self.recycle and image_path.exists():
            from PIL import Image
            logger.info("Using cached reference image '%s'.", image_path)
            ref_image = Image.open(image_path)
        else:
            from google import genai  # type: ignore

            logger.info(
                "Generating reference image via Gemini (%s) for: '%s'",
                self.gemini_model, prompt,
            )
            client = genai.Client()
            image_prompt = prompt + ", no letters or words"
            response = client.models.generate_content(
                model=self.gemini_model,
                contents=[image_prompt],
            )
            ref_image = None
            for part in response.parts:
                if part.inline_data is not None:
                    try:
                        ref_image = self._coerce_pil_image(
                            part.as_image(),
                            inline_data=part.inline_data,
                        )
                    except Exception:
                        # Some SDK builds fail `as_image()`, but still include raw bytes.
                        ref_image = self._coerce_pil_image(None, inline_data=part.inline_data)
                    break
                if part.text is not None:
                    logger.debug("Gemini text part: %s", part.text)
            if ref_image is None:
                raise RuntimeError(
                    "Gemini returned no image content for prompt: %s" % prompt
                )
            if getattr(ref_image, "mode", None) != "RGB":
                ref_image = ref_image.convert("RGB")
            ref_image.save(str(image_path))
            logger.info("Saved reference image → %s", image_path)

        # ---- Stage 2: image → 3D (TRELLIS.2) -------------------------------
        self._ensure_trellis2()
        _, render_utils, o_voxel = _lazy_import_trellis2()

        import torch
        torch.cuda.empty_cache()

        logger.info("Generating 3D mesh from reference image …")
        run_kwargs = {}
        if self.pipeline_type:
            run_kwargs["pipeline_type"] = self.pipeline_type
        mesh = self._trellis2_pipeline.run(ref_image, **run_kwargs)[0]
        mesh.simplify(self.mesh_simplify_faces)

        # Free GPU memory from Trellis inference before heavy post-processing.
        torch.cuda.empty_cache()

        # ---- export GLB -----------------------------------------------------
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=mesh.layout,
            voxel_size=mesh.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=self.simplify,
            texture_size=self.texture_size,
            remesh=True,
            remesh_band=1,
            remesh_project=0,
            verbose=True,
        )
        glb.export(str(glb_path), extension_webp=True)
        logger.info("Saved GLB  → %s", glb_path)

        # ---- optional preview video -----------------------------------------
        video_paths: List[str] = []
        if save_video:
            import imageio  # type: ignore

            video = render_utils.render_video(mesh)
            video_frames = render_utils.make_pbr_vis_frames(video)
            vpath = part_dir / f"{slug}_preview.mp4"
            imageio.mimsave(str(vpath), video_frames, fps=15)
            video_paths.append(str(vpath))
            logger.info("Saved video → %s", vpath)

        return {
            "glb": str(glb_path),
            "ply": str(ply_path),
            "videos": video_paths,
            "prompt": prompt,
            "seed": effective_seed,
            "source": "trellis2",
        }
