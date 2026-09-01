"""
CLIP-based wall-texture selector.

Loads a pre-computed database of CLIP image embeddings (one per diffuse
texture) and selects the texture whose embedding is closest to the CLIP
text embedding of a given style prompt.

Expected database format (created by ``scripts/extract_clip_features.py``)::

    {
        "embeddings":     Tensor[N, D],   # L2-normalised CLIP image embeddings
        "folders":        list[str],       # subfolder relative to textures root
        "relative_paths": list[str],       # file path relative to textures root
    }
"""

from __future__ import annotations

import functools
import os

import clip
import torch
import logging


@functools.lru_cache(maxsize=2)
def get_clip_model(clip_model: str, device: str):
    """Load a CLIP model once per (variant, device) and cache it.

    Shared by the independent selector below and the coherent
    wall/roof pair selector so repeated selections in one process do
    not reload the ~1.7 GB checkpoint each time.
    """
    model, preprocess = clip.load(clip_model, device=device)
    model.eval()
    return model, preprocess


def select_texture_by_style(
    style_prompt: str,
    texture_db_path: str,
    textures_root: str,
    device: str = "cuda",
    clip_model: str = "ViT-L/14",
    seed: int = 42,
    top_k: int = 10,
    prompt_suffix: str = "Exterior wall material texture, seamless, PBR, close-up.",
) -> str:
    """Return the absolute path to the texture folder that best matches *style_prompt*.

    Parameters
    ----------
    style_prompt:
        Free-form text describing the desired architectural style.
    texture_db_path:
        Path to the ``.pt`` file produced by ``scripts/extract_clip_features.py``
        (contains ``embeddings``, ``folders``, ``relative_paths``).
    textures_root:
        Root directory that the ``folders`` entries are relative to
        (e.g. ``data/wall_textures/textures``).
    device:
        Torch device used for CLIP inference (``"cuda"`` or ``"cpu"``).
    clip_model:
        CLIP architecture variant to use.  Must match the model used when
        the embeddings were computed.
    prompt_suffix:
        Suffix appended to the style prompt for CLIP text encoding.
        Default is wall-oriented; for roofs use e.g.
        ``"Roof material texture, seamless, PBR, close-up."``.

    Returns
    -------
    str
        Absolute path to the subfolder containing the best-matching texture
        maps (diffuse, normal, roughness, …).
    """
    db = torch.load(texture_db_path, map_location="cpu", weights_only=True)
    image_embeddings: torch.Tensor = db["embeddings"].float()  # (N, D)
    folders: list[str] = db["folders"]

    model, _ = get_clip_model(clip_model, device)
    prompt = f"{style_prompt}. {prompt_suffix}"
    logging.info(f"  [CLIP texture selector] selecting texture for prompt: '{prompt}'")
    text_tokens = clip.tokenize([prompt]).to(device)
    with torch.no_grad():
        text_emb = model.encode_text(text_tokens)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
        text_emb = text_emb.cpu().float()

    # Cosine similarity (embeddings are already L2-normalised).
    # Pick randomly from the top K matches.
    similarities = (image_embeddings @ text_emb.T).squeeze(-1)  # (N,)
    if top_k is not None and top_k > 0:
        logging.info(f"  [CLIP texture selector] picking randomly from top {top_k} matches...")
        top_k = min(top_k, len(similarities))
        top_k_indices = torch.topk(similarities, k=top_k).indices
        rng = torch.Generator(device=top_k_indices.device).manual_seed(
            seed if seed is not None else 0
        )
        random_idx = torch.randint(len(top_k_indices), (1,), generator=rng).item()
        best_idx = top_k_indices[random_idx].item()
    else:
        best_idx = torch.argmax(similarities).item()

    best_folder = os.path.join(os.path.abspath(textures_root), folders[best_idx])
    logging.info(f"  [CLIP texture selector] best match: {folders[best_idx]}  "
          f"(score={similarities[best_idx]:.4f})")
    return best_folder
