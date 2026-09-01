"""
Joint wall-roof texture selector with compatibility-aware reranking.

Selects a coherent `(wall, roof)` texture pair by combining:
1) CLIP prompt relevance for wall and roof candidates,
2) A precomputed wall-roof compatibility matrix.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import clip
import torch
import yaml

from .texture_selector import get_clip_model


WALL_PROMPT_SUFFIX = "Exterior wall material texture, seamless, PBR, close-up."
ROOF_PROMPT_SUFFIX = "Roof material texture, seamless, PBR, close-up."


def _load_torch(path: str) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _norm_folder_key(folder: str) -> str:
    return folder.replace("\\", "/").strip("/")


def _tokenize_name(name: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", name.lower()) if t}


def _match_any(patterns: Sequence[str], *, tokens: set[str], raw_name: str) -> bool:
    raw_norm = raw_name.replace("/", "_")
    for pattern in patterns:
        pat = str(pattern).strip().lower()
        if not pat:
            continue
        if "_" in pat or "-" in pat:
            pat_norm = pat.replace("-", "_")
            if pat_norm in raw_norm:
                return True
        if pat in tokens or pat in raw_name or pat in raw_norm:
            return True
    return False


def _infer_suitability_from_taxonomy(
    folders: Sequence[str],
    taxonomy_path: Optional[str],
    *,
    side: str,
) -> Optional[torch.Tensor]:
    if not taxonomy_path:
        return None
    if not os.path.isfile(taxonomy_path):
        return None

    with open(taxonomy_path, "r", encoding="utf-8") as f:
        taxonomy = yaml.safe_load(f) or {}
    rule = taxonomy.get("suitability", {}).get(side, {})
    if not rule:
        return None

    include = rule.get("include_any", [])
    exclude = rule.get("exclude_any", [])
    whitelist = rule.get("whitelist_any", [])

    suitability = []
    for folder in folders:
        raw = folder.lower().replace(".blend", "").replace("\\", "/")
        tokens = _tokenize_name(raw.replace("/", "_"))
        if whitelist and _match_any(whitelist, tokens=tokens, raw_name=raw):
            suitability.append(True)
            continue
        if include and not _match_any(include, tokens=tokens, raw_name=raw):
            suitability.append(False)
            continue
        if exclude and _match_any(exclude, tokens=tokens, raw_name=raw):
            suitability.append(False)
            continue
        suitability.append(True)
    return torch.as_tensor(suitability, dtype=torch.bool)


def _get_suitability_mask(
    metadata: Sequence[Dict[str, Any]],
    folders: Sequence[str],
    *,
    key: str,
    taxonomy_path: Optional[str],
    side: str,
) -> torch.Tensor:
    has_key = any(key in m for m in metadata)
    if has_key:
        mask = torch.as_tensor([bool(m.get(key, True)) for m in metadata], dtype=torch.bool)
    else:
        inferred = _infer_suitability_from_taxonomy(folders, taxonomy_path, side=side)
        if inferred is not None:
            mask = inferred
        else:
            mask = torch.ones(len(folders), dtype=torch.bool)

    if not mask.any():
        # Never dead-end the selector: if a filter wipes all candidates,
        # fall back to allowing all for that side.
        mask = torch.ones(len(folders), dtype=torch.bool)
    return mask


def _encode_prompt_similarity(
    *,
    style_prompt: str,
    suffix: str,
    embeddings: torch.Tensor,
    model,
    device: str,
) -> torch.Tensor:
    prompt = f"{style_prompt}. {suffix}"
    text_tokens = clip.tokenize([prompt]).to(device)
    with torch.no_grad():
        text_emb = model.encode_text(text_tokens)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
    text_emb = text_emb.cpu().float()
    sim = (embeddings @ text_emb.T).squeeze(-1)
    return ((sim + 1.0) / 2.0).clamp(0.0, 1.0)


def _topk_indices(scores: torch.Tensor, mask: torch.Tensor, top_k: int) -> torch.Tensor:
    if scores.numel() == 0:
        return torch.empty((0,), dtype=torch.long)

    masked = scores.clone()
    masked[~mask] = -1.0
    eligible = int(mask.sum().item())
    if eligible <= 0:
        masked = scores
        eligible = scores.numel()
    if top_k <= 0:
        k = eligible
    else:
        k = min(top_k, eligible)
    return torch.topk(masked, k=k).indices


def _sample_top_candidates(
    candidates: List[Dict[str, Any]],
    *,
    top_m: int,
    temperature: float,
    seed: int,
) -> Dict[str, Any]:
    if not candidates:
        raise ValueError("No candidates provided for sampling.")

    chosen_m = min(max(int(top_m), 1), len(candidates))
    shortlist = candidates[:chosen_m]
    if len(shortlist) == 1:
        return shortlist[0]

    temp = max(float(temperature), 1e-4)
    logits = torch.tensor([float(c["score_total"]) for c in shortlist], dtype=torch.float32)
    probs = torch.softmax(logits / temp, dim=0)
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    selected_idx = int(torch.multinomial(probs, 1, generator=rng).item())
    return shortlist[selected_idx]


def _align_compatibility_db(
    *,
    compat_db: Dict[str, Any],
    wall_folders: Sequence[str],
    roof_folders: Sequence[str],
) -> Tuple[torch.Tensor, List[Dict[str, Any]], List[Dict[str, Any]]]:
    compat = torch.as_tensor(compat_db["compatibility"], dtype=torch.float32).clamp(0.0, 1.0)
    compat_wall_folders = [_norm_folder_key(str(x)) for x in compat_db["wall_folders"]]
    compat_roof_folders = [_norm_folder_key(str(x)) for x in compat_db["roof_folders"]]
    wall_meta_src = [dict(m) for m in compat_db.get("wall_metadata", [])]
    roof_meta_src = [dict(m) for m in compat_db.get("roof_metadata", [])]

    row_map = {name: i for i, name in enumerate(compat_wall_folders)}
    col_map = {name: i for i, name in enumerate(compat_roof_folders)}

    row_idx: List[int] = []
    col_idx: List[int] = []
    missing_walls: List[str] = []
    missing_roofs: List[str] = []
    for folder in wall_folders:
        key = _norm_folder_key(folder)
        idx = row_map.get(key)
        if idx is None:
            missing_walls.append(folder)
            continue
        row_idx.append(idx)
    for folder in roof_folders:
        key = _norm_folder_key(folder)
        idx = col_map.get(key)
        if idx is None:
            missing_roofs.append(folder)
            continue
        col_idx.append(idx)

    if missing_walls or missing_roofs:
        details = []
        if missing_walls:
            details.append(f"missing {len(missing_walls)} wall folders in compat DB")
        if missing_roofs:
            details.append(f"missing {len(missing_roofs)} roof folders in compat DB")
        raise ValueError("Compatibility DB misalignment: " + ", ".join(details))

    aligned = compat[row_idx][:, col_idx]
    wall_meta: List[Dict[str, Any]] = []
    roof_meta: List[Dict[str, Any]] = []
    for src_idx in row_idx:
        if src_idx < len(wall_meta_src):
            wall_meta.append(wall_meta_src[src_idx])
        else:
            wall_meta.append({})
    for src_idx in col_idx:
        if src_idx < len(roof_meta_src):
            roof_meta.append(roof_meta_src[src_idx])
        else:
            roof_meta.append({})
    return aligned, wall_meta, roof_meta


def _resolve_locked_wall_index(
    *,
    locked_wall_dir: Optional[str],
    wall_textures_root: str,
    wall_folders: Sequence[str],
) -> Optional[int]:
    if not locked_wall_dir:
        return None
    wall_root = os.path.abspath(wall_textures_root)
    candidate = os.path.abspath(locked_wall_dir)
    sub = os.path.join(candidate, "textures")
    if os.path.isdir(sub):
        candidate = sub

    try:
        rel = os.path.relpath(candidate, wall_root)
    except ValueError:
        return None
    if rel.startswith(".."):
        return None

    rel_key = _norm_folder_key(rel)
    folder_map = {_norm_folder_key(f): i for i, f in enumerate(wall_folders)}
    if rel_key in folder_map:
        return folder_map[rel_key]
    # Allow user to pass the .blend folder while DB stores "<blend>/textures".
    alt_key = _norm_folder_key(os.path.join(rel, "textures"))
    if alt_key in folder_map:
        return folder_map[alt_key]
    return None


def select_coherent_texture_pair(
    *,
    style_prompt: str,
    wall_texture_db_path: str,
    wall_textures_root: str,
    roof_texture_db_path: str,
    roof_textures_root: str,
    texture_compat_db_path: str,
    texture_taxonomy_path: Optional[str] = None,
    device: str = "cuda",
    clip_model: str = "ViT-L/14",
    seed: int = 42,
    top_k_wall: int = 64,
    top_k_roof: int = 16,
    top_m: int = 8,
    temperature: float = 0.12,
    locked_wall_dir: Optional[str] = None,
    wall_style_prompt: Optional[str] = None,
    roof_style_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    if not os.path.isfile(texture_compat_db_path):
        raise FileNotFoundError(f"Compatibility DB not found: {texture_compat_db_path}")

    wall_db = _load_torch(wall_texture_db_path)
    roof_db = _load_torch(roof_texture_db_path)
    wall_emb = torch.as_tensor(wall_db["embeddings"], dtype=torch.float32)
    roof_emb = torch.as_tensor(roof_db["embeddings"], dtype=torch.float32)
    wall_emb = wall_emb / wall_emb.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    roof_emb = roof_emb / roof_emb.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    wall_folders = [str(x) for x in wall_db["folders"]]
    roof_folders = [str(x) for x in roof_db["folders"]]
    compat_db = _load_torch(texture_compat_db_path)
    compat, wall_meta, roof_meta = _align_compatibility_db(
        compat_db=compat_db,
        wall_folders=wall_folders,
        roof_folders=roof_folders,
    )

    wall_mask = _get_suitability_mask(
        wall_meta,
        wall_folders,
        key="suitable_wall",
        taxonomy_path=texture_taxonomy_path,
        side="wall",
    )
    roof_mask = _get_suitability_mask(
        roof_meta,
        roof_folders,
        key="suitable_roof",
        taxonomy_path=texture_taxonomy_path,
        side="roof",
    )

    model, _ = get_clip_model(clip_model, device)
    wall_sem = _encode_prompt_similarity(
        style_prompt=wall_style_prompt or style_prompt,
        suffix=WALL_PROMPT_SUFFIX,
        embeddings=wall_emb,
        model=model,
        device=device,
    )
    roof_sem = _encode_prompt_similarity(
        style_prompt=roof_style_prompt or style_prompt,
        suffix=ROOF_PROMPT_SUFFIX,
        embeddings=roof_emb,
        model=model,
        device=device,
    )

    locked_wall_idx = _resolve_locked_wall_index(
        locked_wall_dir=locked_wall_dir,
        wall_textures_root=wall_textures_root,
        wall_folders=wall_folders,
    )
    if locked_wall_dir and locked_wall_idx is None:
        raise ValueError(
            "Explicit wall texture directory is not present in wall texture DB; "
            "cannot run locked-wall coherent roof selection."
        )

    pair_candidates: List[Dict[str, Any]] = []
    if locked_wall_idx is not None:
        roof_top = _topk_indices(roof_sem, roof_mask, top_k_roof).tolist()
        for ri in roof_top:
            c = float(compat[locked_wall_idx, ri].item())
            sr = float(roof_sem[ri].item())
            sw = float(wall_sem[locked_wall_idx].item())
            score_total = 0.65 * c + 0.35 * sr
            pair_candidates.append({
                "wall_idx": locked_wall_idx,
                "roof_idx": ri,
                "score_total": float(score_total),
                "score_components": {
                    "semantic_wall": sw,
                    "semantic_roof": sr,
                    "compatibility": c,
                },
            })
        mode = "joint_locked_wall"
    else:
        wall_top = _topk_indices(wall_sem, wall_mask, top_k_wall).tolist()
        roof_top = _topk_indices(roof_sem, roof_mask, top_k_roof).tolist()
        for wi in wall_top:
            for ri in roof_top:
                sw = float(wall_sem[wi].item())
                sr = float(roof_sem[ri].item())
                c = float(compat[wi, ri].item())
                score_total = 0.40 * sw + 0.30 * sr + 0.30 * c
                pair_candidates.append({
                    "wall_idx": wi,
                    "roof_idx": ri,
                    "score_total": float(score_total),
                    "score_components": {
                        "semantic_wall": sw,
                        "semantic_roof": sr,
                        "compatibility": c,
                    },
                })
        mode = "joint"

    if not pair_candidates:
        raise ValueError("No texture pairs available after filtering.")

    pair_candidates.sort(key=lambda x: x["score_total"], reverse=True)
    for rank, cand in enumerate(pair_candidates, start=1):
        cand["pair_rank"] = rank

    selected = _sample_top_candidates(
        pair_candidates,
        top_m=top_m,
        temperature=temperature,
        seed=seed,
    )
    wall_idx = int(selected["wall_idx"])
    roof_idx = int(selected["roof_idx"])

    shortlisted_pairs = []
    for cand in pair_candidates[: min(max(int(top_m), 1), len(pair_candidates))]:
        shortlisted_pairs.append({
            "pair_rank": int(cand["pair_rank"]),
            "wall_folder": wall_folders[int(cand["wall_idx"])],
            "roof_folder": roof_folders[int(cand["roof_idx"])],
            "score_total": float(cand["score_total"]),
            "score_components": {
                "semantic_wall": float(cand["score_components"]["semantic_wall"]),
                "semantic_roof": float(cand["score_components"]["semantic_roof"]),
                "compatibility": float(cand["score_components"]["compatibility"]),
            },
        })

    return {
        "mode": mode,
        "wall_folder": wall_folders[wall_idx],
        "roof_folder": roof_folders[roof_idx],
        "wall_dir": os.path.join(os.path.abspath(wall_textures_root), wall_folders[wall_idx]),
        "roof_dir": os.path.join(os.path.abspath(roof_textures_root), roof_folders[roof_idx]),
        "pair_rank": int(selected["pair_rank"]),
        "score_total": float(selected["score_total"]),
        "score_components": {
            "semantic_wall": float(selected["score_components"]["semantic_wall"]),
            "semantic_roof": float(selected["score_components"]["semantic_roof"]),
            "compatibility": float(selected["score_components"]["compatibility"]),
        },
        "shortlisted_pairs": shortlisted_pairs,
    }
