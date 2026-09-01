"""
Build a wall-roof texture compatibility database.

This script combines:
1) Curated family compatibility priors (from taxonomy YAML),
2) Diffuse-image statistics (color + frequency),
3) CLIP image-embedding similarity (from existing texture_db.pt files),

into a precomputed compatibility matrix used by coherent wall/roof
pair selection at runtime.
"""

from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch
import yaml
from PIL import Image


LAB_NORM = math.sqrt(3.0 * (255.0 ** 2))
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".exr", ".tif", ".tiff"}


def _load_torch(path: str) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        # Fallback for older torch versions that do not support weights_only.
        return torch.load(path, map_location="cpu")


def _normalize_embeddings(embeddings: torch.Tensor) -> torch.Tensor:
    emb = embeddings.float()
    return emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _find_diffuse(folder: Path) -> Path | None:
    if not folder.is_dir():
        return None
    for f in folder.iterdir():
        name = f.name.lower()
        if f.suffix.lower() in IMAGE_EXTS and ("diff" in name or "diffuse" in name):
            return f
    return None


def _tokenize_name(name: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", name.lower()) if t}


def _match_any(
    patterns: Iterable[str],
    *,
    tokens: set[str],
    raw_name: str,
) -> bool:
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


def _infer_family(
    *,
    tokens: set[str],
    raw_name: str,
    families_cfg: Dict[str, Dict[str, Any]],
) -> str:
    for family, rule in families_cfg.items():
        if _match_any(rule.get("match_any", []), tokens=tokens, raw_name=raw_name):
            return family
    return "unknown"


def _infer_suitability(
    *,
    tokens: set[str],
    raw_name: str,
    rule: Dict[str, Any],
) -> bool:
    whitelist = rule.get("whitelist_any", [])
    include = rule.get("include_any", [])
    exclude = rule.get("exclude_any", [])

    if whitelist and _match_any(whitelist, tokens=tokens, raw_name=raw_name):
        return True
    if include and not _match_any(include, tokens=tokens, raw_name=raw_name):
        return False
    if exclude and _match_any(exclude, tokens=tokens, raw_name=raw_name):
        return False
    return True


def _dominant_frequency(
    image_path: Path,
    *,
    analysis_size: int,
    low_freq_cutoff: int,
) -> float:
    img = Image.open(image_path).convert("L").resize(
        (analysis_size, analysis_size), Image.LANCZOS
    )
    arr = np.asarray(img, dtype=np.float64)
    arr -= arr.mean()
    fft = np.fft.fft2(arr)
    power = np.abs(np.fft.fftshift(fft)) ** 2

    cy = cx = analysis_size // 2
    y, x = np.ogrid[:analysis_size, :analysis_size]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(int)
    max_r = min(cx, cy)

    radial_power = np.zeros(max_r, dtype=np.float64)
    for ri in range(max_r):
        mask = r == ri
        if mask.any():
            radial_power[ri] = power[mask].mean()

    freqs = np.arange(max_r, dtype=np.float64)
    weights = radial_power[low_freq_cutoff:]
    freq_range = freqs[low_freq_cutoff:]
    total_weight = float(weights.sum())
    if total_weight <= 0:
        return 1.0
    return float((freq_range * weights).sum() / total_weight)


def _image_stats(
    image_path: Path,
    *,
    analysis_size: int,
    low_freq_cutoff: int,
) -> Tuple[List[float], float, float]:
    rgb = Image.open(image_path).convert("RGB")
    lab = np.asarray(rgb.convert("LAB"), dtype=np.float32)
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32)

    mean_lab = lab.mean(axis=(0, 1)).tolist()
    saturation = float((hsv[..., 1] / 255.0).mean())
    dom_freq = _dominant_frequency(
        image_path,
        analysis_size=analysis_size,
        low_freq_cutoff=low_freq_cutoff,
    )
    return [float(v) for v in mean_lab], saturation, dom_freq


def _family_prior(
    wall_family: str,
    roof_family: str,
    compat_cfg: Dict[str, Any],
) -> float:
    matrix = compat_cfg.get("matrix", {})
    default = float(compat_cfg.get("default", 0.55))
    unknown = float(compat_cfg.get("unknown", default))

    if wall_family == "unknown" or roof_family == "unknown":
        return float(np.clip(unknown, 0.0, 1.0))

    if wall_family in matrix and roof_family in matrix[wall_family]:
        return float(np.clip(matrix[wall_family][roof_family], 0.0, 1.0))
    if roof_family in matrix and wall_family in matrix[roof_family]:
        return float(np.clip(matrix[roof_family][wall_family], 0.0, 1.0))
    return float(np.clip(default, 0.0, 1.0))


def _color_harmony(w_meta: Dict[str, Any], r_meta: Dict[str, Any]) -> float:
    w_lab = np.asarray(w_meta["mean_lab"], dtype=np.float64)
    r_lab = np.asarray(r_meta["mean_lab"], dtype=np.float64)
    delta = np.linalg.norm(w_lab - r_lab) / LAB_NORM
    delta_score = float(np.clip(1.0 - delta, 0.0, 1.0))

    sat_diff = abs(float(w_meta["saturation"]) - float(r_meta["saturation"]))
    sat_score = float(np.clip(1.0 - sat_diff, 0.0, 1.0))
    return float(np.clip(0.7 * delta_score + 0.3 * sat_score, 0.0, 1.0))


def _frequency_harmony(w_meta: Dict[str, Any], r_meta: Dict[str, Any]) -> float:
    w_f = max(float(w_meta["dominant_frequency"]), 1e-6)
    r_f = max(float(r_meta["dominant_frequency"]), 1e-6)
    ratio = w_f / r_f
    return float(np.clip(math.exp(-abs(math.log(ratio))), 0.0, 1.0))


def _collect_metadata(
    *,
    folders: List[str],
    relative_paths: List[str],
    textures_root: str,
    taxonomy: Dict[str, Any],
    side: str,
    analysis_size: int,
    low_freq_cutoff: int,
) -> List[Dict[str, Any]]:
    textures_root_path = Path(textures_root)
    families_cfg = taxonomy.get("families", {})
    suitability_cfg = taxonomy.get("suitability", {}).get(side, {})

    records: List[Dict[str, Any]] = []
    for idx, folder in enumerate(folders):
        folder_path = textures_root_path / folder
        diffuse_path: Path | None = None
        if idx < len(relative_paths):
            rel = textures_root_path / relative_paths[idx]
            if rel.is_file():
                diffuse_path = rel
        if diffuse_path is None:
            diffuse_path = _find_diffuse(folder_path)
            if diffuse_path is None:
                alt = folder_path / "textures"
                diffuse_path = _find_diffuse(alt)

        raw_name = folder.lower().replace(".blend", "").replace("\\", "/")
        tokenized = _tokenize_name(raw_name.replace("/", "_"))
        family = _infer_family(tokens=tokenized, raw_name=raw_name, families_cfg=families_cfg)
        suitable = _infer_suitability(tokens=tokenized, raw_name=raw_name, rule=suitability_cfg)

        if diffuse_path is not None:
            mean_lab, saturation, dom_freq = _image_stats(
                diffuse_path,
                analysis_size=analysis_size,
                low_freq_cutoff=low_freq_cutoff,
            )
            diffuse_rel = str(diffuse_path.resolve())
        else:
            mean_lab = [128.0, 128.0, 128.0]
            saturation = 0.5
            dom_freq = 1.0
            diffuse_rel = None

        record = {
            "folder": folder,
            "family": family,
            "mean_lab": mean_lab,
            "saturation": float(np.clip(saturation, 0.0, 1.0)),
            "dominant_frequency": float(max(dom_freq, 1e-6)),
            f"suitable_{side}": bool(suitable),
            "diffuse": diffuse_rel,
        }
        records.append(record)

    return records


def build_compatibility_db(
    *,
    wall_texture_db_path: str,
    roof_texture_db_path: str,
    wall_textures_root: str,
    roof_textures_root: str,
    taxonomy_path: str,
    analysis_size: int = 512,
    low_freq_cutoff: int = 3,
    family_weight: float = 0.45,
    color_weight: float = 0.25,
    frequency_weight: float = 0.15,
    image_similarity_weight: float = 0.15,
) -> Dict[str, Any]:
    with open(taxonomy_path, "r", encoding="utf-8") as f:
        taxonomy = yaml.safe_load(f) or {}
    compat_cfg = taxonomy.get("compatibility", {})

    wall_db = _load_torch(wall_texture_db_path)
    roof_db = _load_torch(roof_texture_db_path)

    wall_folders = [str(x) for x in wall_db["folders"]]
    roof_folders = [str(x) for x in roof_db["folders"]]
    wall_rel_paths = [str(x) for x in wall_db.get("relative_paths", [])]
    roof_rel_paths = [str(x) for x in roof_db.get("relative_paths", [])]

    wall_meta = _collect_metadata(
        folders=wall_folders,
        relative_paths=wall_rel_paths,
        textures_root=wall_textures_root,
        taxonomy=taxonomy,
        side="wall",
        analysis_size=analysis_size,
        low_freq_cutoff=low_freq_cutoff,
    )
    roof_meta = _collect_metadata(
        folders=roof_folders,
        relative_paths=roof_rel_paths,
        textures_root=roof_textures_root,
        taxonomy=taxonomy,
        side="roof",
        analysis_size=analysis_size,
        low_freq_cutoff=low_freq_cutoff,
    )

    wall_emb = _normalize_embeddings(torch.as_tensor(wall_db["embeddings"]))
    roof_emb = _normalize_embeddings(torch.as_tensor(roof_db["embeddings"]))
    image_sim = ((wall_emb @ roof_emb.T) + 1.0) / 2.0
    image_sim = image_sim.clamp(0.0, 1.0)

    compat = torch.empty((len(wall_folders), len(roof_folders)), dtype=torch.float32)
    for wi, w_meta in enumerate(wall_meta):
        for ri, r_meta in enumerate(roof_meta):
            family_prior = _family_prior(
                w_meta["family"],
                r_meta["family"],
                compat_cfg,
            )
            color_harmony = _color_harmony(w_meta, r_meta)
            freq_harmony = _frequency_harmony(w_meta, r_meta)
            img_sim = float(image_sim[wi, ri].item())

            score = (
                family_weight * family_prior
                + color_weight * color_harmony
                + frequency_weight * freq_harmony
                + image_similarity_weight * img_sim
            )
            compat[wi, ri] = float(np.clip(score, 0.0, 1.0))

    return {
        "version": 1,
        "taxonomy_path": os.path.abspath(taxonomy_path),
        "wall_folders": wall_folders,
        "roof_folders": roof_folders,
        "compatibility": compat.clamp(0.0, 1.0),
        "wall_metadata": wall_meta,
        "roof_metadata": roof_meta,
        "weights": {
            "family_prior": family_weight,
            "color_harmony": color_weight,
            "frequency_harmony": frequency_weight,
            "image_similarity": image_similarity_weight,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build wall-roof texture compatibility matrix."
    )
    parser.add_argument("--wall_texture_db_path", default="data/wall_textures/texture_db.pt")
    parser.add_argument("--roof_texture_db_path", default="data/roof_textures/texture_db.pt")
    parser.add_argument("--wall_textures_root", default="data/wall_textures/textures")
    parser.add_argument("--roof_textures_root", default="data/roof_textures/textures")
    parser.add_argument("--taxonomy_path", default="configs/texture_taxonomy.yaml")
    parser.add_argument("--output_path", default="data/textures/wall_roof_compat.pt")
    parser.add_argument("--analysis_size", type=int, default=512)
    parser.add_argument("--low_freq_cutoff", type=int, default=3)
    parser.add_argument("--family_weight", type=float, default=0.45)
    parser.add_argument("--color_weight", type=float, default=0.25)
    parser.add_argument("--frequency_weight", type=float, default=0.15)
    parser.add_argument("--image_similarity_weight", type=float, default=0.15)
    args = parser.parse_args()

    db = build_compatibility_db(
        wall_texture_db_path=args.wall_texture_db_path,
        roof_texture_db_path=args.roof_texture_db_path,
        wall_textures_root=args.wall_textures_root,
        roof_textures_root=args.roof_textures_root,
        taxonomy_path=args.taxonomy_path,
        analysis_size=args.analysis_size,
        low_freq_cutoff=args.low_freq_cutoff,
        family_weight=args.family_weight,
        color_weight=args.color_weight,
        frequency_weight=args.frequency_weight,
        image_similarity_weight=args.image_similarity_weight,
    )

    out_path = Path(args.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(db, out_path)
    compat = db["compatibility"]
    print(
        f"Saved compatibility DB: {out_path} "
        f"(shape={tuple(compat.shape)}, min={compat.min().item():.4f}, "
        f"max={compat.max().item():.4f})"
    )


if __name__ == "__main__":
    main()
