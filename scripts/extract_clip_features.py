"""
Extract CLIP image embeddings for diffuse textures.

For each texture folder under a given textures root, finds the diffuse
image (any file matching *diff* or *diffuse*), encodes it with CLIP, and
saves a .pt database compatible with texture_selector.py.

Usage:
    python scripts/extract_clip_features.py

Outputs:
    data/roof_textures/texture_db.pt
    data/wall_textures/texture_db.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import clip
import torch
from PIL import Image
from tqdm import tqdm


CLIP_MODEL = "ViT-L/14"

TEXTURE_SETS = [
    {
        "textures_root": Path("data/roof_textures/textures"),
        "output": Path("data/roof_textures/texture_db.pt"),
    },
    {
        "textures_root": Path("data/wall_textures/textures"),
        "output": Path("data/wall_textures/texture_db.pt"),
    },
]


def find_diffuse(folder: Path) -> Path | None:
    """Return the diffuse image inside *folder*, or None if not found."""
    for f in folder.iterdir():
        name = f.name.lower()
        if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".exr", ".tif", ".tiff"} and (
            "diff" in name or "diffuse" in name
        ):
            return f
    return None


def build_db(
    textures_root: Path,
    output_path: Path,
    model,
    preprocess,
    device: str,
) -> None:
    embeddings = []
    folders = []
    relative_paths = []

    texture_folders = sorted(
        p for p in textures_root.iterdir() if p.is_dir()
    )

    missing = []
    for tex_dir in tqdm(texture_folders, desc=str(textures_root)):
        # Textures live one level deeper: <name>.blend/textures/
        inner = tex_dir / "textures"
        search_dir = inner if inner.is_dir() else tex_dir

        diff_file = find_diffuse(search_dir)
        if diff_file is None:
            missing.append(str(tex_dir))
            continue

        try:
            image = preprocess(Image.open(diff_file).convert("RGB")).unsqueeze(0).to(device)
        except Exception as exc:
            print(f"  [WARN] could not load {diff_file}: {exc}")
            continue

        with torch.no_grad():
            emb = model.encode_image(image)
            emb = emb / emb.norm(dim=-1, keepdim=True)

        embeddings.append(emb.cpu().float())
        folders.append(str(search_dir.relative_to(textures_root)))
        relative_paths.append(str(diff_file.relative_to(textures_root)))

    if missing:
        print(f"\n[INFO] No diffuse file found in {len(missing)} folder(s):")
        for m in missing:
            print(f"  {m}")

    db = {
        "embeddings": torch.cat(embeddings, dim=0),  # (N, D)
        "folders": folders,
        "relative_paths": relative_paths,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(db, output_path)
    print(f"\nSaved {len(folders)} embeddings -> {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract CLIP features for texture databases.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model", default=CLIP_MODEL)
    args = parser.parse_args()

    print(f"Loading CLIP {args.model} on {args.device} ...")
    model, preprocess = clip.load(args.model, device=args.device)
    model.eval()

    for cfg in TEXTURE_SETS:
        build_db(
            textures_root=cfg["textures_root"],
            output_path=cfg["output"],
            model=model,
            preprocess=preprocess,
            device=args.device,
        )


if __name__ == "__main__":
    main()
