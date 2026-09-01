"""
Compute per-texture UV scale factors via FFT dominant frequency analysis.

For each wall texture, loads the diffuse image, computes its 2D FFT radial
power spectrum, finds the dominant spatial frequency, and derives a relative
scale factor.  Textures with coarse features (low dominant frequency) get
higher scale factors (more tiling), while fine-grained textures get lower
scale factors.

Usage:
    python scripts/compute_texture_scales.py

Outputs:
    data/wall_textures/wall_uv_scales.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

# ── Configuration ────────────────────────────────────────────────────

TEXTURE_SETS = [
    {
        "textures_root": Path("data/wall_textures/textures"),
        "output": Path("data/wall_textures/wall_uv_scales.json"),
    },
    {
        "textures_root": Path("data/roof_textures/textures"),
        "output": Path("data/roof_textures/roof_uv_scales.json"),
    },
]

# Resize textures to this before FFT (speed vs accuracy trade-off).
ANALYSIS_SIZE = 512

# Ignore the lowest N frequency bins (DC + very low freq) when finding peak.
LOW_FREQ_CUTOFF = 3


def find_diffuse(folder: Path) -> Path | None:
    """Return the diffuse image inside *folder*, or None if not found."""
    for f in folder.iterdir():
        name = f.name.lower()
        if f.suffix.lower() in {".jpg", ".jpeg", ".png"} and (
            "diff" in name or "diffuse" in name
        ):
            return f
    return None


def dominant_frequency(image_path: Path) -> float:
    """Compute the characteristic spatial frequency of a texture image.

    Uses the power-weighted mean of the radial power spectrum to get a
    continuous (non-integer) frequency value that discriminates well
    between textures with different feature scales.
    """
    img = Image.open(image_path).convert("L").resize(
        (ANALYSIS_SIZE, ANALYSIS_SIZE), Image.LANCZOS,
    )
    arr = np.asarray(img, dtype=np.float64)
    # Subtract mean to remove DC component.
    arr -= arr.mean()

    # 2D FFT → power spectrum.
    fft = np.fft.fft2(arr)
    fft_shifted = np.fft.fftshift(fft)
    power = np.abs(fft_shifted) ** 2

    # Radial average of power spectrum.
    cy, cx = ANALYSIS_SIZE // 2, ANALYSIS_SIZE // 2
    y, x = np.ogrid[:ANALYSIS_SIZE, :ANALYSIS_SIZE]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(int)
    max_r = min(cx, cy)

    radial_power = np.zeros(max_r)
    for ri in range(max_r):
        mask = r == ri
        if mask.any():
            radial_power[ri] = power[mask].mean()

    # Power-weighted mean frequency (excluding DC and very low freqs).
    freqs = np.arange(max_r, dtype=np.float64)
    weights = radial_power[LOW_FREQ_CUTOFF:]
    freq_range = freqs[LOW_FREQ_CUTOFF:]
    total_weight = weights.sum()
    if total_weight == 0:
        return 1.0
    weighted_mean = (freq_range * weights).sum() / total_weight
    return float(weighted_mean)


def process_texture_set(textures_root: Path, output_path: Path) -> None:
    """Analyse all textures under *textures_root* and write scale JSON."""
    if not textures_root.is_dir():
        print(f"Skipping {textures_root} (not found)")
        return

    # Collect all texture folders that have a diffuse map.
    entries: list[tuple[str, Path]] = []
    for blend_dir in sorted(textures_root.iterdir()):
        if not blend_dir.is_dir():
            continue
        tex_subdir = blend_dir / "textures"
        search_dir = tex_subdir if tex_subdir.is_dir() else blend_dir
        diffuse = find_diffuse(search_dir)
        if diffuse is not None:
            entries.append((blend_dir.name, diffuse))

    if not entries:
        print(f"No textures found in {textures_root}")
        return

    print(f"Analysing {len(entries)} textures in {textures_root} …")

    # Compute dominant frequency for each texture.
    freqs: dict[str, float] = {}
    for folder_name, diffuse_path in tqdm(entries, desc="FFT analysis"):
        try:
            freqs[folder_name] = dominant_frequency(diffuse_path)
        except Exception as e:
            print(f"  Warning: failed on {folder_name}: {e}")
            freqs[folder_name] = 0.0

    # Compute median frequency as reference.
    valid_freqs = [f for f in freqs.values() if f > 0]
    if not valid_freqs:
        print("No valid frequencies computed.")
        return
    median_freq = float(np.median(valid_freqs))
    print(f"Median dominant frequency: {median_freq:.1f} cycles/image")

    # Scale factor: coarse textures (low freq) → higher scale (more tiling).
    # auto_scale = median_freq / dominant_freq
    scales: dict[str, float] = {}
    for folder_name, freq in freqs.items():
        if freq > 0:
            scales[folder_name] = round(median_freq / freq, 3)
        else:
            scales[folder_name] = 1.0

    # Sort by scale factor for readability.
    scales = dict(sorted(scales.items(), key=lambda kv: kv[1]))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(scales, f, indent=2)
    print(f"Wrote {len(scales)} entries to {output_path}")

    # Print summary statistics.
    vals = list(scales.values())
    print(f"  min={min(vals):.3f}  median={np.median(vals):.3f}  max={max(vals):.3f}")


def main() -> None:
    for tset in TEXTURE_SETS:
        process_texture_set(tset["textures_root"], tset["output"])


if __name__ == "__main__":
    main()
