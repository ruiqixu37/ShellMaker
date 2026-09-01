# ShellMaker

Official implementation of **ShellMaker: Language-Guided Exterior Completion under Structural Constraints (ECCV 2026)**.


## Installation

**Prerequisites**

- Linux with an NVIDIA GPU. 24 GB VRAM (e.g. RTX 4090, tested) for the
  default TRELLIS.2 settings; 16 GB cards work with
  `--trellis2_pipeline_type 512` (see *GPU memory* below)
- CUDA Toolkit 12.x with `CUDA_HOME` set (needed to compile the TRELLIS.2
  extensions)
- [conda](https://docs.anaconda.com/miniconda/) (miniconda is fine)

**Steps**

```bash
# Clone with submodules (TRELLIS, TRELLIS.2, and TRELLIS.2's bundled Eigen)
git clone --recursive <repo-url> ShellMaker
cd ShellMaker

# Create the conda environment (default name: shellmaker).
# This installs PyTorch 2.6 + cu124, the TRELLIS.2 CUDA extensions
# (flash-attn, nvdiffrast, nvdiffrec, CuMesh, FlexGEMM, o-voxel), and all
# python dependencies, then verifies every import.
bash setup_env.sh

conda activate shellmaker
```

If you cloned without `--recursive`, run
`git submodule update --init --recursive` first (the setup script also does
this). Building the CUDA extensions takes a while — expect 20–40 minutes
depending on your machine.

**API keys** (only needed for full generation, not for the offline modes below):

```bash
export GEMINI_API_KEY=<your-key>   # Google Gemini — reference-image generation (trellis2 backend)
export OPENAI_API_KEY=<your-key>   # optional: LLM prompt refinement (falls back to templates)
```

## Data setup (textures)

Texture data is not bundled with this repository. The texture library is
built from freely available PBR texture packs, and the two collections we use
can be downloaded directly:

| Collection | Download | Extract to | Size |
| --- | --- | --- | --- |
| Wall textures (298 packs) | [Google Drive](https://drive.google.com/file/d/1n5WLNoLxRktXBumM2Kuu_W0eJbO8InE4/view?usp=sharing) | `data/wall_textures/` | ~21 GB |
| Roof textures (73 packs) | [Google Drive](https://drive.google.com/file/d/1Sw9DsyFzikFjnqsEfLmAnFsS5u3rHAso/view?usp=drive_link) | `data/roof_textures/` | ~3.8 GB |

Both archives are sourced from [Poly Haven](https://polyhaven.com/textures)
and [CC0 Textures](https://cc0-textures.com/), and are redistributed under
those sites' licenses — both release their assets under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (public domain,
no attribution required).

To build the library yourself instead, follow the same on-disk layout:

- **Wall textures**: Poly Haven 4K packs — place each pack under
  `data/wall_textures/textures/<name>_4k.blend/textures/` (the standard Poly
  Haven blend download layout, containing `*_diff_4k.jpg`, `*_nor_gl_4k.exr`,
  `*_rough_4k.jpg`, …).
- **Roof textures**: Poly Haven and/or CC0 Textures packs under
  `data/roof_textures/textures/<name>/`.

Then precompute the CLIP databases used for selection:

```bash
python scripts/extract_clip_features.py       # → data/{wall,roof}_textures/texture_db.pt
python scripts/compute_texture_scales.py      # → data/wall_textures/wall_uv_scales.json
python scripts/build_texture_compat_db.py     # → data/textures/wall_roof_compat.pt
```

All texture selection degrades gracefully: without these databases the
pipeline falls back to flat colors (`--flat_color`) or explicit texture
directories (`--wall_texture_dir` / `--roof_texture_dir`).

## Usage

ShellMaker has two input modes: a floor-plan PNG (`--input`) or a
[Holodeck](https://github.com/allenai/Holodeck) scene JSON
(`--holodeck_json`). Every run writes an `output.json` scene description;
`--output_glb` additionally assembles it into a single GLB.

### Quick start (no GPU, no API keys)

Generate an exterior shell with a roof from a floor-plan PNG (white pixels =
occupied):

```bash
python main.py \
    --input examples/floor_plan_l_shaped.png \
    --shell_only --flat_color \
    --roof_type hip --roof_mode subdivided \
    --output results/quickstart/output.json \
    --output_glb results/quickstart/scene.glb
```

### Full generation from a floor plan

```bash
python main.py \
    --input examples/floor_plan_l_shaped.png \
    --style "A bakery with wooden walls and clay roof" \
    --backend trellis2 --use_pretrained \
    --config configs/base.yaml \
    --output results/bakery/output.json \
    --output_glb results/bakery/scene.glb \
    --render_video
```

`--dry_run` builds the scaffold and prints all LLM-refined part prompts
without running any 3D generation. `--seed` fixes layout, texture sampling,
and roof variation; note that Gemini image generation does not accept a
seed, so freshly generated door/window meshes can still differ between
runs (cached or recycled parts are deterministic).

### Holodeck mode

Replace the door/window placeholders of a Holodeck scene with generated
assets, add exterior textures and a roof, and keep the interior furniture:

```bash
python main.py \
    --holodeck_json data/holodeck/bakery/a_bakery.json \
    --holodeck_glb data/holodeck/bakery/a_bakery.glb \
    --holodeck_roof \
    --style "A bakery with wooden walls and clay roof" \
    --backend trellis2 --use_pretrained \
    --output results/bakery/output.json \
    --output_glb results/bakery/scene.glb
```

Useful flags: `--exterior_only` (drop furniture/interior),
`--shell_only` (massing + roof only).

> **Note — no Holodeck examples are bundled.** Holodeck scenes embed 3D
> assets from Objaverse and AI2-THOR whose licenses vary per asset, so we
> do not redistribute example scenes. Generate your own with
> [Holodeck](https://github.com/allenai/Holodeck) and point
> `--holodeck_json` / `--holodeck_glb` at the resulting files (the paths
> above are placeholders).

### GPU memory (CUDA OOM with trellis2)

TRELLIS.2's default decode pipeline (`1024_cascade`) peaks near 24 GB of
VRAM on complex parts, so ornate prompts can OOM inside mesh decoding —
`--mesh_simplify_faces` does **not** help, because it applies after
decoding. In order of effectiveness:

1. `--trellis2_pipeline_type 512` — decode at lower resolution.
   Substantially lower peak memory at some cost in part detail; the
   reliable choice on 16 GB cards.
2. `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` — lets
   PyTorch return cached VRAM to the CUDA extensions doing the decoding.
3. `--backend trellis` (TRELLIS v1 text-to-3D) — a much lighter
   alternative that skips Gemini entirely, at lower mesh quality. Note it
   requires TRELLIS v1's own dependencies (`open3d`, `kaolin`, `spconv`,
   `diff-gaussian-rasterization`, `xatlas`, `pymeshfix`, `python-igraph`,
   `pyvista`, `plyfile`), which `setup_env.sh` does not install.

### Configuration

All CLI options can be given in a YAML config (`--config configs/base.yaml`);
CLI flags override config values. See `configs/base.yaml` for the annotated
full set of options.

### Standalone converters and utilities

```bash
python -m shellmaker.loaders.holodeck --input scene.json --output scaffold.json

# Re-assemble a GLB from an existing output.json
python visualization_utils/assemble_scene.py -i results/bakery/output.json

# Render a turntable video of any mesh
python visualization_utils/produce_video.py -i results/bakery/scene.glb

# Minimal TRELLIS.2 sanity check (prompt → image → mesh)
python scripts/text_to_3d_demo.py --prompt "a wooden door"
```

## Repository layout

```
main.py                    CLI entry point (all input modes)
setup_env.sh               conda environment setup (validated from scratch)
configs/                   YAML configs + texture taxonomy
src/shellmaker/            the shellmaker package
  loaders/                 Holodeck → scaffold parser
  scaffold/  kit_spec/     occupancy grid → walls; text → kit spec
  parts_generator/         TRELLIS / TRELLIS.2 clients + LLM prompt bundles
  layout/  cutting/        opening layout and wall cutting
  roof/                    roof generation (skeleton, subdivision, ornaments)
  utils/                   geometry, texture selection, materials, LLM client
visualization_utils/       GLB scene assembly + turntable rendering
scripts/                   texture-DB build tools + TRELLIS.2 demo
third_party/               TRELLIS and TRELLIS.2 submodules
```

## License

See [LICENSE](LICENSE).

The texture collections linked above are not covered by that license: they
come from [Poly Haven](https://polyhaven.com/license) and
[CC0 Textures](https://cc0-textures.com/), both of which release their assets
under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
