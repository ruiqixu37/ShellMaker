#!/bin/bash
# Set up a conda environment with all dependencies for ShellMaker_Proced.
#
# Usage:
#   bash setup_env.sh [env_name]        # default env name: shellmaker
#
# Prerequisites:
#   - Linux with an NVIDIA GPU (>= 16 GB VRAM recommended)
#   - CUDA Toolkit 12.x installed and CUDA_HOME set (needed to compile
#     the TRELLIS.2 extensions: nvdiffrast, nvdiffrec, CuMesh, FlexGEMM,
#     o-voxel)
#   - conda (miniconda is fine)
#   - Repo cloned with submodules: git clone --recursive <repo-url>
set -euo pipefail

ENV_NAME="${1:-shellmaker}"
REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$(mktemp -d /tmp/shellmaker_ext.XXXXXX)"
trap 'rm -rf "$BUILD_DIR"' EXIT

echo "=== [0/7] Initializing submodules (TRELLIS.2 + nested Eigen) ==="
git -C "$REPO_ROOT" submodule update --init --recursive

echo "=== [1/7] Creating conda env '$ENV_NAME' (python 3.10) ==="
conda create -y -n "$ENV_NAME" python=3.10

PIP=(conda run --no-capture-output -n "$ENV_NAME" pip)

echo "=== [2/7] Installing PyTorch 2.6.0 + CUDA 12.4 ==="
"${PIP[@]}" install torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu124

echo "=== [3/7] Installing TRELLIS.2 python dependencies ==="
# transformers is pinned: 5.x changed the DINOv3 module layout that
# TRELLIS.2's image feature extractor relies on (model.layer).
"${PIP[@]}" install \
    pillow imageio imageio-ffmpeg tqdm easydict opencv-python-headless \
    ninja trimesh "transformers==4.57.3" tensorboard pandas lpips zstandard \
    kornia timm psutil packaging
"${PIP[@]}" install \
    "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8"

echo "=== [4/7] Installing flash-attention (prebuilt wheel) ==="
"${PIP[@]}" install flash-attn==2.7.4.post1 --no-build-isolation

echo "=== [5/7] Building TRELLIS.2 CUDA extensions (this takes a while) ==="
git clone -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git "$BUILD_DIR/nvdiffrast"
"${PIP[@]}" install "$BUILD_DIR/nvdiffrast" --no-build-isolation

git clone -b renderutils https://github.com/JeffreyXiang/nvdiffrec.git "$BUILD_DIR/nvdiffrec"
"${PIP[@]}" install "$BUILD_DIR/nvdiffrec" --no-build-isolation

git clone --recursive https://github.com/JeffreyXiang/CuMesh.git "$BUILD_DIR/CuMesh"
"${PIP[@]}" install "$BUILD_DIR/CuMesh" --no-build-isolation

git clone --recursive https://github.com/JeffreyXiang/FlexGEMM.git "$BUILD_DIR/FlexGEMM"
"${PIP[@]}" install "$BUILD_DIR/FlexGEMM" --no-build-isolation

"${PIP[@]}" install "$REPO_ROOT/third_party/trellis2/o-voxel" --no-build-isolation

echo "=== [6/7] Installing ShellMaker dependencies ==="
"${PIP[@]}" install \
    numpy scipy scikit-image shapely ladybug-geometry-polyskel \
    matplotlib pyyaml manifold3d google-genai \
    ftfy regex
"${PIP[@]}" install "git+https://github.com/openai/CLIP.git"
# Editable install of the shellmaker package itself (src/ layout).
"${PIP[@]}" install -e "$REPO_ROOT" --no-deps

echo "=== [7/7] Verifying installation ==="
conda run --no-capture-output -n "$ENV_NAME" python - <<'EOF'
import importlib
mods = [
    "torch", "torchvision", "flash_attn", "nvdiffrast.torch", "o_voxel",
    "cumesh", "flex_gemm", "trimesh", "shapely", "skimage", "scipy",
    "ladybug_geometry_polyskel", "clip", "google.genai",
    "yaml", "cv2", "PIL", "matplotlib", "manifold3d", "utils3d",
]
failed = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception as e:
        failed.append((m, repr(e)))
if failed:
    for m, e in failed:
        print(f"FAILED: {m}: {e}")
    raise SystemExit(1)
import torch
print(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}")
print("All imports OK.")
EOF

echo ""
echo "Done. Activate with:  conda activate $ENV_NAME"
