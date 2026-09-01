import argparse
import os
from pathlib import Path

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import cv2
import imageio
from google import genai
from PIL import Image
import torch

from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.renderers import EnvMap
from trellis2.utils import render_utils
import o_voxel


def generate_image(prompt: str, image_out: Path, image_model: str) -> Path:
    client = genai.Client()
    response = client.models.generate_content(
        model=image_model,
        contents=[prompt],
    )

    for part in response.parts:
        if part.inline_data is not None:
            image = part.as_image()
            image.save(image_out)
            return image_out
        if part.text is not None:
            print(part.text)

    raise RuntimeError("No image content was returned by the image model.")


def build_3d_outputs(
    image_path: Path,
    hdri_path: Path,
    video_out: Path,
    glb_out: Path,
    trellis_model: str,
    simplify_faces: int,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for TRELLIS.2 inference.")

    hdri = cv2.imread(str(hdri_path), cv2.IMREAD_UNCHANGED)
    if hdri is None:
        raise FileNotFoundError(f"HDRI not found or unreadable: {hdri_path}")

    envmap = EnvMap(
        torch.tensor(
            cv2.cvtColor(hdri, cv2.COLOR_BGR2RGB),
            dtype=torch.float32,
            device="cuda",
        )
    )

    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(trellis_model)
    pipeline.cuda()

    image = Image.open(image_path)
    mesh = pipeline.run(image)[0]
    mesh.simplify(simplify_faces)  # Keep under nvdiffrast triangle limit.

    video = render_utils.make_pbr_vis_frames(render_utils.render_video(mesh, envmap=envmap))
    imageio.mimsave(video_out, video, fps=15)

    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices,
        faces=mesh.faces,
        attr_volume=mesh.attrs,
        coords=mesh.coords,
        attr_layout=mesh.layout,
        voxel_size=mesh.voxel_size,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=1_000_000,
        texture_size=4096,
        remesh=True,
        remesh_band=1,
        remesh_project=0,
        verbose=True,
    )
    glb.export(glb_out, extension_webp=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Text-to-3D pipeline: prompt -> generated image -> TRELLIS.2 mesh/video/GLB",
    )
    parser.add_argument(
        "--prompt",
        required=True,
        help="Text prompt used to generate the conditioning image.",
    )
    parser.add_argument(
        "--image-model",
        default="gemini-2.5-flash-image",
        help="Google GenAI image model name.",
    )
    parser.add_argument(
        "--trellis-model",
        default="microsoft/TRELLIS.2-4B",
        help="Hugging Face model id for TRELLIS.2 image-to-3D pipeline.",
    )
    parser.add_argument(
        "--image-out",
        default="generated_image.png",
        help="Path to save generated image.",
    )
    parser.add_argument(
        "--video-out",
        default="sample.mp4",
        help="Path to save rendered turntable video.",
    )
    parser.add_argument(
        "--glb-out",
        default="sample.glb",
        help="Path to save exported GLB mesh.",
    )
    parser.add_argument(
        "--hdri",
        default="assets/hdri/forest.exr",
        help="Path to HDRI map used for rendering.",
    )
    parser.add_argument(
        "--simplify-faces",
        type=int,
        default=16_777_216,
        help="Triangle cap for mesh simplification.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    image_out = Path(args.image_out).expanduser().resolve()
    video_out = Path(args.video_out).expanduser().resolve()
    glb_out = Path(args.glb_out).expanduser().resolve()
    hdri_path = Path(args.hdri).expanduser().resolve()

    image_out.parent.mkdir(parents=True, exist_ok=True)
    video_out.parent.mkdir(parents=True, exist_ok=True)
    glb_out.parent.mkdir(parents=True, exist_ok=True)

    print("Step 1/2: generating conditioning image...")
    generate_image(args.prompt, image_out=image_out, image_model=args.image_model)
    print(f"Generated image: {image_out}")

    print("Step 2/2: running TRELLIS.2 image-to-3D...")
    build_3d_outputs(
        image_path=image_out,
        hdri_path=hdri_path,
        video_out=video_out,
        glb_out=glb_out,
        trellis_model=args.trellis_model,
        simplify_faces=args.simplify_faces,
    )
    print(f"Rendered video: {video_out}")
    print(f"Exported GLB: {glb_out}")


if __name__ == "__main__":
    main()
