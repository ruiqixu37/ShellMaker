import argparse
import glob
import math
import os
import shutil
import subprocess


def build_ffmpeg_command(
    inputs: list[str],
    output_path: str,
    size: int,
    cols: int | None = None,
    shortest: bool = True,
) -> list[str]:
    if len(inputs) == 0:
        raise ValueError("No input videos found")

    n = len(inputs)

    # Auto grid: near-square
    if cols is None:
        cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)

    # Scale each input to tile size
    filters = []
    for idx in range(n):
        # ensure timestamps align; scale to fixed tile size
        filters.append(f"[{idx}:v]setpts=PTS-STARTPTS,scale={size}:{size}[v{idx}]")

    # Layout string for xstack: "x_y|x_y|..."
    # Each tile placed at ( (idx%cols)*size , (idx//cols)*size )
    layout_parts = []
    for idx in range(n):
        x = (idx % cols) * size
        y = (idx // cols) * size
        layout_parts.append(f"{x}_{y}")
    layout = "|".join(layout_parts)

    # xstack composes N inputs into one canvas (size determined by max extents)
    # pad afterwards to ensure fixed W×H even if last row incomplete
    shortest_flag = "shortest=1" if shortest else "shortest=0"
    filters.append(
        f"{''.join([f'[v{idx}]' for idx in range(n)])}"
        f"xstack=inputs={n}:layout={layout}:{shortest_flag}[stacked]"
    )
    out_w = cols * size
    out_h = rows * size
    filters.append(f"[stacked]pad={out_w}:{out_h}:0:0:black[outv]")

    filter_complex = ";".join(filters)

    cmd = ["ffmpeg", "-y"]
    for path in inputs:
        cmd.extend(["-i", path])

    cmd.extend([
        "-filter_complex", filter_complex,
        "-map", "[outv]",
        "-c:v", "libx264",
        "-crf", "18",
        "-preset", "medium",
        "-pix_fmt", "yuv420p",
        output_path,
    ])
    return cmd


def concat_videos_side_by_side(video1_path: str, video2_path: str, output_path: str) -> None:
    """Concatenate two videos horizontally (side-by-side) using OpenCV."""
    import cv2
    import numpy as np

    cap1 = cv2.VideoCapture(video1_path)
    cap2 = cv2.VideoCapture(video2_path)

    w = int(cap1.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap1.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap1.get(cv2.CAP_PROP_FPS)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w * 2, h))

    while True:
        ret1, frame1 = cap1.read()
        ret2, frame2 = cap2.read()
        if not ret1 or not ret2:
            break
        out.write(np.hstack([frame1, frame2]))

    cap1.release()
    cap2.release()
    out.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Concatenate MP4s into an auto grid")
    parser.add_argument("--input-dir", default="results", help="Directory containing .mp4 files (searched recursively)")
    parser.add_argument("--output", default="results/combined_grid.mp4", help="Output mp4 path")
    parser.add_argument("--size", type=int, default=512, help="Size (px) for each tile")
    parser.add_argument("--cols", type=int, default=None, help="Number of columns (default: auto ~sqrt(N))")
    parser.add_argument("--longest", action="store_true", help="Make output run as long as the longest input (default: shortest)")
    args = parser.parse_args()

    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found in PATH")

    input_dir = os.path.abspath(args.input_dir)
    inputs = sorted(glob.glob(os.path.join(input_dir, "**", "*.mp4"), recursive=True))

    cmd = build_ffmpeg_command(
        inputs=inputs,
        output_path=os.path.abspath(args.output),
        size=args.size,
        cols=args.cols,
        shortest=(not args.longest),
    )
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
