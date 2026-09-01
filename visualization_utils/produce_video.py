import argparse
import nvdiffrast.torch as dr
import torch
import os
import numpy as np
import trimesh
import torch.nn.functional as F
import cv2
from cam_utils import orbit_camera, OrbitCamera
from tqdm import tqdm

def render(glctx, pose, proj, meshes, resolution, enable_mip, max_mip_level):
    renders = []
    global_depth_min, global_depth_max = np.inf, -np.inf
    
     # Convert pose and projection matrices to torch tensors
    pose = torch.from_numpy(pose.astype(np.float32)).cuda()
    proj = torch.from_numpy(proj.astype(np.float32)).cuda()
    
    # get global min depth and max depth
    for entry in meshes:
        pos = entry[0]
        v_cam = torch.matmul(
            torch.functional.F.pad(pos, (0, 1), "constant", 1.0),
            torch.inverse(pose).T,
        ).float().unsqueeze(0)
        depth = -1 / (v_cam[..., [2]] + 1e-20)
        global_depth_min = min(global_depth_min, torch.min(depth).item())
        global_depth_max = max(global_depth_max, torch.max(depth).item())

    for entry in meshes:
        pos, pos_idx = entry[0], entry[1]
        uv  = entry[2]              # None for vertex-colour meshes
        tex = entry[3]              # None for vertex-colour meshes
        vc  = entry[4] if len(entry) > 4 else None  # per-vertex (N,3) float
        uv_idx = pos_idx
        v_cam_component = torch.matmul(F.pad(pos, pad=(0, 1), mode='constant', value=1.0), torch.inverse(pose).T).float().unsqueeze(0)
        v_clip_component = v_cam_component @ proj.T
        rast_out, rast_out_db = dr.rasterize(glctx, v_clip_component, pos_idx, resolution=[resolution, resolution])
        if vc is not None:
            # Vertex-colour path: barycentric interpolation of per-vertex
            # colours gives correct Gouraud shading without a texture.
            color, _ = dr.interpolate(vc[None, ...], rast_out, pos_idx)
        elif enable_mip:
            texc, texd = dr.interpolate(uv[None, ...], rast_out, uv_idx, rast_db=rast_out_db, diff_attrs='all')
            color = dr.texture(tex[None, ...], texc, texd, filter_mode='linear-mipmap-linear', max_mip_level=max_mip_level)
        else:
            texc, _ = dr.interpolate(uv[None, ...], rast_out, uv_idx)
            color = dr.texture(tex[None, ...], texc, filter_mode='linear')
        color = color * torch.clamp(rast_out[..., -1:], 0, 1) # Mask out background.
        
        disp = -1 / (v_cam_component[..., [2]] + 1e-20)
        disp = (disp - global_depth_min) / (global_depth_max - global_depth_min + 1e-20)
        depth, _ = dr.interpolate(disp, rast_out, pos_idx)
        depth = depth.clamp(0, 1).squeeze(0)
        
        renders.append((color, depth))
    
    # Combine the renders by comparing the depth
    color = torch.ones(1, resolution, resolution, 3, dtype=torch.float32, device="cuda")
    depth = torch.full((1, resolution, resolution, 1), -float('inf'), dtype=torch.float32, device="cuda")

    for c, d in renders:
        mask = (d != 0) & (d > depth)
        color_mask = torch.cat([mask, mask, mask], axis=-1)
        color = torch.where(color_mask, c, color)
        depth = torch.where(mask, d, depth) 

    return color

def _load_whole_mesh(mesh_path: str) -> trimesh.Trimesh:
    """Load a whole mesh with trimesh, flattening scenes if needed."""
    mesh = trimesh.load(mesh_path, process=False)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    return mesh

def _read_mtl_texture(obj_path: str) -> str | None:
    """Read the first map_Kd texture from an OBJ's MTL file, if present."""
    if not os.path.exists(obj_path):
        return None
    mtl_path = None
    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("mtllib "):
                mtl_name = line.split(" ", 1)[1].strip()
                mtl_path = os.path.join(os.path.dirname(obj_path), mtl_name)
                break
    if not mtl_path or not os.path.exists(mtl_path):
        return None

    with open(mtl_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("map_Kd "):
                tex_name = line.split(" ", 1)[1].strip()
                tex_path = os.path.join(os.path.dirname(mtl_path), tex_name)
                return tex_path if os.path.exists(tex_path) else None
    return None

def _read_mtl_colors(mtl_path: str) -> dict[str, tuple[float, float, float]]:
    """Parse an MTL file and return {material_name: (r, g, b)} for Kd values."""
    colors = {}
    current = None
    with open(mtl_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("newmtl "):
                current = line.split(" ", 1)[1].strip()
            elif line.startswith("Kd ") and current:
                parts = line.split()
                colors[current] = (float(parts[1]), float(parts[2]), float(parts[3]))
    return colors

def _load_obj_by_material(obj_path: str):
    """Parse OBJ and return per-material mesh groups.

    Returns:
        mtl_path: path to the MTL file (or None)
        vertices: np.ndarray of shape (N, 3)
        groups: list of (material_name, list-of-triangle-index-triples)
    """
    vertices = []
    groups = []
    current_material = "default"
    current_faces = []
    mtl_name = None

    with open(obj_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("mtllib "):
                mtl_name = line.split(" ", 1)[1].strip()
            elif line.startswith("v "):
                parts = line.split()
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("usemtl "):
                if current_faces:
                    groups.append((current_material, current_faces))
                current_material = line.split(" ", 1)[1].strip()
                current_faces = []
            elif line.startswith("f "):
                parts = line.split()[1:]
                indices = [int(p.split("/")[0]) - 1 for p in parts]
                # Triangulate polygons
                for i in range(1, len(indices) - 1):
                    current_faces.append([indices[0], indices[i], indices[i + 1]])

    if current_faces:
        groups.append((current_material, current_faces))

    vertices = np.array(vertices, dtype=np.float32)
    mtl_path = os.path.join(os.path.dirname(obj_path), mtl_name) if mtl_name else None
    return mtl_path, vertices, groups

def _normalize_vertices(verts: np.ndarray, z_up: bool = True) -> np.ndarray:
    """Center at origin and scale so the mesh fits in a unit sphere.

    If *z_up* is True the coordinate system is converted from Z-up to
    Y-up (OpenGL convention): (x, y, z) -> (x, z, -y).
    """
    if z_up:
        # Swap Y and Z, negate new Z to keep right-handed
        verts = verts[:, [0, 2, 1]].copy()
        verts[:, 2] = -verts[:, 2]
    center = (verts.max(axis=0) + verts.min(axis=0)) / 2.0
    verts = verts - center
    scale = np.linalg.norm(verts, axis=1).max()
    if scale > 0:
        verts = verts / scale
    return verts

def _load_glb_meshes(glb_path: str):
    """Load a GLB/glTF file and return a list of (v, f, uv, tex) tuples."""
    loaded = trimesh.load(glb_path, process=False)

    if isinstance(loaded, trimesh.Trimesh):
        sub_meshes = [loaded]
    elif isinstance(loaded, trimesh.Scene):
        sub_meshes = list(loaded.dump())
    else:
        raise RuntimeError(f"Unexpected type from trimesh.load: {type(loaded)}")

    sub_meshes = [m for m in sub_meshes if hasattr(m, 'faces') and len(m.faces) > 0]
    if not sub_meshes:
        raise RuntimeError(f"No geometry found in: {glb_path}")

    # Global normalization (glTF uses Y-up already, no axis swap needed)
    all_verts = np.concatenate(
        [np.array(m.vertices, dtype=np.float32) for m in sub_meshes]
    )
    center = (all_verts.max(axis=0) + all_verts.min(axis=0)) / 2.0
    scale = np.linalg.norm(all_verts - center, axis=1).max()
    if scale == 0:
        scale = 1.0

    meshes = []
    for mesh in sub_meshes:
        verts = (np.array(mesh.vertices, dtype=np.float32) - center) / scale
        v = torch.tensor(verts, dtype=torch.float32).cuda()
        f = torch.tensor(np.array(mesh.faces, dtype=np.int32), dtype=torch.int32).cuda()

        # Try to extract a UV-mapped texture image
        added = False
        if (
            hasattr(mesh.visual, 'uv')
            and mesh.visual.uv is not None
            and hasattr(mesh.visual, 'material')
        ):
            mat = mesh.visual.material
            tex_img = None
            for attr in ('image', 'baseColorTexture'):
                img = getattr(mat, attr, None)
                if img is not None:
                    tex_img = np.array(img.convert('RGB'), dtype=np.float32) / 255.0
                    break
            if tex_img is not None:
                tex = torch.from_numpy(tex_img).cuda()
                uv = torch.tensor(
                    np.array(mesh.visual.uv, dtype=np.float32),
                    dtype=torch.float32,
                ).cuda()
                uv[:, 1] = 1 - uv[:, 1]  # flip V for OpenGL
                meshes.append((v, f, uv, tex))
                added = True

        # Per-vertex colour path: pass colours as a per-vertex attribute for
        # direct barycentric interpolation via dr.interpolate (Gouraud shading).
        # This avoids texture-sampling artifacts and GPU texture size limits.
        if not added and (
            hasattr(mesh.visual, 'vertex_colors')
            and mesh.visual.vertex_colors is not None
            and len(mesh.visual.vertex_colors) == len(verts)
        ):
            vc = np.array(mesh.visual.vertex_colors[:, :3], dtype=np.float32) / 255.0
            vc_t = torch.tensor(vc, dtype=torch.float32).cuda()
            meshes.append((v, f, None, None, vc_t))
            added = True

        if not added:
            # Last-resort solid colour from material base colour or grey default.
            rgb = (0.7, 0.7, 0.7)
            if hasattr(mesh.visual, 'material'):
                mat = mesh.visual.material
                for attr in ('main_color', 'baseColorFactor'):
                    val = getattr(mat, attr, None)
                    if val is not None:
                        c = np.array(val[:3], dtype=np.float32)
                        if c.max() > 1.0:
                            c = c / 255.0
                        rgb = tuple(c)
                        break

            tex_1x1 = torch.tensor(
                [[[rgb[0], rgb[1], rgb[2]]]], dtype=torch.float32
            ).cuda()
            dummy_uv = torch.full(
                (len(verts), 2), 0.5, dtype=torch.float32
            ).cuda()
            meshes.append((v, f, dummy_uv, tex_1x1))

    return meshes

def render_turntable_video(input_path: str, output_path: str) -> None:
    """Render a 360° turntable video of a mesh and save it as an MP4.

    Args:
        input_path: Path to the input mesh (.obj, .glb, or .gltf).
        output_path: Path for the output MP4 file.
    """
    # camera settings
    h = 512
    w = 512
    radius = 2.5
    fovy = 50
    cam = OrbitCamera(w, h, r=radius, fovy=fovy)
    glctx = dr.RasterizeCudaContext()
    rot_angle = 0  # start with 0 azimuth angle

    renderings = []

    # read mesh and texture
    meshes = []
    ext = os.path.splitext(input_path)[1].lower()

    if ext in ('.glb', '.gltf'):
        meshes = _load_glb_meshes(input_path)
    elif ext == '.obj':
        # Try to find a texture image (PNG beside OBJ, or map_Kd in MTL)
        tex_img = None
        png_path = input_path.replace('.obj', '.png')
        if os.path.exists(png_path):
            tex_img = cv2.imread(png_path)
        if tex_img is None:
            mtl_tex = _read_mtl_texture(input_path)
            if mtl_tex:
                tex_img = cv2.imread(mtl_tex)

        if tex_img is not None:
            # ---- Textured mesh path (has image texture + UVs) ----
            mesh = _load_whole_mesh(input_path)
            tex_img = cv2.cvtColor(tex_img, cv2.COLOR_BGR2RGB)
            tex = torch.from_numpy(tex_img.astype(np.float32) / 255).cuda()
            norm_verts = _normalize_vertices(np.array(mesh.vertices, dtype=np.float32), z_up=False)
            v = torch.tensor(norm_verts, dtype=torch.float32).cuda()
            f = torch.tensor(mesh.faces, dtype=torch.int32).cuda()
            vt = torch.tensor(mesh.visual.uv, dtype=torch.float32).cuda()
            vt[:, 1] = 1 - vt[:, 1]
            meshes.append((v, f, vt, tex))
        else:
            # ---- Color-only MTL path: one sub-mesh per material ----
            print("No texture image found. Using per-material Kd colors from MTL.")
            mtl_path, all_verts, groups = _load_obj_by_material(input_path)
            all_verts = _normalize_vertices(all_verts, z_up=False)
            mtl_colors = {}
            if mtl_path and os.path.exists(mtl_path):
                mtl_colors = _read_mtl_colors(mtl_path)
            default_color = (0.7, 0.7, 0.7)

            for mat_name, faces in groups:
                face_arr = np.array(faces, dtype=np.int32)
                # Re-index vertices used by this material group
                unique_vi = np.unique(face_arr)
                vi_map = {old: new for new, old in enumerate(unique_vi)}
                new_verts = all_verts[unique_vi]
                new_faces = np.vectorize(vi_map.get)(face_arr)

                # 1×1 solid-color texture from Kd
                rgb = mtl_colors.get(mat_name, default_color)
                tex_1x1 = torch.tensor([[[rgb[0], rgb[1], rgb[2]]]], dtype=torch.float32).cuda()

                # Dummy UVs – all map to the single texel
                dummy_uv = torch.full((len(new_verts), 2), 0.5, dtype=torch.float32).cuda()

                v = torch.tensor(new_verts, dtype=torch.float32).cuda()
                f = torch.tensor(new_faces, dtype=torch.int32).cuda()
                meshes.append((v, f, dummy_uv, tex_1x1))
    else:
        raise RuntimeError(f"Unsupported format '{ext}'. Use .obj, .glb, or .gltf")

    if not meshes:
        raise RuntimeError(f"No geometry found in: {input_path}")

    # render frames (turntable)
    frame_count = 360
    rot_step_size = 360 / frame_count
    print(f"Rendering turntable video ({frame_count} frames): {input_path}")
    for _ in tqdm(range(frame_count)):
        pose = orbit_camera(-30, rot_angle, radius=radius, is_degree=True, z_up=False)
        proj = cam.perspective
        color = render(glctx, pose, proj, meshes, 512, True, 8)
        color = (color.cpu().numpy()[0] * 255).astype(np.uint8)  # [h, w, 3]
        renderings.append(color)
        rot_angle = (rot_angle + rot_step_size) % 360

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(output_path, fourcc, fps=30, frameSize=(w, h))
    for frame in renderings:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        video.write(frame)
    video.release()
    print(f"Video saved to {output_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render a single mesh turntable video")
    parser.add_argument("--input", "-i", required=True, help="Path to the input mesh (.obj, .glb, or .gltf)")
    parser.add_argument("--output", "-o", default=None, help="Path to output MP4")
    args = parser.parse_args()

    if args.output is not None:
        output_path = args.output
    else:
        base, _ = os.path.splitext(args.input)
        output_path = base + ".mp4"

    render_turntable_video(args.input, output_path)