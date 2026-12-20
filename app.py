import os
import traceback
import zipfile
import numpy as np
import trimesh
from scipy.ndimage import binary_erosion
import gradio as gr

OUTPUT_DIR = "zetaspin_stl_exports"
os.makedirs(OUTPUT_DIR, exist_ok=True)

RIEMANN_ZETA_ZEROS = (14.134725, 21.022040, 25.010858, 30.424876, 32.935062, 37.586178)
ODD_PRIMES = (3.0, 5.0, 7.0, 11.0, 13.0, 17.0)

def generate_zetaspin_v2_trajectories(n_strands: int = 5, steps: int = 160, dt: float = 0.04, seed: int = 42):
    """Pure-NumPy ZetaSpin V1.5/V2 chiral trajectory generator (lightweight for Render Free tier)."""
    rng = np.random.default_rng(seed)
    angles = np.linspace(0, 2 * np.pi * (1 - 1 / n_strands), n_strands)
    radii = 1.2 + 0.35 * np.sin(angles * 2.0)
    pos = np.stack([radii * np.cos(angles), radii * np.sin(angles), np.linspace(-0.4, 0.4, n_strands)], axis=-1)
    vel = np.stack([-0.65 * np.sin(angles), 0.65 * np.cos(angles), np.full((n_strands,), 0.28)], axis=-1)
    spins = np.array([[1.0 if i % 2 == 0 else -1.0] for i in range(n_strands)])

    primes = np.array(ODD_PRIMES)
    gammas = np.array(RIEMANN_ZETA_ZEROS)
    traj = [pos.copy()]

    for _ in range(steps):
        r_ij = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(r_ij, axis=-1, keepdims=True) + 0.15
        v_ij = vel[:, None, :] - vel[None, :, :]

        log_d = np.log(np.maximum(dist, 0.1))
        g_prime = np.exp(-0.5 * ((log_d - np.log(primes)) / 0.65) ** 2).mean(axis=-1, keepdims=True)
        mellin = np.cos(log_d * gammas).mean(axis=-1, keepdims=True) * (dist ** -0.5)
        spec_gate = 0.65 + 0.35 * (g_prime * (1.0 + 0.4 * mellin))

        s_ij = spins[:, None, :] * spins[None, :, :]
        f_rad = -0.85 * spec_gate * r_ij / (dist ** 2.4)
        f_chiral = 0.42 * s_ij * np.cross(r_ij, v_ij, axis=-1) / (dist ** 2.2)
        eye = (1.0 - np.eye(n_strands))[:, :, None]
        acc = ((f_rad + f_chiral) * eye).sum(axis=1) - 0.18 * pos

        vel_half = vel + 0.5 * dt * acc
        pos = pos + dt * vel_half
        vel = vel_half + 0.5 * dt * acc
        traj.append(pos.copy())

    return np.stack(traj, axis=0)

def sweep_watertight_tubes(trajectories: np.ndarray, radius: float = 0.14, n_sides: int = 14) -> trimesh.Trimesh:
    """Sweeps 3D strand trajectories into outward-wound, watertight tubular solids."""
    meshes = []
    steps, n_strands, _ = trajectories.shape
    theta = np.linspace(0, 2 * np.pi, n_sides, endpoint=False)

    for s in range(n_strands):
        pts = trajectories[:, s, :]
        tangents = np.gradient(pts, axis=0)
        tangents /= (np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-8)

        normals = np.zeros_like(tangents)
        ref = np.array([0.0, 0.0, 1.0]) if abs(tangents[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        normals[0] = np.cross(tangents[0], ref)
        normals[0] /= np.linalg.norm(normals[0])

        for i in range(1, steps):
            rot_axis = np.cross(tangents[i - 1], tangents[i])
            sin_a = np.linalg.norm(rot_axis)
            if sin_a > 1e-7:
                rot_axis /= sin_a
                cos_a = np.clip(np.dot(tangents[i - 1], tangents[i]), -1.0, 1.0)
                n_prev = normals[i - 1]
                normals[i] = n_prev * cos_a + np.cross(rot_axis, n_prev) * sin_a + rot_axis * np.dot(rot_axis, n_prev) * (1.0 - cos_a)
            else:
                normals[i] = normals[i - 1]
            normals[i] -= np.dot(normals[i], tangents[i]) * tangents[i]
            normals[i] /= (np.linalg.norm(normals[i]) + 1e-8)

        binormals = np.cross(tangents, normals)
        ring_verts = []
        for i in range(steps):
            taper = np.sin(np.pi * (0.15 + 0.70 * (i / (steps - 1))))
            r_curr = radius * max(taper, 0.35)
            circle = pts[i] + r_curr * (np.cos(theta)[:, None] * normals[i] + np.sin(theta)[:, None] * binormals[i])
            ring_verts.append(circle)

        verts = np.vstack(ring_verts)
        faces = []
        for i in range(steps - 1):
            for j in range(n_sides):
                jn = (j + 1) % n_sides
                a, b = i * n_sides + j, i * n_sides + jn
                c, d = (i + 1) * n_sides + jn, (i + 1) * n_sides + j
                faces.append([a, b, c])
                faces.append([a, c, d])

        start_center = len(verts)
        end_center = len(verts) + 1
        verts = np.vstack([verts, pts[0], pts[-1]])
        base = (steps - 1) * n_sides
        for j in range(n_sides):
            jn = (j + 1) % n_sides
            faces.append([start_center, j, jn])
            faces.append([end_center, base + jn, base + j])

        strand_mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=True)
        strand_mesh.fix_normals()
        if not strand_mesh.is_volume:
            strand_mesh = strand_mesh.voxelized(pitch=radius * 0.35).marching_cubes
            strand_mesh.fix_normals()
        meshes.append(strand_mesh)

    core = trimesh.creation.icosphere(subdivisions=3, radius=radius * 2.2)
    meshes.append(core)
    combined = trimesh.boolean.union(meshes, engine="manifold")
    combined.fix_normals()
    return combined

def clean_creality_cr1_scan(file_path: str, trim_bottom_mm: float = 1.5, voxel_pitch_ratio: float = 0.012) -> trimesh.Trimesh:
    """Cleans raw Creality CR-Scan 01 & high-poly ZBrush meshes via O(N) centroid vertex clustering."""
    import gc, struct
    import fast_simplification

    loaded = None
    if file_path.lower().endswith(".stl") and os.path.getsize(file_path) > 10_000_000:
        file_size = os.path.getsize(file_path)
        with open(file_path, "rb") as f:
            f.seek(80)
            tri_count = struct.unpack("<I", f.read(4))[0]
        if 150000 < tri_count < 5_000_000 and file_size >= 84 + tri_count * 50:
 
            dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            mm = np.memmap(file_path, dtype=dt, mode="r", offset=84, shape=(tri_count,))
            verts_f32 = np.array(mm["v"], dtype=np.float32).reshape(-1, 3)
            del mm
            gc.collect()

            vmin = verts_f32.min(axis=0)
            extent = float(np.max(verts_f32.max(axis=0) - vmin))
            target_grid = 155.0 if tri_count > 350000 else 2000.0
            cell_size = max(extent / target_grid, 1e-4)

            q = np.floor((verts_f32 - vmin) / cell_size).astype(np.int64)
            dims = q.max(axis=0) + 1
            flat_hash = q[:, 0] + dims[0] * (q[:, 1] + dims[1] * q[:, 2])
            del q

            uniq_hashes = np.unique(flat_hash)
            inv = np.searchsorted(uniq_hashes, flat_hash).astype(np.int32)
            del flat_hash

            n_uniq = len(uniq_hashes)
            del uniq_hashes
            counts = np.bincount(inv, minlength=n_uniq).astype(np.float32)
            uniq_verts = np.column_stack([
                np.bincount(inv, weights=verts_f32[:, axis], minlength=n_uniq) / counts
                for axis in range(3)
            ]).astype(np.float32)
            del verts_f32, counts

            faces = inv.reshape(-1, 3)
            del inv
            valid = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
            faces = faces[valid]
            del valid
            gc.collect()

            if len(faces) > 85000:
                reduction = 1.0 - (75000.0 / float(len(faces)))
 
                uniq_verts, faces = fast_simplification.simplify(uniq_verts, faces, target_reduction=reduction)
                gc.collect()

            loaded = trimesh.Trimesh(vertices=uniq_verts, faces=faces, process=False)
            del uniq_verts, faces
            gc.collect()

    if loaded is None:
        loaded = trimesh.load(file_path, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    if len(loaded.faces) > 150000:
        loaded = loaded.simplify_quadric_decimation(face_count=150000)
    gc.collect()







    components = loaded.split(only_watertight=False)
    min_faces = max(50, int(len(loaded.faces) * 0.02))
    kept = [c for c in components if len(c.faces) >= min_faces]
    main_body = trimesh.util.concatenate(kept) if kept else max(components, key=lambda c: len(c.faces))

    if len(main_body.faces) < 60000:
        main_body.merge_vertices()

    main_body.update_faces(main_body.nondegenerate_faces())
    main_body.update_faces(main_body.unique_faces())
    main_body.fix_normals()



    if not main_body.is_watertight and len(kept) == 1 and len(main_body.faces) < 5000:

        max_extent = float(np.max(main_body.extents))
        pitch = max(max_extent / 65.0, 0.90)




        vox = main_body.voxelized(pitch=pitch)
        mat = vox.matrix.copy()
        mat[:, :, 0] = True
        vox_sealed = trimesh.voxel.VoxelGrid(encoding=mat, transform=vox.transform).fill()
        main_body = vox_sealed.marching_cubes
        main_body.fix_normals()

    if trim_bottom_mm > 0.0 and main_body.extents[2] > (trim_bottom_mm * 3.0):
        cut_z = float(main_body.bounds[0, 2]) + trim_bottom_mm
        trimmed = trimesh.intersections.slice_mesh_plane(
            main_body, plane_normal=[0.0, 0.0, 1.0], plane_origin=[0.0, 0.0, cut_z], cap=True
        )
        if trimmed is not None and len(trimmed.faces) > 0:
            main_body = trimmed

    bounds = main_body.bounds
    center_xy = 0.5 * (bounds[0, :2] + bounds[1, :2])
    main_body.apply_translation([-center_xy[0], -center_xy[1], -bounds[0, 2]])
    main_body.fix_normals()
    return main_body

def refiner_stage_1_rescale(mesh: trimesh.Trimesh, target_max_mm: float = 160.0) -> trimesh.Trimesh:
    m = mesh.copy()
    max_dim = float(np.max(m.extents))
    if max_dim > 1e-6:
        m.apply_scale(target_max_mm / max_dim)
    bounds = m.bounds
    center_xy = 0.5 * (bounds[0, :2] + bounds[1, :2])
    m.apply_translation([-center_xy[0], -center_xy[1], -bounds[0, 2]])
    return m

def upscale_and_transfer_detail(mesh: trimesh.Trimesh, ref_path: str = None) -> trimesh.Trimesh:
    m = mesh.copy()
    if len(m.faces) < 60000:
        verts, faces = trimesh.remesh.subdivide_loop(m.vertices, m.faces, iterations=1)
        m = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
        m.fix_normals()

    if ref_path and os.path.exists(ref_path):
        ref = trimesh.load(ref_path, force="mesh")
        if isinstance(ref, trimesh.Scene):
            ref = trimesh.util.concatenate(tuple(ref.geometry.values()))
        ref_max = float(np.max(ref.extents))
        if ref_max > 1e-6:
            ref.apply_scale(float(np.max(m.extents)) / ref_max)
        ref_center = 0.5 * (ref.bounds[0] + ref.bounds[1])
        m_center = 0.5 * (m.bounds[0] + m.bounds[1])
        ref.apply_translation(m_center - ref_center)

        closest_pts, _, _ = trimesh.proximity.closest_point(ref, m.vertices)
        m.vertices = 0.35 * m.vertices + 0.65 * closest_pts
        m.fix_normals()

    bounds = m.bounds
    center_xy = 0.5 * (bounds[0, :2] + bounds[1, :2])
    m.apply_translation([-center_xy[0], -center_xy[1], -bounds[0, 2]])
    return m

def auto_orient_to_print_bed(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    m = mesh.copy()
    try:
        transforms, probs = trimesh.poses.compute_stable_poses(m)
        if len(transforms) > 0:
            m.apply_transform(transforms[int(np.argmax(probs))])
    except Exception:
        pass
    bounds = m.bounds
    center_xy = 0.5 * (bounds[0, :2] + bounds[1, :2])
    m.apply_translation([-center_xy[0], -center_xy[1], -bounds[0, 2]])
    return m

def refiner_stage_2_smooth_and_repair(mesh: trimesh.Trimesh, iterations: int = 8) -> trimesh.Trimesh:
    m = mesh.copy()
    trimesh.smoothing.filter_taubin(m, lamb=0.45, nu=-0.48, iterations=iterations)
    m.fix_normals()
    m.fill_holes()
    bounds = m.bounds
    center_xy = 0.5 * (bounds[0, :2] + bounds[1, :2])
    m.apply_translation([-center_xy[0], -center_xy[1], -bounds[0, 2]])
    return m

def hollow_mesh_with_drain_holes(mesh: trimesh.Trimesh, wall_mm: float = 2.6, hole_radius_mm: float = 4.5) -> trimesh.Trimesh:
    m = mesh.copy()
    if float(np.min(m.extents)) <= wall_mm * 3.0:
        return m

    pitch = max(wall_mm * 0.45, 0.4)
    vox = m.voxelized(pitch=pitch).fill()
    erode_steps = max(int(round(wall_mm / pitch)), 1)
    inner_mat = binary_erosion(vox.matrix, iterations=erode_steps)
    if not np.any(inner_mat):
        return m

    inner_core = trimesh.voxel.VoxelGrid(encoding=inner_mat, transform=vox.transform).marching_cubes
    inner_core.fix_normals()

    span_x = float(m.extents[0]) * 0.18
    hole_h = wall_mm * 3.0
    hole_1 = trimesh.creation.cylinder(radius=hole_radius_mm, height=hole_h, sections=16)
    hole_1.apply_translation([-span_x, 0.0, hole_h * 0.4])
    hole_2 = trimesh.creation.cylinder(radius=hole_radius_mm, height=hole_h, sections=16)
    hole_2.apply_translation([span_x, 0.0, hole_h * 0.4])

    cutters = trimesh.boolean.union([inner_core, hole_1, hole_2], engine="manifold")
    hollowed = trimesh.boolean.difference([m, cutters], engine="manifold")
    hollowed.fix_normals()
    return hollowed

def split_oversized_mesh(mesh: trimesh.Trimesh, build_vol_mm=(220.0, 220.0, 250.0)) -> list:
    limits = np.array(build_vol_mm, dtype=float) - 4.0
    queue = [mesh.copy()]
    finished_parts = []

    while queue:
        curr = queue.pop(0)
        extents = curr.extents
        oversized_axes = np.where(extents > limits)[0]

        if len(oversized_axes) == 0:
            bounds = curr.bounds
            center_xy = 0.5 * (bounds[0, :2] + bounds[1, :2])
            curr.apply_translation([-center_xy[0], -center_xy[1], -bounds[0, 2]])
            curr.fix_normals()
            finished_parts.append(curr)
            continue

        axis = int(oversized_axes[np.argmax(extents[oversized_axes] - limits[oversized_axes])])
        mid_coord = float(0.5 * (curr.bounds[0, axis] + curr.bounds[1, axis]))
        plane_origin = np.zeros(3)
        plane_origin[axis] = mid_coord
        plane_normal = np.zeros(3)
        plane_normal[axis] = 1.0

        part_pos = trimesh.intersections.slice_mesh_plane(curr, plane_normal=plane_normal, plane_origin=plane_origin, cap=True)
        part_neg = trimesh.intersections.slice_mesh_plane(curr, plane_normal=-plane_normal, plane_origin=plane_origin, cap=True)

        for sub in (part_neg, part_pos):
            if sub is not None and len(sub.faces) > 0:
                sub.fix_normals()
                queue.append(sub)

    return finished_parts

def _make_strut(p0: np.ndarray, p1: np.ndarray, r0: float, r1: float, sections: int = 10):
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    if length < 1e-4:
        return None
    t = np.linspace(0, 2 * np.pi, sections, endpoint=False)
    v_bot = np.column_stack([r0 * np.cos(t), r0 * np.sin(t), np.zeros(sections)])
    v_top = np.column_stack([r1 * np.cos(t), r1 * np.sin(t), np.full(sections, length)])
    verts = np.vstack([v_bot, v_top, [[0.0, 0.0, 0.0], [0.0, 0.0, length]]])

    faces = []
    c_bot, c_top = 2 * sections, 2 * sections + 1
    for j in range(sections):
        jn = (j + 1) % sections
        faces.append([j, jn, sections + jn])
        faces.append([j, sections + jn, sections + j])
        faces.append([c_bot, jn, j])
        faces.append([c_top, sections + j, sections + jn])

    strut = trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=True)
    rot_mat = trimesh.geometry.align_vectors(np.array([0.0, 0.0, 1.0]), vec / length)
    strut.apply_transform(rot_mat)
    strut.apply_translation(p0)
    strut.fix_normals()
    return strut

def _make_easy_detach_tip(tip_target: np.ndarray, approach_pt: np.ndarray, approach_r: float, neck_r: float = 0.28, embed_mm: float = 0.05) -> list:
    """
    Tapers down to a 0.28mm breakaway neck embedded 0.05mm into the overhang surface
    so boolean union creates a single watertight solid with tiny, easy-to-snap contact points.
    """
    contact_pt = tip_target + np.array([0.0, 0.0, embed_mm])
    collar_pt = tip_target - np.array([0.0, 0.0, 1.2])
    if collar_pt[2] <= approach_pt[2] + 0.3:
        collar_pt = 0.5 * (approach_pt + tip_target)

    cone_body = _make_strut(approach_pt, collar_pt, approach_r, neck_r * 1.45, sections=8)
    break_neck = _make_strut(collar_pt, contact_pt, neck_r * 1.45, neck_r, sections=8)
    return [s for s in (cone_body, break_neck) if s is not None]

def generate_auto_supports(
    mesh: trimesh.Trimesh,
    overhang_deg: float = 48.0,
    pillar_r: float = 0.80,
    mode: str = "auto_hybrid",
    neck_r: float = 0.28,
    embed_mm: float = 0.05
):
    normals = mesh.face_normals
    centroids = mesh.triangles_center
    z_thresh = -np.cos(np.deg2rad(overhang_deg))
    overhang_idx = np.where((normals[:, 2] < z_thresh) & (centroids[:, 2] > 1.8))[0]

    if len(overhang_idx) == 0:
        return mesh, None

    pts = centroids[overhang_idx]
    grid_keys = np.round(pts[:, :2] / 4.0).astype(int)
    _, unique_indices = np.unique(grid_keys, axis=0, return_index=True)
    contact_pts = pts[unique_indices]
    if len(contact_pts) > 110:
        order = np.argsort(-contact_pts[:, 2])
        keep = np.linspace(0, len(order) - 1, 110, dtype=int)
        contact_pts = contact_pts[order[keep]]



    blocked = np.zeros(len(contact_pts), dtype=bool)
    if len(mesh.faces) <= 160000:
        ray_origins = contact_pts - np.array([0.0, 0.0, 0.30])
        ray_dirs = np.tile(np.array([0.0, 0.0, -1.0]), (len(contact_pts), 1))
        hit_locs, index_ray, _ = mesh.ray.intersects_location(ray_origins=ray_origins, ray_directions=ray_dirs)
        for r_idx, hit in zip(index_ray, hit_locs):
            if hit[2] > 0.4:
                blocked[r_idx] = True


    tree_pts, net_pts = [], []
    for i, pt in enumerate(contact_pts):
        if mode == "tree_only":
            tree_pts.append(pt)
        elif mode == "pillar_net_only":
            if not blocked[i]:
                net_pts.append(pt)
        else:
            if blocked[i] or pt[2] > 32.0:
                tree_pts.append(pt)
            else:
                net_pts.append(pt)

    support_solids = []

    if len(net_pts) > 0:
        net_pts = np.array(net_pts)
        cluster_keys = np.round(net_pts[:, :2] / 10.5).astype(int)
        for ck in np.unique(cluster_keys, axis=0):
            members = net_pts[np.all(cluster_keys == ck, axis=1)]
            mean_xy = members[:, :2].mean(axis=0)
            min_tip_z = float(members[:, 2].min())
            junction_z = max(min_tip_z - 4.8, 1.6)

            base_pos = np.array([mean_xy[0], mean_xy[1], 0.0])
            junc_pos = np.array([mean_xy[0], mean_xy[1], junction_z])
            main_pillar = _make_strut(base_pos, junc_pos, pillar_r * 1.25, pillar_r * 0.90, sections=10)
            pad = trimesh.creation.cylinder(radius=pillar_r * 3.0, height=0.6, sections=12)
            pad.apply_translation([mean_xy[0], mean_xy[1], 0.3])
            if main_pillar is not None:
                support_solids.extend([pad, main_pillar])

            if junction_z > 18.0:
                collar = trimesh.creation.cylinder(radius=pillar_r * 1.35, height=1.2, sections=10)
                collar.apply_translation([mean_xy[0], mean_xy[1], junction_z * 0.5])
                support_solids.append(collar)

            sub_nodes = []
            for tip in members:
                mid_node = np.array([
                    0.5 * (mean_xy[0] + tip[0]),
                    0.5 * (mean_xy[1] + tip[1]),
                    junction_z + 0.45 * (tip[2] - junction_z)
                ])
                sub_nodes.append(mid_node)
                b1 = _make_strut(junc_pos, mid_node, pillar_r * 0.70, pillar_r * 0.52, sections=8)
                if b1 is not None:
                    support_solids.append(b1)
                support_solids.extend(_make_easy_detach_tip(tip, mid_node, pillar_r * 0.52, neck_r=neck_r, embed_mm=embed_mm))

            for a_i in range(len(sub_nodes)):
                for b_i in range(a_i + 1, len(sub_nodes)):
                    if np.linalg.norm(sub_nodes[a_i] - sub_nodes[b_i]) < 9.5:
                        brace = _make_strut(sub_nodes[a_i], sub_nodes[b_i], 0.42, 0.42, sections=6)
                        if brace is not None:
                            support_solids.append(brace)

    if len(tree_pts) > 0:
        tree_pts = np.array(tree_pts)
        trunk_keys = np.round(tree_pts[:, :2] / 20.0).astype(int)
        model_center_xy = 0.5 * (mesh.bounds[0, :2] + mesh.bounds[1, :2])

        for tk in np.unique(trunk_keys, axis=0):
            members = tree_pts[np.all(trunk_keys == tk, axis=1)]
            centroid_xy = members[:, :2].mean(axis=0)
            out_vec = centroid_xy - model_center_xy
            radial_dir = out_vec / (np.linalg.norm(out_vec) + 1e-6)

            trunk_xy = centroid_xy + radial_dir * 10.0
            for _ in range(4):
                if len(mesh.faces) > 15000 or not mesh.contains(np.array([[trunk_xy[0], trunk_xy[1], 1.0]])):
                    break
                trunk_xy += radial_dir * 6.0

            fork_z = max(float(members[:, 2].min()) * 0.52, 6.0)
            trunk_base = np.array([trunk_xy[0], trunk_xy[1], 0.0])
            trunk_fork = np.array([trunk_xy[0], trunk_xy[1], fork_z])

            trunk = _make_strut(trunk_base, trunk_fork, pillar_r * 2.6, pillar_r * 1.7, sections=12)
            trunk_pad = trimesh.creation.cylinder(radius=pillar_r * 4.5, height=0.6, sections=14)
            trunk_pad.apply_translation([trunk_xy[0], trunk_xy[1], 0.3])
            if trunk is not None:
                support_solids.extend([trunk_pad, trunk])

            for tip in members:
                elbow = np.array([
                    0.30 * trunk_xy[0] + 0.70 * tip[0],
                    0.30 * trunk_xy[1] + 0.70 * tip[1],
                    fork_z + 0.62 * (tip[2] - fork_z)
                ])
                limb1 = _make_strut(trunk_fork, elbow, pillar_r * 1.15, pillar_r * 0.72, sections=10)
                if limb1 is not None:
                    support_solids.append(limb1)
                support_solids.extend(_make_easy_detach_tip(tip, elbow, pillar_r * 0.72, neck_r=neck_r, embed_mm=embed_mm))

    if not support_solids:
        return mesh, None

    if len(mesh.faces) > 40000:
        all_supports = trimesh.util.concatenate(support_solids)
        combined = trimesh.util.concatenate([mesh, all_supports])
    else:
        try:
            all_supports = trimesh.boolean.union(support_solids, engine="manifold")
            all_supports.fix_normals()
            combined = trimesh.boolean.union([mesh, all_supports], engine="manifold")
            combined.fix_normals()
        except Exception:
            all_supports = trimesh.util.concatenate(support_solids)
            combined = trimesh.util.concatenate([mesh, all_supports])


    return combined, all_supports


def generate_negative_box_mold(mesh: trimesh.Trimesh, wall_mm: float = 8.0) -> trimesh.Trimesh:
    bounds = mesh.bounds
    size = bounds[1] - bounds[0]
    box_height = size[2] + wall_mm
    outer_size = [size[0] + 2.0 * wall_mm, size[1] + 2.0 * wall_mm, box_height]
    box = trimesh.creation.box(extents=outer_size)
    box.apply_translation([0.0, 0.0, box_height * 0.5])

    model_shifted = mesh.copy()
    model_shifted.apply_translation([0.0, 0.0, wall_mm + 0.5])

    mold = trimesh.boolean.difference([box, model_shifted], engine="manifold")
    mold.fix_normals()
    return mold

def _resolve_gradio_path(file_obj) -> str:
    if file_obj is None:
        return None
    return file_obj.name if hasattr(file_obj, "name") else str(file_obj)

def process_3d_job(
    source_mode,
    scan_file,
    ref_file,
    trim_bottom_mm,
    enable_rescale,
    target_max_mm,
    enable_upscale,
    enable_auto_orient,
    enable_smooth,
    enable_hollow,
    wall_mm,
    enable_split,
    bed_x,
    bed_y,
    bed_z,
    enable_supports,
    support_mode,
    overhang_deg,
    neck_r,
    enable_mold,
    mold_wall_mm
):
    for f in os.listdir(OUTPUT_DIR):
        os.remove(os.path.join(OUTPUT_DIR, f))

    logs = []
    scan_path = _resolve_gradio_path(scan_file)
    ref_path = _resolve_gradio_path(ref_file)

    if source_mode == "Upload 3D Scan / STL (Creality CR-Scan 01)":
        if not scan_path:
            return None, None, "Error: Please upload a .stl, .obj, or .ply file first!"
        logs.append(f"1. Cleaning uploaded scan: {os.path.basename(scan_path)}")
        mesh = clean_creality_cr1_scan(scan_path, trim_bottom_mm=float(trim_bottom_mm))
    else:
        logs.append("1. Generating ZetaSpin V1.5/V2 chiral 3D sculpture...")
        traj = generate_zetaspin_v2_trajectories(n_strands=5, steps=150, dt=0.04, seed=42)
        mesh = sweep_watertight_tubes(traj, radius=0.14, n_sides=14)

    if enable_rescale:
        logs.append(f"2. Refiner 1: Scaling max dimension to {target_max_mm:.1f} mm & grounding at Z=0")
        mesh = refiner_stage_1_rescale(mesh, target_max_mm=float(target_max_mm))

    if enable_upscale:
        logs.append("3. Upscale Refiner: Subdividing polygons" + (" + transferring reference details" if ref_path else ""))
        mesh = upscale_and_transfer_detail(mesh, ref_path=ref_path)

    if enable_auto_orient:
        logs.append("4. Auto-Orienting flattest stable face to Z=0 print bed")
        mesh = auto_orient_to_print_bed(mesh)

    if enable_smooth:
        logs.append("5. Refiner 2: Volume-preserving Taubin smoothing & manifold repair")
        mesh = refiner_stage_2_smooth_and_repair(mesh, iterations=8)

    # Preserve solid copy before hollowing so negative box molds never trap an internal core
    solid_mesh_for_mold = mesh.copy()

    if enable_hollow:
        logs.append(f"6. Hollowing interior (wall: {wall_mm:.1f} mm) + adding bottom drain holes")
        mesh = hollow_mesh_with_drain_holes(mesh, wall_mm=float(wall_mm), hole_radius_mm=4.5)

    if enable_split:
        parts = split_oversized_mesh(mesh, build_vol_mm=(float(bed_x), float(bed_y), float(bed_z)))
        mold_parts = split_oversized_mesh(solid_mesh_for_mold, build_vol_mm=(float(bed_x), float(bed_y), float(bed_z))) if enable_mold else parts
        logs.append(f"7. Build-Volume Splitter ({bed_x:.0f}x{bed_y:.0f}x{bed_z:.0f} mm): {len(parts)} printable part(s)")
    else:
        parts = [mesh]
        mold_parts = [solid_mesh_for_mold]

    exported = []
    preview_path = None
    for idx, part in enumerate(parts, start=1):
        suffix = f"_part_{idx}" if len(parts) > 1 else ""
        base_stl = os.path.join(OUTPUT_DIR, f"print_ready_model{suffix}.stl")
        part.export(base_stl)
        exported.append(base_stl)
        if preview_path is None:
            preview_path = base_stl
        logs.append(f"   -> {os.path.basename(base_stl)} | Watertight: {part.is_watertight} | Size: {np.round(part.extents, 1)} mm")

        if enable_supports:
            supp_mesh, only_supp = generate_auto_supports(
                part, overhang_deg=float(overhang_deg), pillar_r=0.80, mode=support_mode, neck_r=float(neck_r), embed_mm=0.05
            )
            supp_stl = os.path.join(OUTPUT_DIR, f"print_ready_supported{suffix}.stl")
            supp_mesh.export(supp_stl)
            exported.append(supp_stl)
            preview_path = supp_stl
            logs.append(f"      + Hybrid Supports ({support_mode}): {os.path.basename(supp_stl)} | Watertight: {supp_mesh.is_watertight}")
            if only_supp is not None:
                only_stl = os.path.join(OUTPUT_DIR, f"supports_only{suffix}.stl")
                only_supp.export(only_stl)
                exported.append(only_stl)

        if enable_mold:
            solid_target = mold_parts[idx - 1] if idx - 1 < len(mold_parts) else part
            mold_mesh = generate_negative_box_mold(solid_target, wall_mm=float(mold_wall_mm))
            mold_stl = os.path.join(OUTPUT_DIR, f"negative_box_mold{suffix}.stl")
            mold_mesh.export(mold_stl)
            exported.append(mold_stl)
            logs.append(f"      + Open-Top Box Mold: {os.path.basename(mold_stl)} | Watertight: {mold_mesh.is_watertight}")

    zip_path = "zetaspin_cura_ready_bundle.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in exported:
            zf.write(fp, arcname=os.path.basename(fp))
    if preview_path and os.path.exists(preview_path):
        prev_mesh = trimesh.load(preview_path, force="mesh")
        if len(prev_mesh.faces) > 85000:
            prev_mesh = prev_mesh.simplify_quadric_decimation(face_count=85000)
        prev_mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2.0, [1.0, 0.0, 0.0]))
        prev_mesh.visual = trimesh.visual.TextureVisuals(
            material=trimesh.visual.material.PBRMaterial(
                baseColorFactor=[72, 76, 84, 255],
                metallicFactor=0.15,
                roughnessFactor=0.55

            )
        )
        preview_path = os.path.join(OUTPUT_DIR, "mobile_preview.glb")
        prev_mesh.export(preview_path)



    return preview_path, zip_path, "\n".join(logs)

with gr.Blocks(title="ZetaSpin & CR-Scan 01 Print-Ready Studio") as demo:
    gr.Markdown("## ZetaSpin & Creality CR-Scan 01 -> UltiMaker Cura Studio")
    with gr.Row():
        with gr.Column(scale=1):
            source_mode = gr.Radio(
                ["Upload 3D Scan / STL (Creality CR-Scan 01)", "Generate ZetaSpin V1.5/V2 Chiral Sculpture"],
                value="Upload 3D Scan / STL (Creality CR-Scan 01)",
                label="Input Source"
            )
            scan_file = gr.File(label="Upload Base Scan / Small STL (.stl, .obj, .ply)")
            ref_file = gr.File(label="Optional: High-Detail Reference Scan for Upscale Detail Transfer")
            trim_bottom_mm = gr.Slider(0.0, 5.0, value=1.5, step=0.25, label="Flat Base Bottom Trim (mm)")

            gr.Markdown("### Refiners & Geometry Toggles")
            with gr.Row():
                enable_rescale = gr.Checkbox(value=True, label="Refiner 1: Rescale")
                target_max_mm = gr.Slider(30.0, 450.0, value=160.0, step=5.0, label="Target Max Size (mm)")
            with gr.Row():
                enable_upscale = gr.Checkbox(value=False, label="Upscale & Detail Transfer")
                enable_auto_orient = gr.Checkbox(value=False, label="Auto-Orient Flattest Face to Bed")
                enable_smooth = gr.Checkbox(value=True, label="Refiner 2: Taubin Smooth & Repair")
            with gr.Row():
                enable_hollow = gr.Checkbox(value=False, label="Hollow Shell + Drain Holes")
                wall_mm = gr.Slider(1.6, 5.0, value=2.6, step=0.2, label="Hollow Wall Thickness (mm)")

            gr.Markdown("### Build Volume Splitter, Easy-Detach Supports & Box Mold")
            enable_split = gr.Checkbox(value=True, label="Auto-Split Oversized Models into Printable Parts")
            with gr.Row():
                bed_x = gr.Number(value=220.0, label="Bed X (mm)")
                bed_y = gr.Number(value=220.0, label="Bed Y (mm)")
                bed_z = gr.Number(value=250.0, label="Bed Z (mm)")
            with gr.Row():
                enable_supports = gr.Checkbox(value=True, label="Easy-Detach Hybrid Supports")
                support_mode = gr.Dropdown(["auto_hybrid", "tree_only", "pillar_net_only"], value="auto_hybrid", label="Support Mode")
            with gr.Row():
                overhang_deg = gr.Slider(35.0, 65.0, value=48.0, step=1.0, label="Overhang Angle (deg)")
                neck_r = gr.Slider(0.20, 0.45, value=0.28, step=0.02, label="Breakaway Neck Radius (mm)")
            with gr.Row():
                enable_mold = gr.Checkbox(value=False, label="Generate Open-Top Negative Box Mold")
                mold_wall_mm = gr.Slider(4.0, 15.0, value=8.0, step=1.0, label="Mold Wall Thickness (mm)")

            run_btn = gr.Button("Process & Generate Cura STL Bundle", variant="primary")

        with gr.Column(scale=1):
            model_preview = gr.Model3D(label="Interactive 3D Print-Ready Preview")
            zip_download = gr.File(label="Download Cura-Ready STL Bundle (.zip)")
            status_box = gr.Textbox(label="Pipeline Log", lines=12)

    run_btn.click(
        fn=process_3d_job,
        inputs=[
            source_mode, scan_file, ref_file, trim_bottom_mm,
            enable_rescale, target_max_mm, enable_upscale, enable_auto_orient,
            enable_smooth, enable_hollow, wall_mm, enable_split, bed_x, bed_y, bed_z,
            enable_supports, support_mode, overhang_deg, neck_r, enable_mold, mold_wall_mm
        ],
        outputs=[model_preview, zip_download, status_box]
    )

if __name__ == "__main__":
                   demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)), max_file_size="75mb")
 


