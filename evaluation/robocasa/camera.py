import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import numpy as np
import open3d as o3d
from robosuite.utils.camera_utils import get_real_depth_map

MAX_DEPTH = 20.0
FLOOR_Z_THRESHOLD = 0.02
GLOBAL_POINT_MAX = 16647
VOXEL_SIZE = 0.01


@dataclass
class Observation:
    rgb: np.ndarray
    depth: np.ndarray
    segmentation: np.ndarray
    T_camera_to_world: np.ndarray
    global_points_cam: np.ndarray
    floor_points_cam: np.ndarray
    target_points_cam: np.ndarray
    global_colors: np.ndarray
    floor_colors: np.ndarray
    target_colors: np.ndarray
    class_name_to_pixel: dict[str, int]
    target_pixel_id: int | None
    floor_pixel_id: int


def camera_intrinsics(
    sim, camera_name: str, width: int, height: int
) -> tuple[float, float, float, float]:
    cam_id = sim.model.camera_name2id(camera_name)
    fovy = float(sim.model.cam_fovy[cam_id])
    fy = 0.5 * height / math.tan(fovy * math.pi / 360.0)
    fx = fy
    cx = width / 2.0
    cy = height / 2.0
    return fx, fy, cx, cy


def camera_to_world_matrix(sim, camera_name: str) -> np.ndarray:
    cam_id = sim.model.camera_name2id(camera_name)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = sim.data.cam_xmat[cam_id].reshape(3, 3)
    T[:3, 3] = sim.data.cam_xpos[cam_id]
    return T


def _is_robot_visual_name(name: str | None) -> bool:
    return bool(name) and ("robot0" in name or "base0" in name or "gripper0" in name)


def _is_robot_site_name(name: str | None) -> bool:
    return bool(name) and ("gripper" in name or "tip" in name or "center" in name)


@contextmanager
def temporary_robot_transparency(unwrapped_env, alpha: float = 0.0):
    sim = unwrapped_env.sim
    geom_rgba = {}
    site_rgba = {}

    for geom_id in range(sim.model.ngeom):
        geom_name = sim.model.geom_id2name(geom_id)
        if _is_robot_visual_name(geom_name):
            geom_rgba[geom_id] = sim.model.geom_rgba[geom_id].copy()
            sim.model.geom_rgba[geom_id, 3] = alpha

    for site_id in range(sim.model.nsite):
        site_name = sim.model.site_id2name(site_id)
        if _is_robot_site_name(site_name):
            site_rgba[site_id] = sim.model.site_rgba[site_id].copy()
            sim.model.site_rgba[site_id, 3] = alpha

    sim.forward()
    try:
        yield
    finally:
        for geom_id, rgba in geom_rgba.items():
            sim.model.geom_rgba[geom_id] = rgba
        for site_id, rgba in site_rgba.items():
            sim.model.site_rgba[site_id] = rgba
        sim.forward()


def render_rgb_depth_seg(
    unwrapped_env,
    camera_name: str,
    width: int,
    height: int,
    hide_robot: bool = True,
):
    sim = unwrapped_env.sim
    context = temporary_robot_transparency(unwrapped_env) if hide_robot else nullcontext()
    with context:
        rgb_raw, depth_raw = sim.render(
            width=width,
            height=height,
            camera_name=camera_name,
            depth=True,
            mode="offscreen",
        )
        seg_raw = sim.render(
            width=width,
            height=height,
            camera_name=camera_name,
            segmentation=True,
            mode="offscreen",
        )

    rgb = rgb_raw[::-1].copy()
    depth_buf = depth_raw[::-1].copy()
    seg_raw = seg_raw[::-1].copy()
    depth_m = get_real_depth_map(sim, depth_buf).squeeze()
    depth_m[(depth_m > MAX_DEPTH) | (~np.isfinite(depth_m))] = 0.0
    return rgb, depth_m, seg_raw


def build_class_segmentation(
    unwrapped_env, seg_raw: np.ndarray
) -> tuple[np.ndarray, dict[str, int]]:
    model = unwrapped_env.model
    name2id = {name: i for i, name in enumerate(list(model.classes_to_ids.keys()))}
    geom_to_class = {
        int(geom_id): name2id[class_name]
        for geom_id, class_name in model.geom_ids_to_classes.items()
        if class_name in name2id
    }
    seg_geom_id = seg_raw[:, :, 1].astype(np.int32)
    flat = np.fromiter(
        (geom_to_class.get(int(gid), -1) for gid in seg_geom_id.reshape(-1)),
        dtype=np.int32,
        count=seg_geom_id.size,
    )
    seg_class = flat.reshape(seg_geom_id.shape) + 1
    class_name_to_pixel = {name: idx + 1 for name, idx in name2id.items()}
    return seg_class, class_name_to_pixel


def pixel_to_world(xs, ys, depths, T_camera_to_world, fx, fy, cx, cy):
    pts_cam = np.column_stack(
        [
            (xs - cx) * depths / fx,
            -(ys - cy) * depths / fy,
            -depths,
        ]
    )
    R = T_camera_to_world[:3, :3]
    t = T_camera_to_world[:3, 3]
    return (R @ pts_cam.T + t.reshape(3, 1)).T


def world_to_camera(points_world: np.ndarray, T_camera_to_world: np.ndarray) -> np.ndarray:
    if len(points_world) == 0:
        return points_world.reshape(0, 3)
    R = T_camera_to_world[:3, :3]
    t = T_camera_to_world[:3, 3]
    return (R.T @ (points_world - t).T).T


def voxel_downsample(points: np.ndarray, colors: np.ndarray, voxel_size: float):
    if len(points) == 0:
        return points, colors
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64) / 255.0)
    down = pcd.voxel_down_sample(voxel_size=voxel_size)
    return np.asarray(down.points), (np.asarray(down.colors) * 255).astype(np.uint8)


def fps_sampling(points: np.ndarray, colors: np.ndarray, n_samples: int, rng: np.random.Generator):
    if len(points) <= n_samples:
        return points, colors
    centroids = np.zeros(n_samples, dtype=np.int64)
    distances = np.ones(len(points), dtype=np.float64) * 1e10
    farthest = int(rng.integers(0, len(points)))
    for i in range(n_samples):
        centroids[i] = farthest
        centroid = points[farthest]
        dist = np.sum((points - centroid) ** 2, axis=1)
        distances = np.minimum(distances, dist)
        farthest = int(np.argmax(distances))
    return points[centroids], colors[centroids]


def subsample_points(
    points: np.ndarray,
    colors: np.ndarray,
    target: int,
    rng: np.random.Generator,
    voxel_size: float = VOXEL_SIZE,
):
    if len(points) <= target:
        return points, colors
    down_points, down_colors = voxel_downsample(points, colors, voxel_size)
    max_for_fps = target * 2
    vs = voxel_size
    while len(down_points) > max_for_fps:
        vs *= 1.5
        down_points, down_colors = voxel_downsample(points, colors, vs)
    return fps_sampling(down_points, down_colors, target, rng)


def pointcloud_from_render(
    rgb: np.ndarray,
    depth: np.ndarray,
    seg: np.ndarray,
    T_camera_to_world: np.ndarray,
    class_name_to_pixel: dict[str, int],
    target_id: int | None,
    width: int,
    height: int,
    sim,
    camera_name: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    floor_id = class_name_to_pixel.get("Floor")
    if floor_id is None:
        raise RuntimeError(
            f"Floor class not found. Available classes: {sorted(class_name_to_pixel)}"
        )

    fx, fy, cx, cy = camera_intrinsics(sim, camera_name, width, height)
    ys, xs = np.where(seg >= 0)
    valid_depth = (depth[ys, xs] > 0.05) & (depth[ys, xs] < 10.0) & np.isfinite(depth[ys, xs])
    xs = xs[valid_depth]
    ys = ys[valid_depth]
    d_vals = depth[ys, xs]
    seg_vals = seg[ys, xs]
    colors_full = rgb[ys, xs]

    pts_world = pixel_to_world(xs, ys, d_vals, T_camera_to_world, fx, fy, cx, cy)

    floor_mask = seg_vals == floor_id
    target_mask = (
        seg_vals == target_id if target_id is not None else np.zeros_like(floor_mask, dtype=bool)
    )
    other_mask = ~(floor_mask | target_mask)

    pts_floor = pts_world[floor_mask]
    colors_floor = colors_full[floor_mask]
    if len(pts_floor) > 0:
        floor_z_mask = pts_floor[:, 2] < FLOOR_Z_THRESHOLD
        pts_floor = pts_floor[floor_z_mask]
        colors_floor = colors_floor[floor_z_mask]

    if len(pts_floor) < 1000:
        raise RuntimeError(f"Too few floor points after filtering: {len(pts_floor)}")

    pts_target = pts_world[target_mask]
    colors_target = colors_full[target_mask]
    pts_other = pts_world[other_mask]
    colors_other = colors_full[other_mask]

    total = len(pts_floor) + len(pts_target) + len(pts_other)
    if total > GLOBAL_POINT_MAX:
        scale = GLOBAL_POINT_MAX / total
        n_floor = max(1, int(len(pts_floor) * scale))
        n_target = max(1, int(len(pts_target) * scale)) if len(pts_target) else 0
        n_other = GLOBAL_POINT_MAX - n_floor - n_target
    else:
        n_floor, n_target, n_other = len(pts_floor), len(pts_target), len(pts_other)

    pts_floor, colors_floor = subsample_points(pts_floor, colors_floor, n_floor, rng)
    if n_target > 0:
        pts_target, colors_target = subsample_points(pts_target, colors_target, n_target, rng)
    else:
        pts_target = np.zeros((0, 3), dtype=np.float32)
        colors_target = np.zeros((0, 3), dtype=np.uint8)
    if n_other > 0:
        pts_other, colors_other = subsample_points(pts_other, colors_other, n_other, rng)
    else:
        pts_other = np.zeros((0, 3), dtype=np.float32)
        colors_other = np.zeros((0, 3), dtype=np.uint8)

    pts_global = np.vstack([pts_floor, pts_target, pts_other])
    colors_global = np.vstack([colors_floor, colors_target, colors_other]).astype(np.uint8)
    pts_global_cam = world_to_camera(pts_global, T_camera_to_world).astype(np.float32)
    pts_floor_cam = world_to_camera(pts_floor, T_camera_to_world).astype(np.float32)
    pts_target_cam = world_to_camera(pts_target, T_camera_to_world).astype(np.float32)
    return (
        pts_global_cam,
        pts_floor_cam,
        pts_target_cam,
        colors_global,
        colors_floor.astype(np.uint8),
        colors_target.astype(np.uint8),
    )


def capture(
    unwrapped_env,
    camera_name: str,
    width: int,
    height: int,
    target_class: str,
    seed: int,
    hide_robot: bool = True,
) -> Observation:
    rng = np.random.default_rng(seed)
    sim = unwrapped_env.sim
    rgb, depth, seg_raw = render_rgb_depth_seg(
        unwrapped_env,
        camera_name,
        width,
        height,
        hide_robot=hide_robot,
    )
    seg_class, class_name_to_pixel = build_class_segmentation(unwrapped_env, seg_raw)
    target_id = class_name_to_pixel[target_class]
    floor_id = class_name_to_pixel.get("Floor")
    if floor_id is None:
        raise RuntimeError(
            f"Floor class missing in segmentation classes: {sorted(class_name_to_pixel)}"
        )

    T_camera_to_world = camera_to_world_matrix(sim, camera_name)
    (
        global_points,
        floor_points,
        target_points,
        global_colors,
        floor_colors,
        target_colors,
    ) = pointcloud_from_render(
        rgb=rgb,
        depth=depth,
        seg=seg_class,
        T_camera_to_world=T_camera_to_world,
        class_name_to_pixel=class_name_to_pixel,
        target_id=target_id,
        width=width,
        height=height,
        sim=sim,
        camera_name=camera_name,
        rng=rng,
    )

    return Observation(
        rgb=rgb,
        depth=depth,
        segmentation=seg_class,
        T_camera_to_world=T_camera_to_world,
        global_points_cam=global_points,
        floor_points_cam=floor_points,
        target_points_cam=target_points,
        global_colors=global_colors,
        floor_colors=floor_colors,
        target_colors=target_colors,
        class_name_to_pixel=class_name_to_pixel,
        target_pixel_id=target_id,
        floor_pixel_id=floor_id,
    )
