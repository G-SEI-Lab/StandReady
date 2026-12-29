"""Select a view of the task fixture and nearby floor before standing prediction."""

import json
from pathlib import Path

import numpy as np

from . import camera, scene

CONFIG = json.loads(Path(__file__).with_name("views.json").read_text())

CAMERA = "robot0_agentview_right"


def candidate_bank(raw, row, config):
    layout = str(row["old_layout"])
    fixed = config.get("candidate_xy_by_layout", {}).get(layout, config.get("candidate_xy", []))
    preferred = config.get("preferred_xy_by_layout_task", {}).get(layout, {}).get(row["task"], [])
    bank = [*preferred, *fixed]
    if row["old_layout"] in config.get("room_grid_fallback_old_layouts", []):
        for fixture in raw.fixtures.values():
            if type(fixture).__name__ != "Floor" or "backing" in fixture.name:
                continue
            box = np.asarray(fixture.get_ext_sites(all_points=True, relative=False))
            low = box[:, :2].min(0)
            high = box[:, :2].max(0)
            xs = np.arange(low[0] + 0.65, high[0] - 0.60, 0.8)
            ys = np.arange(low[1] + 0.65, high[1] - 0.60, 0.8)
            bank.extend([[round(float(x), 4), round(float(y), 4)] for y in ys for x in xs])
    return list(dict.fromkeys(tuple(xy) for xy in bank))


def observation_candidates(raw, row, config, original):
    bank = candidate_bank(raw, row, config)
    return (
        [original[:2].tolist(), *bank]
        if config.get("include_existing_xy_candidate", True)
        else bank
    )


def face_fixture(raw, xy, fixture):
    from .camera import camera_to_world_matrix

    scene.teleport(raw, [*xy, 0])
    for _ in range(3):
        T = camera_to_world_matrix(raw.sim, CAMERA)
        forward = -T[:2, 2]
        delta = np.asarray(fixture.pos)[:2] - T[:2, 3]
        turn = np.arctan2(delta[1], delta[0]) - np.arctan2(forward[1], forward[0])
        yaw = (scene.pose(raw)[2] + turn + np.pi) % (2 * np.pi) - np.pi
        scene.teleport(raw, [*xy, yaw])


def measure(raw, fixture, config, size):
    from .camera import (
        build_class_segmentation,
        camera_intrinsics,
        camera_to_world_matrix,
        pixel_to_world,
        render_rgb_depth_seg,
    )

    rgb, depth, seg = render_rgb_depth_seg(raw, CAMERA, size, size, hide_robot=True)
    classes, ids = build_class_segmentation(raw, seg)
    geom_classes = raw.model.geom_ids_to_classes
    geom_instances = raw.model.geom_ids_to_instances
    geoms = [
        i
        for i in range(raw.sim.model.ngeom)
        if geom_classes.get(i) == type(fixture).__name__ and geom_instances.get(i) == fixture.name
    ]
    target = np.isin(seg[:, :, 1], geoms)
    yy, xx = np.where(target)
    task_object_pixels = None
    if type(raw).__name__.startswith("PickPlace") and "obj" in getattr(raw, "objects", {}):
        obj = raw.objects["obj"]
        obj_geoms = [
            i
            for i in range(raw.sim.model.ngeom)
            if (raw.sim.model.geom_id2name(i) or "").startswith(obj.naming_prefix)
        ]
        task_object_pixels = int(np.isin(seg[:, :, 1], obj_geoms).sum())
    floor = (classes == ids["Floor"]) & (depth > 0.05) & (depth < 10)
    fy, fx = np.where(floor)
    T = camera_to_world_matrix(raw.sim, CAMERA)
    points = pixel_to_world(
        fx, fy, depth[fy, fx], T, *camera_intrinsics(raw.sim, CAMERA, size, size)
    )
    delta = points[:, :2] - np.asarray(fixture.pos)[:2]
    front = np.array([np.sin(fixture.rot), -np.cos(fixture.rot)])
    near = (
        (np.linalg.norm(delta, axis=1) < config["near_floor_radius_m"])
        & (delta @ front > 0.1)
        & (points[:, 2] < 0.02)
    )
    area = len(np.unique(np.floor(points[near, :2] / 0.1).astype(int), axis=0)) * 0.01
    bbox = [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())] if len(xx) else None
    clipped = bool(bbox and (min(bbox[:2]) < 2 or max(bbox[2:]) > size - 3))
    cx = float(xx.mean() / size) if len(xx) else None
    external = [
        c
        for c in scene.robot_contacts(raw)
        if not all(
            (n or "").startswith(("robot0_", "gripper0_", "mobilebase0_")) for n in c["geoms"]
        )
        and not any("floor" in (n or "").lower() for n in c["geoms"])
    ]
    # Tall fixtures may extend above this fixed camera's FOV. Penalize crop,
    # without requiring the entire fridge/cabinet to fit into a floor view.
    valid = bool(
        len(xx) >= max(32, size * size * config["min_target_fraction"])
        and not external
        and 0.2 < cx < 0.8
        and area >= config["min_near_floor_area_m2"]
        and floor.sum() >= 1000 * (size / 640) ** 2
    )
    if task_object_pixels is not None:
        valid = valid and task_object_pixels >= max(
            4, config["min_pick_object_pixels_640"] * (size / 640) ** 2
        )
    score = area * (config["clipped_target_score_multiplier"] if clipped else 1.0)
    metrics = dict(
        pose=scene.pose(raw).tolist(),
        target_pixels=len(xx),
        task_object_pixels=task_object_pixels,
        target_bbox=bbox,
        target_clipped=clipped,
        target_cx=cx,
        near_floor_pixels=int(near.sum()),
        near_floor_area_m2=area,
        total_floor_pixels=int(floor.sum()),
        external_contacts=external,
        valid=valid,
        score=score if valid else -1,
    )
    return metrics, rgb


def repair_open_cabinet_mapping(raw):
    model = raw.model
    old_classes = dict(model._geom_ids_to_classes)
    old_instances = dict(model._geom_ids_to_instances)
    additions = []
    for fixture in raw.fixtures.values():
        cls = type(fixture).__name__
        if cls != "OpenCabinet":
            continue
        if fixture.name not in model._instances_to_ids or cls not in model._classes_to_ids:
            raise ValueError("OpenCabinet instance/class absent from original mapping")
        for gid in range(raw.sim.model.ngeom):
            name = raw.sim.model.geom_id2name(gid) or ""
            if not name.startswith(fixture.naming_prefix):
                continue
            # Keep every registered geometry's original semantics. Only fill gaps.
            if gid in old_classes or gid in old_instances:
                continue
            model._geom_ids_to_classes[gid] = cls
            model._geom_ids_to_instances[gid] = fixture.name
            model._classes_to_ids[cls]["geom"].append(gid)
            model._instances_to_ids[fixture.name]["geom"].append(gid)
            additions.append(dict(geom_id=gid, geom_name=name, instance=fixture.name, cls=cls))
    if any(model._geom_ids_to_classes[k] != v for k, v in old_classes.items()):
        raise RuntimeError("Registered geometry class changed")
    if any(model._geom_ids_to_instances[k] != v for k, v in old_instances.items()):
        raise RuntimeError("Registered geometry instance changed")
    return dict(
        source="procedural_OpenCabinet_unregistered_geometry_only",
        added=additions,
        existing_mappings_unchanged=True,
    )


def observe(env, row, *, frozen):
    """Check visibility at full resolution after ranking candidate viewpoints."""
    raw = env.env
    fixture = raw.init_robot_base_ref
    repair_open_cabinet_mapping(raw)
    original = scene.pose(raw)
    if frozen:
        face_fixture(raw, original[:2], fixture)
        if measure(raw, fixture, CONFIG, 640)[0]["valid"]:
            return capture(env, row, fixture)
    # A new simulator reset starts at the manipulation pose. Exclude it from the search.
    positions = (
        observation_candidates(raw, row, CONFIG, original)
        if frozen
        else candidate_bank(raw, row, CONFIG)
    )
    candidates = []
    for xy in positions:
        distance = np.linalg.norm(np.asarray(xy) - np.asarray(fixture.pos)[:2])
        if not CONFIG["min_standoff_m"] < distance < CONFIG["max_standoff_m"]:
            continue
        face_fixture(raw, xy, fixture)
        metric, _ = measure(raw, fixture, CONFIG, CONFIG["scan_resolution"])
        if metric["valid"]:
            candidates.append(metric)
    for candidate in sorted(candidates, key=lambda c: c["score"], reverse=True):
        scene.teleport(raw, candidate["pose"])
        if measure(raw, fixture, CONFIG, 640)[0]["valid"]:
            return capture(env, row, fixture)
    return None


def capture(env, row, fixture):
    scene.refresh(env)
    try:
        obs = camera.capture(env.env, CAMERA, 640, 640, type(fixture).__name__, row["episode_seed"])
    except RuntimeError as error:
        if "Too few floor points" in str(error):
            return None
        raise
    return obs if len(obs.target_points_cam) else None
