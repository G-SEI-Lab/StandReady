"""Restore the same RoboCasa kitchen for each mobile manipulator."""

import gc
import json
import os
import random
from contextlib import closing, contextmanager

import numpy as np

from .robots import set_arm

CAMERAS = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]
JOINTS = [
    "mobilebase0_joint_mobile_forward",
    "mobilebase0_joint_mobile_side",
    "mobilebase0_joint_mobile_yaw",
]


def pose(raw):
    p = raw.sim.data.get_body_xpos("mobilebase0_base")
    r = raw.sim.data.get_body_xmat("mobilebase0_base").reshape(3, 3)
    return np.array([p[0], p[1], np.arctan2(r[1, 0], r[0, 0])])


def success(raw):
    value = raw._check_success()
    return bool(value.get("task", any(value.values()))) if isinstance(value, dict) else bool(value)


def teleport(raw, target):
    """Set base SE(2) without stepping physics or changing the task objects.

    Solve the actual slide-joint axes; this handles the 1.0 robot root offset
    and avoids assuming that joint IDs are qpos addresses.
    """
    target = np.asarray(target, dtype=float)
    sim = raw.sim
    ids = [sim.model.joint_name2id(n) for n in JOINTS]
    qids = [int(sim.model.jnt_qposadr[i]) for i in ids]
    old = pose(raw)
    sim.data.qpos[qids[2]] += (target[2] - old[2] + np.pi) % (2 * np.pi) - np.pi
    sim.forward()
    origin = pose(raw)[:2].copy()
    jac = []
    for index in qids[:2]:
        saved = sim.data.qpos[index]
        sim.data.qpos[index] = saved + 0.01
        sim.forward()
        jac.append((pose(raw)[:2] - origin) / 0.01)
        sim.data.qpos[index] = saved
        sim.forward()
    sim.data.qpos[qids[:2]] += np.linalg.solve(np.column_stack(jac), target[:2] - origin)
    for index in ids:
        sim.data.qvel[int(sim.model.jnt_dofadr[index])] = 0
    sim.data.ctrl[:] = 0
    sim.data.qacc_warmstart[:] = 0
    sim.forward()
    actual = pose(raw)
    error = actual - target
    error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
    if np.max(np.abs(error)) > 1e-6:
        raise RuntimeError(f"Base teleport mismatch: {error}")


class EpisodeEnv:
    def __init__(self, raw):
        self.env = raw
        self._ep_lang_str = raw.get_ep_meta()["lang"]

    def get_observation(self):
        self.env.sim.forward()
        self.env._update_observables(force=True)
        return self.env._get_observations(force_update=True)

    def step(self, action):
        action = np.asarray(action).copy()
        obs, reward, done, info = self.env.step(action)
        return obs, reward, done, {**info, "is_success": {"task": success(self.env)}}

    def close(self):
        context = self.env.sim._render_context_offscreen
        if context is not None:
            context.gl_ctx.make_current()
        self.env.close()


def make_env(
    task, layout, style, seed, *, horizon, size=256, robot="PandaOmron", episode_meta=None
):
    import robosuite
    import robosuite.macros as macros
    from robosuite.controllers import load_composite_controller_config

    import robocasa  # noqa: F401 - register tasks

    macros.IMAGE_CONVENTION = "opencv"
    np.random.seed(seed)
    controller = load_composite_controller_config(robot="PandaOmron")
    # Kitchen 1.0 already selects this compatibility controller for Omron.
    # Keep it explicit: it checks the actual base XML's slide-joint axes.
    controller["body_parts"]["base"]["type"] = "JOINT_VELOCITY_LEGACY"
    if robot != "PandaOmron":
        from .robots import ACTION_ORDER, load_embodiment, register_embodiment

        spec = load_embodiment(robot)
        register_embodiment(spec)
        controller["composite_controller_specific_configs"] = {"body_part_ordering": ACTION_ORDER}
    raw = robosuite.make(
        task,
        robots=robot,
        controller_configs=controller,
        layout_and_style_ids=[(layout, style)],
        obj_instance_split="target",
        seed=seed,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=CAMERAS,
        camera_heights=size,
        camera_widths=size,
        camera_depths=False,
        render_gpu_device_id=int(os.environ.get("MUJOCO_EGL_DEVICE_ID", "0")),
        ignore_done=True,
        horizon=horizon,
        initialization_noise=None,
        randomize_cameras=False,
    )
    try:
        if episode_meta is not None:
            import copy

            raw.set_ep_meta(copy.deepcopy(episode_meta))
            raw.hard_reset = True
            raw.reset()
        else:
            raw.hard_reset = False
            raw.reset()
        raw.hard_reset = False
        if episode_meta is not None and task == "CloseDrawer":
            # RC1 metadata omits drawer_side; it changes wording, while drawer
            # identity and the success predicate use the saved drawer fixture.
            import re

            match = re.fullmatch(r"(?:Close|Open) the (left|right) drawer\.", episode_meta["lang"])
            if match is None:
                raise ValueError("Unexpected source drawer language")
            raw.drawer_side = match.group(1)
        if robot != "PandaOmron":
            from .robots import enforce_reference_state

            enforce_reference_state(raw, spec)
            raw._standready_embodiment_spec = spec
        if (raw.layout_id, raw.style_id) != (layout, style):
            raise RuntimeError("Environment changed layout/style")
        return EpisodeEnv(raw)
    except BaseException:
        raw.close()
        raise


def refresh(env):
    raw = env.env
    raw.sim.forward()
    robot = raw.robots[0]
    robot.composite_controller.update_state()
    for key, ctrl in robot.part_controllers.items():
        if key == "right" and hasattr(ctrl, "update_initial_joints"):
            ctrl.update_initial_joints(raw.sim.data.qpos[ctrl.qpos_index].copy())
        if key == "right" and hasattr(ctrl, "reset_goal"):
            ctrl.reset_goal()
    return env.get_observation()


def scene_signature(raw):
    fixtures = {
        name: {
            "class": type(fixture).__name__,
            "pos": np.asarray(fixture.pos).tolist(),
            "rot": float(fixture.rot) if hasattr(fixture, "rot") else None,
        }
        for name, fixture in raw.fixtures.items()
    }
    joints = {}
    for jid in range(raw.sim.model.njnt):
        name = raw.sim.model.joint_id2name(jid)
        if name and not name.startswith(("robot0_", "mobilebase0_", "gripper0_")):
            start = int(raw.sim.model.jnt_qposadr[jid])
            end = (
                int(raw.sim.model.jnt_qposadr[jid + 1])
                if jid + 1 < raw.sim.model.njnt
                else raw.sim.model.nq
            )
            joints[name] = np.asarray(raw.sim.data.qpos[start:end]).tolist()
    return {
        "fixtures": fixtures,
        "non_robot_joint_qpos": joints,
        "prompt": raw.get_ep_meta().get("lang"),
    }


def restore_scene_joints(raw, reference):
    """Copy named fixture/object qpos only, never another robot's state."""
    current = scene_signature(raw)
    if current["fixtures"] != reference["fixtures"] or current["prompt"] != reference["prompt"]:
        raise RuntimeError("fixture geometry or task target differs from Panda")
    if current["non_robot_joint_qpos"].keys() != reference["non_robot_joint_qpos"].keys():
        raise RuntimeError("fixture/object joint names differ from Panda")
    max_difference = 0.0
    changed = []
    for name, values in reference["non_robot_joint_qpos"].items():
        jid = raw.sim.model.joint_name2id(name)
        start = int(raw.sim.model.jnt_qposadr[jid])
        end = (
            int(raw.sim.model.jnt_qposadr[jid + 1])
            if jid + 1 < raw.sim.model.njnt
            else raw.sim.model.nq
        )
        old = np.asarray(raw.sim.data.qpos[start:end]).copy()
        if len(values) != end - start:
            raise RuntimeError("fixture/object joint dimension differs: " + name)
        difference = float(np.max(np.abs(old - np.asarray(values))))
        max_difference = max(max_difference, difference)
        if difference:
            changed.append(name)
        raw.sim.data.qpos[start:end] = values
    raw.sim.data.qvel[:] = 0
    raw.sim.forward()
    return {
        "restored_joint_count": len(changed),
        "maximum_pre_restore_qpos_difference": max_difference,
    }


def robot_contacts(env, self_only=False):
    records = []

    def isrobot(name):
        return bool(name and name.startswith(("robot0_", "gripper0_", "mobilebase0_")))

    for contact in env.sim.data.contact[: env.sim.data.ncon]:
        if contact.dist >= -0.0001:
            continue
        names = [env.sim.model.geom_id2name(int(idx)) for idx in [contact.geom1, contact.geom2]]
        if (
            all(isrobot(name) for name in names)
            if self_only
            else any(isrobot(name) for name in names)
        ):
            records.append({"geoms": names, "distance_m": float(contact.dist)})
    return records


def nonrobot_ids(raw):
    m = raw.sim.model
    robot = set()
    for i in range(1, m.nbody):
        if (m.body_id2name(i) or "").startswith(("robot0", "mobilebase0", "gripper0")) or int(
            m.body_parentid[i]
        ) in robot:
            robot.add(i)
    return {m.body_id2name(i): i for i in range(1, m.nbody) if i not in robot}


def nonrobot_bodies(raw):
    return {name: raw.sim.data.body_xpos[i].copy() for name, i in nonrobot_ids(raw).items()}


def restore_scene_geometry(raw, reference):
    # Episode metadata omits randomized static countertop appliance placements.
    # Restore named compiled scene body transforms from the source XML as well.
    src = nonrobot_ids(reference)
    dst = nonrobot_ids(raw)
    if set(src) != set(dst):
        raise ValueError(f"Non-robot body identity mismatch: {set(src) ^ set(dst)}")
    for name, i in dst.items():
        raw.sim.model.body_pos[i] = reference.sim.model.body_pos[src[name]]
        raw.sim.model.body_quat[i] = reference.sim.model.body_quat[src[name]]
    raw.sim.forward()
    sm, dm = reference.sim.model, raw.sim.model
    sg = {
        sm.geom_id2name(i): i
        for i in range(sm.ngeom)
        if int(sm.geom_bodyid[i]) in set(src.values())
    }
    dg = {
        dm.geom_id2name(i): i
        for i in range(dm.ngeom)
        if int(dm.geom_bodyid[i]) in set(dst.values())
    }
    if set(sg) != set(dg):
        raise ValueError("Scene geom identity mismatch")
    for name, i in dg.items():
        j = sg[name]
        if dm.geom_type[i] != sm.geom_type[j]:
            raise ValueError(f"Scene geom type differs {name}")
        for key in [
            "geom_size",
            "geom_pos",
            "geom_quat",
            "geom_friction",
            "geom_solref",
            "geom_solimp",
        ]:
            getattr(dm, key)[i] = getattr(sm, key)[j]
        if int(dm.geom_type[i]) == 7:
            a, b = int(dm.geom_dataid[i]), int(sm.geom_dataid[j])
            na, nb = int(dm.mesh_vertnum[a]), int(sm.mesh_vertnum[b])
            va, vb = int(dm.mesh_vertadr[a]), int(sm.mesh_vertadr[b])
            if na != nb or not np.allclose(
                dm.mesh_vert[va : va + na], sm.mesh_vert[vb : vb + nb], atol=1e-6, rtol=0
            ):
                raise ValueError(f"Scene mesh asset differs {name}")
    import mujoco

    qpos = raw.sim.data.qpos.copy()
    qvel = raw.sim.data.qvel.copy()
    saved_time = raw.sim.data.time
    mujoco.mj_setConst(dm._model, raw.sim.data._data)
    raw.sim.data.qpos[:] = qpos
    raw.sim.data.qvel[:] = qvel
    raw.sim.data.time = saved_time
    raw.sim.forward()


def robot_velocity_indices(raw):
    model = raw.sim.model
    indices = []
    for joint in range(model.njnt):
        name = model.joint_id2name(joint) or ""
        if not name.startswith(("robot0_", "mobilebase0_", "gripper0_")):
            continue
        start = int(model.jnt_dofadr[joint])
        end = int(model.jnt_dofadr[joint + 1]) if joint + 1 < model.njnt else model.nv
        indices.extend(range(start, end))
    return np.asarray(indices, dtype=int)


def synchronize_controllers(raw):
    comp = raw.robots[0].composite_controller
    comp.update_state()
    for arm in comp.arms:
        ctrl = comp.part_controllers[arm]
        ctrl.update_initial_joints(raw.sim.data.qpos[ctrl.qpos_index].copy())
        ctrl.update(force=True)
    # OSC.reset_goal stores world coordinates even for base-frame input.
    # A zero achieved-mode action sets both goals in the configured input frame.
    neutral = np.zeros(raw.action_dim)
    neutral[-1] = -1
    comp.set_goal(neutral)


@contextmanager
def episode(row, arm, directory, horizon):
    """Use a frozen reference when provided, or generate a seeded kitchen."""
    import torch

    seed = row["episode_seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    args = (row["task"], row["layout"], row["style"], seed)
    meta = None
    start = None
    if directory is not None:
        source = directory / "reference"
        reference = json.loads((source / "reference.json").read_text())
        meta = reference["episode_meta"]
        start = json.loads((directory / "result.json").read_text())["navigation_start"]
    with closing(make_env(*args, horizon=horizon, episode_meta=meta)) as ref:
        raw = ref.env
        if directory is not None:
            with np.load(source / "physics_initial.npz") as saved:
                raw.sim.data.qpos[:] = saved["qpos"]
                raw.sim.data.qvel[:] = saved["qvel"]
            raw.sim.forward()
            if not np.allclose(pose(raw), reference["base_world_se2"], rtol=0, atol=1e-6):
                raise ValueError("Restored base pose differs from the reference")
        else:
            meta = raw.get_ep_meta()
        yaw = pose(raw)[2]
        set_arm(raw, "Panda")
        refresh(ref)
        scene = scene_signature(raw)
        # Keep reference physics but release its EGL context before creating the arm scene.
        context = raw.sim._render_context_offscreen
        if context is not None:
            context.gl_ctx.make_current()
            raw.sim._render_context_offscreen = None
            del context
            gc.collect()
        env = make_env(*args, horizon=horizon, robot=arm + "OmronT0", episode_meta=meta)
        try:
            restore_scene_joints(env.env, scene)
            restore_scene_geometry(env.env, raw)
            expected = nonrobot_bodies(raw)
            actual = nonrobot_bodies(env.env)
            if expected.keys() != actual.keys() or any(
                np.linalg.norm(actual[k] - p) > 1e-5 for k, p in expected.items()
            ):
                raise RuntimeError("Scene bodies differ across arms")
            set_arm(env.env, arm)
            if start is not None:
                teleport(env.env, start)
            refresh(env)
            if scene_signature(env.env) != scene:
                raise RuntimeError("Scene changed during arm initialization")
        except BaseException:
            env.close()
            raise
    with closing(env):
        renderer = env.env.sim._render_context_offscreen
        renderer.gl_ctx.make_current()
        renderer.update_offscreen_size(640, 640)
        yield env, float(yaw)


def place(env, target):
    raw = env.env
    before = scene_signature(raw)
    time = raw.sim.data.time
    teleport(raw, target)
    refresh(env)
    ids = robot_velocity_indices(raw)
    raw.sim.data.qvel[ids] = 0
    raw.sim.data.qacc_warmstart[ids] = 0
    raw.sim.forward()
    synchronize_controllers(raw)
    refresh(env)
    if time != raw.sim.data.time or before != scene_signature(raw):
        raise RuntimeError("Direct placement changed the scene or advanced simulation")
