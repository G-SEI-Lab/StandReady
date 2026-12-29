from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import yaml

DEFAULT_EMBODIMENT_CONFIG = Path(__file__).with_name("robots.yaml")
_REGISTERED = {}
ACTION_ORDER = ["right", "right_gripper", "base", "torso"]


def canonical_spec(spec):
    required = {"name", "arm", "base", "gripper", "torso_qpos", "init_arm_qpos"}
    if not isinstance(spec, Mapping) or not required <= set(spec):
        raise ValueError(f"Embodiment requires {sorted(required)}")
    result = {key: copy.deepcopy(spec[key]) for key in sorted(required)}
    if result["base"] != "OmronMobileBase" or result["gripper"] != "PandaGripper":
        raise ValueError("The T0 protocol requires OmronMobileBase and PandaGripper")
    result["torso_qpos"] = float(result["torso_qpos"])
    result["init_arm_qpos"] = np.asarray(result["init_arm_qpos"], dtype=float).tolist()
    if not np.isfinite(result["torso_qpos"]) or not np.isfinite(result["init_arm_qpos"]).all():
        raise ValueError("Nonfinite embodiment reset state")
    return result


def spec_sha256(spec):
    return hashlib.sha256(
        json.dumps(canonical_spec(spec), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def load_embodiment(name, config_path=DEFAULT_EMBODIMENT_CONFIG):
    with Path(config_path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if config.get("version") != 1:
        raise ValueError("Unsupported embodiment schema")
    return canonical_spec({"name": str(name), **config["embodiments"][str(name)]})


def register_embodiment(spec):
    from robosuite.models.robots.robot_model import REGISTERED_ROBOTS
    from robosuite.utils.robot_composition_utils import create_composite_robot

    spec = canonical_spec(spec)
    name, digest = spec["name"], spec_sha256(spec)
    if name in _REGISTERED:
        if _REGISTERED[name] != digest:
            raise ValueError(f"Embodiment {name} was already registered with another definition")
        return
    if name in REGISTERED_ROBOTS:
        raise ValueError(f"Robot name {name} already exists outside the embodiment registry")
    cls = create_composite_robot(
        name=name, robot=spec["arm"], base=spec["base"], grippers=spec["gripper"]
    )
    if len(cls().init_qpos) != len(spec["init_arm_qpos"]):
        raise ValueError(f"Wrong arm reset dimension for {name}")
    cls.init_qpos = property(lambda self: np.asarray(spec["init_arm_qpos"], dtype=float).copy())
    cls.init_torso_qpos = property(lambda self: np.asarray([spec["torso_qpos"]], dtype=float))
    cls.base_xpos_offset = property(
        lambda self: {
            "bins": (-0.6, -0.1, 0),
            "empty": (-0.6, 0, 0),
            "table": lambda length: (-0.16 - length / 2, 0, 0),
        }
    )
    _REGISTERED[name] = digest


def arm_metadata(env, joint_names=None):
    model, robot = env.sim.model, env.robots[0]
    names = list(robot.robot_model.joints) if joint_names is None else list(joint_names)
    if names != list(robot.robot_model.joints):
        raise ValueError("Arm joint names/order must exactly match the robot model")
    ids = np.asarray([model.joint_name2id(name) for name in names], dtype=int)
    limited = np.asarray(model.jnt_limited[ids], dtype=bool)
    actual_ranges = np.asarray(model.jnt_range[ids], dtype=float).copy()
    sampling_ranges = actual_ranges.copy()
    sampling_ranges[~limited] = [-np.pi, np.pi]
    if not np.isfinite(sampling_ranges).all() or np.any(
        sampling_ranges[:, 1] <= sampling_ranges[:, 0]
    ):
        raise ValueError("Invalid limited joint range; no cross-robot fallback is allowed")
    solver_ranges = sampling_ranges.copy()
    solver_ranges[~limited] = [-np.inf, np.inf]
    return dict(
        joint_names=names,
        joint_ids=ids,
        qpos_indices=np.asarray(model.jnt_qposadr[ids], dtype=int),
        qvel_indices=np.asarray(model.jnt_dofadr[ids], dtype=int),
        joint_ranges=sampling_ranges,
        solver_ranges=solver_ranges,
        joint_limited=limited,
        model_joint_ranges=actual_ranges,
    )


def enforce_reference_state(env, spec):
    spec = canonical_spec(spec)
    robot = env.robots[0]
    arm = arm_metadata(env)
    env.sim.data.qpos[arm["qpos_indices"]] = spec["init_arm_qpos"]
    torso = np.asarray(robot._ref_torso_joint_pos_indexes, dtype=int)
    if len(torso) != 1:
        raise ValueError("Expected exactly one Omron torso joint")
    env.sim.data.qpos[torso] = spec["torso_qpos"]
    env.sim.data.qvel[:] = 0
    env.sim.forward()


REST_POSES = {
    "Kinova3": [
        0,
        -1.0396097881649766,
        0,
        1.9387362796136443,
        0,
        0.8347370387360269,
        -1.5707963267948966,
    ],
    "UR5e": [
        0,
        -2.10345879951927,
        0.9010246832293176,
        1.3769670414893853,
        1.5707963267948966,
        1.5707963267948966,
    ],
}


def set_arm(raw, arm):
    if arm in REST_POSES:
        raw.sim.data.qpos[arm_metadata(raw)["qpos_indices"]] = REST_POSES[arm]
    else:
        enforce_reference_state(raw, load_embodiment("PandaOmronT0"))
    raw.sim.data.qvel[:] = 0
    raw.sim.data.ctrl[:] = 0
    raw.sim.data.qacc_warmstart[:] = 0
    raw.sim.forward()
