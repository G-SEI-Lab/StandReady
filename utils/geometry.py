"""Static robot geometry for the standing predictor.

World base poses and IK seeds are deliberately excluded from network inputs.
Features per joint/TCP: translation(3), rotation columns(6), anchor(3), axis(3),
limits/pi(2), limited(1), TCP flag(1). Lengths remain in metres until encoding.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

STRUCTURE_FEATURE_DIM = 19


def tensorize_robot_geometry(geometry, robot_order=None, max_joints=7, dtype=torch.float32):
    if isinstance(geometry, (str, Path)):
        geometry = json.loads(Path(geometry).read_text())
    names = list(robot_order or geometry)
    banks = []
    for name in names:
        description = geometry[name]
        if description.get('base_frame') != 'mobilebase0_base':
            raise ValueError('Robot geometry must use mobilebase0_base: ' + name)
        c = description['chain']
        n = len(c['axes'])
        if not 0 < n <= max_joints:
            raise ValueError('Unsupported joint count: ' + name)
        fixed = np.repeat(np.eye(4)[None], max_joints, axis=0)
        anchors = np.zeros((max_joints, 3))
        axes = np.zeros((max_joints, 3))
        limits = np.zeros((max_joints, 2))
        limited = np.zeros(max_joints, dtype=bool)
        joint_mask = np.arange(max_joints) < n
        fixed[:n] = np.asarray(c['fixed'])
        anchors[:n] = np.asarray(c['anchors'])
        axes[:n] = np.asarray(c['axes'])
        limited[:n] = np.asarray(c['limited'], bool)
        raw_limits = np.asarray(c['limits'], dtype=float)
        if raw_limits.shape != (n, 2):
            raise ValueError('Joint limits have wrong shape: ' + name)
        if not np.isfinite(raw_limits[limited[:n]]).all():
            raise ValueError('Limited joints require finite bounds: ' + name)
        if np.any(raw_limits[limited[:n], 1] <= raw_limits[limited[:n], 0]):
            raise ValueError('Invalid joint bounds: ' + name)
        # Continuous joints use a finite canonical descriptor; no infinite features.
        limits[:n] = np.where(limited[:n, None], raw_limits, [-math.pi, math.pi])
        tcp = np.asarray(c['tcp'], dtype=float)
        if tcp.shape != (4, 4) or not np.isfinite(tcp).all():
            raise ValueError('Invalid TCP transform: ' + name)
        for value in (fixed, anchors, axes):
            if not np.isfinite(value).all():
                raise ValueError('Nonfinite chain geometry: ' + name)
        np.testing.assert_allclose(np.linalg.norm(axes[:n], axis=-1), 1., atol=1e-6)
        for transform in [*fixed[:n], tcp]:
            np.testing.assert_allclose(transform[3], [0, 0, 0, 1], atol=1e-6)
            rotation = transform[:3, :3]
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            np.testing.assert_allclose(np.linalg.det(rotation), 1., atol=1e-6)
        features = np.zeros((max_joints + 1, STRUCTURE_FEATURE_DIM))
        for i in range(n):
            features[i] = np.r_[fixed[i, :3, 3], fixed[i, :3, :2].T.reshape(6),
                                anchors[i], axes[i], limits[i] / math.pi, limited[i], 0.]
        features[-1, :9] = np.r_[tcp[:3, 3], tcp[:3, :2].T.reshape(6)]
        features[-1, -1] = 1.
        token_mask = np.r_[joint_mask, True]
        banks.append(dict(robot_structure=features, robot_token_mask=token_mask,
                          robot_joint_mask=joint_mask))
    return {key: torch.as_tensor(np.stack([b[key] for b in banks]),
            dtype=torch.bool if np.asarray(banks[0][key]).dtype == bool else dtype)
            for key in banks[0]}
