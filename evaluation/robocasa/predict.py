"""One StandReady prediction per observation. The benchmark uses only its XY."""

import io
from pathlib import Path

import numpy as np
import torch
from model import StandReady
from model.qformer import load_processor, preprocess_image_text
from omegaconf import OmegaConf
from PIL import Image
from utils.geometry import tensorize_robot_geometry

PROMPTS = {
    "CloseDrawer": "close the drawer that was opened.",
    "CloseMicrowave": "close the microwave door.",
    "TurnOnSinkFaucet": "turn on the sink faucet.",
}


def sample_indices(size, count):
    if size <= 0:
        raise ValueError("Empty point cloud")
    if size >= count:
        return np.linspace(0, size - 1, count).astype(np.int64)
    return np.arange(count) % size


class Predictor:
    def __init__(self, checkpoint, config, geometry=None, device="cuda"):
        cfg = OmegaConf.load(config)
        self.cfg = cfg
        self.device = device
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload["model"]
        if "qformer_adaptation" in payload and not any(k.startswith("predictor.") for k in state):
            state = {"predictor." + k: v for k, v in state.items()}
            state.update(
                {"encoder." + k: v for k, v in payload["qformer_adaptation"]["state"].items()}
            )
        self.model = StandReady(dict(cfg.model), dict(cfg.qformer))
        self.model.load_state_dict(state)
        self.model.eval().to(device)
        self.processor = load_processor(cfg.qformer.processor_path)
        self.geometry = (
            geometry
            or payload.get("robot_geometry")
            or Path(cfg.data.data_root) / "robot_geometry.json"
        )

    @torch.inference_mode()
    def predict(self, obs, arm, task, prompt):
        stream = io.BytesIO()
        Image.fromarray(obs.rgb).save(stream, format="PNG")
        pixels, ids, mask = preprocess_image_text(
            self.processor,
            stream.getvalue(),
            PROMPTS.get(task, prompt),
            self.cfg.qformer.max_text_length,
        )
        bank = tensorize_robot_geometry(self.geometry, [arm], self.cfg.model.max_joints)
        points = obs.global_points_cam
        center = points.mean(axis=0)
        scale = float(np.linalg.norm(points - center, axis=1).max())
        if not np.isfinite(scale) or scale < 1e-8:
            raise ValueError("Invalid scene scale")
        scene_idx = sample_indices(len(points), self.cfg.data.global_num_points)
        floor_idx = sample_indices(len(obs.floor_points_cam), self.cfg.data.floor_num_points)

        def cloud(xyz, rgb, index):
            normalized = (xyz[index] - center) / scale
            colors = rgb[index].astype(np.float32) / 255.0
            return torch.from_numpy(
                np.concatenate([normalized, colors], axis=1).T.copy()
            ).unsqueeze(0)

        inputs = dict(
            source_pixels=pixels[None],
            source_input_ids=ids[None],
            source_attention_mask=mask[None],
            arm_to_source=torch.tensor([0]),
            global_pc=cloud(points, obs.global_colors, scene_idx),
            floor_pc=cloud(obs.floor_points_cam, obs.floor_colors, floor_idx),
            robot_structure=bank["robot_structure"],
            robot_token_mask=bank["robot_token_mask"],
            scene_scale=torch.tensor([scale]),
        )
        outputs = self.model(**{k: v.to(self.device) for k, v in inputs.items()})
        scores = outputs["score_logits"].flatten().sigmoid()
        if not torch.isfinite(scores).all() or scores.numel() != len(floor_idx):
            raise ValueError("Invalid floor scores")
        best = int(scores.argmax())
        camera_point = obs.floor_points_cam[floor_idx[best]]
        transform = obs.T_camera_to_world
        world = transform[:3, :3] @ camera_point + transform[:3, 3]
        if not np.isfinite(world).all():
            raise ValueError("Invalid standing point")
        return world[:2].tolist(), float(scores[best])
