"""Read schema-3 fixed labels and only the input fields of schema-2 observations."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from torch.nn.utils.rnn import pad_sequence
from utils.geometry import tensorize_robot_geometry
from model.qformer import load_processor, preprocess_image_text, processor_hashes


SOURCE_KEYS = ('source_pixels', 'source_input_ids', 'source_attention_mask')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def stable_seed(seed, sample_id, epoch):
    return int.from_bytes(hashlib.sha256(f'{seed}|{sample_id}|{epoch}'.encode()).digest()[:8], 'little')


class StandReadyDataset(Dataset):
    def __init__(self, root, split='train', global_num_points=16384, floor_num_points=8192,
                 seed=42, max_sources=0, sample_ids=None, max_joints=7, verify_hashes=True,
                 random_subsample=True, *, qformer_config):
        self.root = Path(root).resolve()
        self.split, self.seed = split, int(seed)
        # Persistent workers must see new epochs for deterministic subsampling.
        # A plain Python int would stay at the epoch when workers were forked.
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.global_points, self.floor_points = int(global_num_points), int(floor_num_points)
        if min(self.global_points, self.floor_points) < 128:
            raise ValueError('PointNet++ needs at least 128 points per branch')
        self.verify_hashes, self.random_subsample = verify_hashes, random_subsample
        self._checked = set()
        manifest = json.loads((self.root / 'dataset_manifest.json').read_text())
        ready = json.loads((self.root / 'READY.json').read_text())
        protocol = json.loads((self.root / 'protocol.json').read_text())
        validation = json.loads((self.root / 'validation.json').read_text())
        if (ready.get('state') != 'dataset_ready' or not ready.get('full_dataset_ready')
                or validation.get('state') != 'dataset_labels_verified'):
            raise ValueError('A published full schema-3 dataset is required')
        # The kind string is part of the immutable schema-3 data protocol.
        requirements = dict(schema_version=3, kind='offline_refined_structure_fk',
            base_frame='mobilebase0_base', eef_reference_policy='fixed_actual_task_episode',
            stance_policy='per_robot_offline_optimized_fixed_yaw', eef_steps=16,
            position_normalization='metric_base_frame_position_div_scene_scale',
            rotation6d='first_rotation_column_xyz_then_second_column_xyz')
        if any(protocol.get(key) != value for key, value in requirements.items()):
            raise ValueError('Unexpected frame, normalization or supervision protocol')
        for name, expected in [('dataset_manifest.json', ready['manifest_sha256']),
                               ('validation.json', ready['validation_sha256']),
                               ('protocol.json', manifest['protocol_sha256']),
                               ('robot_geometry.json', manifest['robot_geometry_sha256']),
                               (split + '.jsonl', manifest['split_sha256'][split])]:
            if sha256(self.root / name) != expected:
                raise ValueError('Release hash differs: ' + name)
        self.protocol_hash = manifest['protocol_sha256']
        self.robots = list(protocol['robots'])
        if self.robots != ['Panda', 'Kinova3', 'UR5e']:
            raise ValueError('Current paired release has unexpected robot order')
        self.bank = tensorize_robot_geometry(self.root / 'robot_geometry.json', self.robots, max_joints)
        audited = [json.loads(line) for line in (self.root / (split + '.jsonl')).read_text().splitlines() if line]
        self.all_invalid_sources = sum(not any(r['valid_arms']) for r in audited)
        self.records = [r for r in audited if any(r['valid_arms'])]
        if sample_ids:
            requested = set(sample_ids)
            self.records = [r for r in self.records if r['sample_id'] in requested]
            if len(self.records) != len(requested):
                raise ValueError('Requested source is missing or has no valid arm label')
        if max_sources > 0:
            self.records = self.records[:max_sources]
        if not self.records:
            raise ValueError('No valid observations in split/selection')
        self.task_arm_counts = Counter()
        for r in self.records:
            for arm, valid in zip(self.robots, r['valid_arms']):
                if valid:
                    self.task_arm_counts[r['task'], arm] += 1
        self.signature = dict(protocol_hash=self.protocol_hash,
            release_manifest_sha256=ready['manifest_sha256'], split_manifest_sha256=manifest['split_sha256'][split],
            robot_geometry_sha256=manifest['robot_geometry_sha256'], max_joints=max_joints,
            selected_source_ids_sha256=hashlib.sha256('\n'.join(r['sample_id'] for r in self.records).encode()).hexdigest(),
            audited_sources=len(audited), excluded_all_invalid_sources=self.all_invalid_sources,
            sources=len(self.records), valid_arm_labels=sum(sum(r['valid_arms']) for r in self.records))
        self.qformer_config = dict(qformer_config)
        self._processor = None
        self.signature['online_inputs'] = dict(rgb='verified_source_record.image_bytes_or_manifest_rgb.png',
            instruction='verified_source_record.instruction', max_text_length=self.qformer_config['max_text_length'],
            processor_sha256=processor_hashes(self.qformer_config['processor_path']))

    @property
    def epoch(self):
        return int(self._epoch.item())

    def set_epoch(self, epoch):
        self._epoch.fill_(int(epoch))

    def __len__(self):
        return len(self.records)

    def sample_indices(self, n, k, rng, required=()):
        if n <= 0:
            raise ValueError('Empty point cloud')
        required = np.unique(np.asarray(required, dtype=np.int64))
        if np.any(required < 0) or np.any(required >= n) or len(required) > k:
            raise ValueError('Cannot preserve valid teacher peaks')
        random = self.split == 'train' and self.random_subsample
        if n >= k:
            rest = np.setdiff1d(np.arange(n), required, assume_unique=True)
            need = k - len(required)
            selected = (rng.choice(rest, need, replace=False) if random else
                        rest[np.linspace(0, len(rest) - 1, need).astype(int)] if need else np.empty(0, dtype=int))
            return np.r_[required, selected].astype(np.int64), np.ones(k, np.float32)
        padding = rng.choice(n, k - n, replace=True) if random else np.arange(k - n) % n
        return np.r_[np.arange(n), padding].astype(np.int64), np.r_[np.ones(n), np.zeros(k - n)].astype(np.float32)

    def _verify_once(self, path, expected):
        key = (str(path), expected)
        if self.verify_hashes and key not in self._checked:
            if sha256(path) != expected:
                raise ValueError('Record changed: ' + str(path))
            self._checked.add(key)

    def input_path(self, value):
        """Resolve source records relative to a relocated release without changing its hashed indices."""
        path = Path(value)
        if 'inputs' in path.parts:
            return self.root.joinpath(*path.parts[path.parts.index('inputs') :])
        if path.is_absolute():
            raise ValueError(f'Expected a dataset inputs/ path, got {path}')
        return self.root / path

    def __getitem__(self, index):
        row = self.records[index]
        sid, task = row['sample_id'], row['task']
        target = self.root / row['relative_path']
        source = self.input_path(row['source_record_path'])
        self._verify_once(target, row['sha256'])
        self._verify_once(source, row['source_record_sha256'])
        rng = np.random.default_rng(stable_seed(self.seed, sid, self.epoch if self.split == 'train' else 0))
        with np.load(target, allow_pickle=False) as gt, np.load(source, allow_pickle=False) as obs:
            if not bool(gt['complete']) or str(gt['sample_id']) != sid or str(obs['sample_id']) != sid:
                raise ValueError('Record/source pairing differs')
            if gt['robot_order'].tolist() != self.robots:
                raise ValueError('Target robot order differs')
            valid = gt['label_valid'].astype(bool)
            if valid.tolist() != row['valid_arms']:
                raise ValueError('Target and manifest validity differ')
            frame_mask = gt['eef_frame_valid'].astype(bool) & valid[:, None]
            if frame_mask.sum(1).tolist() != row['eef_valid_frames']:
                raise ValueError('Frame masks differ from manifest')
            if not np.array_equal(gt['robot_joint_mask'], self.bank['robot_joint_mask'].numpy()):
                raise ValueError('Joint ordering/mask differs')
            score = gt['affordance_gt']
            peak = np.where(valid, score.argmax(axis=1), -1)
            gids, _ = self.sample_indices(len(obs['global_xyz']), self.global_points, rng)
            fids, fmask = self.sample_indices(len(obs['pts_cam']), self.floor_points, rng, peak[valid])
            scale = float(obs['scene_scale'])
            if not np.isfinite(scale) or scale <= 0 or abs(scale - float(gt['scene_scale'])) > 1e-5:
                raise ValueError('Invalid or mismatched scene scale')
            centroid = obs['scene_centroid_cam']
            global_pc = np.c_[(obs['global_xyz'][gids] - centroid) / scale, obs['global_rgb'][gids]]
            floor_pc = np.c_[(obs['pts_cam'][fids] - centroid) / scale, obs['floor_rgb'][fids]]
            mapped = np.array([np.flatnonzero(fids == p)[0] if p >= 0 else -1 for p in peak])
            result = dict(global_pc=torch.from_numpy(global_pc.T.astype(np.float32).copy()),
                floor_pc=torch.from_numpy(floor_pc.T.astype(np.float32).copy()),
                floor_mask=torch.from_numpy(fmask),
                floor_world_xy=torch.from_numpy(obs['world_xy'][fids].astype(np.float32)),
                scene_scale=torch.tensor(scale, dtype=torch.float32),
                label_valid=torch.from_numpy(valid),
                T_world_base=torch.from_numpy(gt['T_world_base'].astype(np.float32)),
                sample_id=sid, task_name=task, instruction=str(obs['instruction']), robot_names=self.robots)
            for key in ('affordance_gt', 'cos_theta_gt', 'sin_theta_gt', 'angle_valid_gt'):
                value = gt[key][:, fids].astype(np.float32).copy()
                value[:, fmask == 0] = 0
                result[key] = torch.from_numpy(value)
            for arm in np.flatnonzero(valid):
                if result['affordance_gt'][arm, mapped[arm]] < .1 or result['angle_valid_gt'][arm, mapped[arm]] != 1:
                    raise ValueError('Valid target peak was dropped')
        result['robot_structure'] = self.bank['robot_structure']
        result['robot_token_mask'] = self.bank['robot_token_mask']
        total, groups = sum(self.task_arm_counts.values()), len(self.task_arm_counts)
        result['task_arm_loss_weight'] = torch.tensor([
            total / (groups * self.task_arm_counts[task, arm]) if good else 0.
            for arm, good in zip(self.robots, valid)], dtype=torch.float32)
        if self._processor is None:
            self._processor = load_processor(self.qformer_config['processor_path'])
        image_bytes = self._rgb_bytes(index)
        pixels, ids, mask = preprocess_image_text(self._processor, image_bytes, result['instruction'],
                                                self.qformer_config['max_text_length'])
        result.update(source_pixels=pixels, source_input_ids=ids, source_attention_mask=mask)
        return result

    def _rgb_bytes(self, index):
        row = self.records[index]
        with np.load(self.input_path(row['source_record_path']), allow_pickle=False) as source:
            if 'image_bytes' in source.files:
                encoded = source['image_bytes']
                if encoded.dtype != np.uint8 or encoded.ndim != 1 or encoded.size == 0:
                    raise ValueError('image_bytes must be a nonempty uint8 vector')
                value = encoded.tobytes()
            else:
                # Some published inputs keep RGB beside the raw observation.
                if not row.get('raw_observation_path'):
                    raise FileNotFoundError('Online training needs image_bytes or raw_observation_path/rgb.png: ' + row['sample_id'])
                if not row.get('rgb_sha256'):
                    raise ValueError('External RGB requires manifest rgb_sha256: ' + row['sample_id'])
                raw = Path(row['raw_observation_path'])
                if 'observations' in raw.parts:
                    raw = Path(*raw.parts[raw.parts.index('observations'):])
                if raw.is_absolute():
                    raise ValueError('Expected a relative or observations/ RGB path')
                value = (self.root / raw / 'rgb.png').read_bytes()
        if row.get('rgb_sha256') and hashlib.sha256(value).hexdigest() != row['rgb_sha256']:
            raise ValueError('RGB SHA256 differs from manifest: ' + row['sample_id'])
        return value


def collate_observations(items):
    """Keep source observations paired, dropping invalid arms before batch normalization."""
    arms = len(items[0]['robot_names'])
    shared = ('global_pc', 'floor_pc', 'floor_mask', 'floor_world_xy', 'scene_scale')
    arm = ('label_valid', 'T_world_base', 'affordance_gt', 'cos_theta_gt', 'sin_theta_gt',
           'angle_valid_gt', 'task_arm_loss_weight', 'robot_structure', 'robot_token_mask')
    result = {key: torch.stack([item[key] for item in items]).repeat_interleave(arms, 0) for key in shared}
    for key in arm:
        value = torch.stack([item[key] for item in items])
        result[key] = value.reshape(-1, *value.shape[2:])
    for key in ('sample_id', 'task_name'):
        result[key] = [item[key] for item in items for _ in range(arms)]
    result['robot_name'] = [name for item in items for name in item['robot_names']]
    valid = result['label_valid'].bool()
    chosen = valid.nonzero(as_tuple=True)[0].tolist()
    if not chosen:
        raise ValueError('All-invalid observations must be excluded before sampling')
    for key, value in list(result.items()):
        if isinstance(value, torch.Tensor):
            result[key] = value[valid]
        elif isinstance(value, list):
            result[key] = [value[i] for i in chosen]
    result['source_count'] = len(items)
    result['discarded_invalid_arms'] = len(valid) - len(chosen)
    result['source_pixels'] = torch.stack([item['source_pixels'] for item in items])
    result['source_input_ids'] = pad_sequence([item['source_input_ids'] for item in items], batch_first=True, padding_value=0)
    result['source_attention_mask'] = pad_sequence([item['source_attention_mask'] for item in items], batch_first=True, padding_value=0)
    result['arm_to_source'] = torch.arange(len(items)).repeat_interleave(arms)[valid]
    return result


def split_sources(batch, maximum):
    count = int(batch['source_count'])
    maximum = int(maximum) or count
    if maximum < 1:
        raise ValueError('micro_batch_sources must be nonnegative')
    mapping = batch['arm_to_source']
    for start in range(0, count, maximum):
        end = min(start + maximum, count)
        chosen = ((mapping >= start) & (mapping < end)).nonzero(as_tuple=True)[0]
        indices = chosen.tolist()
        part = {}
        for key, value in batch.items():
            if key in SOURCE_KEYS:
                part[key] = value[start:end]
            elif isinstance(value, torch.Tensor):
                part[key] = value.index_select(0, chosen)
            elif isinstance(value, list):
                part[key] = [value[i] for i in indices]
            else:
                part[key] = value
        part['arm_to_source'] = part['arm_to_source'] - start
        part['source_count'] = end - start
        part['discarded_invalid_arms'] = 3 * (end - start) - len(indices)
        yield part
