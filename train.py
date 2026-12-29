"""Train StandReady on paired observations and precomputed standing targets.

batch_size/eval_batch_size count global arm slots and must be divisible by 3*world_size.
Each Dataset item keeps the three arms together; invalid arms are removed by IO.
Online frozen vision, trainable 32 queries and all-linear Q-Former LoRA.
"""
from __future__ import annotations

import hashlib
from itertools import islice
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import time

import hydra
import numpy as np
from omegaconf import OmegaConf, DictConfig
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from dataset import StandReadyDataset, collate_observations, split_sources, sha256
from model import StandReady, model_inputs
from losses.affordance import (
    LOSS_KEYS, compute_losses, logical_denominators, loss_factors, micro_loss, normalize_unit_vector,
)
from utils import distributed


METRIC_KEYS = ('mse', 'log_mse', 'pearson_corr', 'sim', 'stance_error_m', 'angle_mae_deg')


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: DictConfig):
    """Warmup + cosine scheduler. Scheduler steps once per epoch."""
    warmup_epochs = int(cfg.get("warmup_epochs", 5))
    total_epochs = int(cfg.total_epoch)

    if total_epochs <= 0:
        raise ValueError(f"total_epoch must be positive, got {total_epochs}")

    warmup_epochs = min(warmup_epochs, max(total_epochs - 1, 0))

    if warmup_epochs > 0:
        return SequentialLR(
            optimizer,
            schedulers=[
                LinearLR(
                    optimizer,
                    start_factor=float(cfg.get("warmup_start_factor", 0.1)),
                    total_iters=warmup_epochs,
                ),
                CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, total_epochs - warmup_epochs),
                    eta_min=float(cfg.get("eta_min", 1e-6)),
                ),
            ],
            milestones=[warmup_epochs],
        )

    return CosineAnnealingLR(
        optimizer,
        T_max=max(1, total_epochs),
        eta_min=float(cfg.get("eta_min", 1e-6)),
    )


def build_model(cfg):
    return StandReady(OmegaConf.to_container(cfg.model, resolve=True),
                      OmegaConf.to_container(cfg.qformer, resolve=True))


def move_batch(batch, device):
    return {key: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


@torch.no_grad()
def sample_metrics(outputs, batch):
    prediction = torch.sigmoid(outputs['score_logits'].float().squeeze(-1))
    target = batch['affordance_gt'].float()
    mask = batch['floor_mask'].float()
    count = mask.sum(dim=1).clamp_min(1)
    mse = (((prediction - target) ** 2) * mask).sum(1) / count
    log_mse = (((torch.log1p(prediction) - torch.log1p(target)) ** 2) * mask).sum(1) / count
    pc = (prediction - (prediction * mask).sum(1, keepdim=True) / count[:, None]) * mask
    gc = (target - (target * mask).sum(1, keepdim=True) / count[:, None]) * mask
    norm = (pc.square().sum(1) * gc.square().sum(1)).sqrt()
    corr = (pc * gc).sum(1) / norm.clamp_min(1e-12)
    corr = torch.where(norm > 1e-12, corr.clamp(-1, 1), torch.full_like(corr, float('nan')))
    cosine_norm = ((prediction.square() * mask).sum(1) * (target.square() * mask).sum(1)).sqrt()
    sim = (prediction * target * mask).sum(1) / cosine_norm.clamp_min(1e-12)
    peak = prediction.masked_fill(mask <= 0, -torch.inf).argmax(1)
    rows = torch.arange(len(prediction), device=prediction.device)
    stance = (batch['floor_world_xy'][rows, peak] - batch['T_world_base'][:, :2, 3]).norm(dim=1)
    support = mask * batch['angle_valid_gt']
    direction_weight = target * support
    denom = direction_weight.sum(1).clamp_min(1e-8)
    cp = (outputs['cos_theta'].float().squeeze(-1) * direction_weight).sum(1) / denom
    sp = (outputs['sin_theta'].float().squeeze(-1) * direction_weight).sum(1) / denom
    magnitude = (cp.square() + sp.square()).sqrt()
    cp, sp = normalize_unit_vector(cp, sp)
    first = support.argmax(1)
    cg = batch['cos_theta_gt'][rows, first]
    sg = batch['sin_theta_gt'][rows, first]
    angle = torch.atan2(sp * cg - cp * sg, cp * cg + sp * sg).abs() * 180 / math.pi
    angle = torch.where(magnitude > 1e-8, angle, torch.full_like(angle, 90.))
    return torch.stack((mse, log_mse, corr, sim, stance, angle), dim=1).cpu().numpy()


class MetricLedger:
    """Reduce sums/counts, never rank averages or full pointwise prediction arrays."""
    def __init__(self):
        self.groups = {}
        self.loss_sums = dict.fromkeys(LOSS_KEYS, 0.)
        self.loss_counts = dict.fromkeys(LOSS_KEYS, 0.)
        self.sources = self.valid = self.discarded = 0

    def update(self, outputs, batch, losses, counts):
        values = sample_metrics(outputs, batch)
        for row, task, arm in zip(values, batch['task_name'], batch['robot_name']):
            group = self.groups.setdefault(task + '::' + arm, np.zeros((len(METRIC_KEYS), 2)))
            finite = np.isfinite(row)
            group[finite, 0] += row[finite]
            group[finite, 1] += 1
        for key, count in zip(LOSS_KEYS, counts):
            self.loss_sums[key] += float(losses[key].detach()) * count
            self.loss_counts[key] += count
        self.sources += batch['source_count']
        self.valid += len(batch['sample_id'])
        self.discarded += batch['discarded_invalid_arms']

    def compute(self, loss_cfg):
        partials = distributed.all_objects((self.groups, self.loss_sums, self.loss_counts,
                                             self.sources, self.valid, self.discarded))
        groups = {}
        sums = dict.fromkeys(LOSS_KEYS, 0.)
        counts = dict.fromkeys(LOSS_KEYS, 0.)
        sources = valid = discarded = 0
        for local, ls, lc, ns, nv, nd in partials:
            for name, matrix in local.items():
                groups.setdefault(name, np.zeros_like(matrix))[:] += matrix
            for key in LOSS_KEYS:
                sums[key] += ls[key]
                counts[key] += lc[key]
            sources += ns; valid += nv; discarded += nd
        detailed = {name: {key: float(matrix[i, 0] / matrix[i, 1]) if matrix[i, 1] else None
                           for i, key in enumerate(METRIC_KEYS)} for name, matrix in sorted(groups.items())}
        macro = {key: float(np.mean([r[key] for r in detailed.values() if r[key] is not None]))
                 if any(r[key] is not None for r in detailed.values()) else None for key in METRIC_KEYS}
        per_arm = {}
        for arm in sorted({name.split('::')[1] for name in groups}):
            per_arm[arm] = {}
            for i, key in enumerate(METRIC_KEYS):
                matrix = sum((m for name, m in groups.items() if name.endswith('::' + arm)),
                             np.zeros((len(METRIC_KEYS), 2)))
                per_arm[arm][key] = float(matrix[i, 0] / matrix[i, 1]) if matrix[i, 1] else None
        losses = {key: sums[key] / max(counts[key], 1.) for key in LOSS_KEYS}
        losses['loss'] = (losses['loss_score'] + float(loss_cfg.valid_weight) * losses['loss_valid']
                          + float(loss_cfg.angle_weight) * losses['loss_angle'])
        return dict(macro=macro, per_arm=per_arm, task_arm=detailed, losses=losses,
                    sources=sources, valid_arm_labels=valid, discarded_invalid_arms=discarded,
                    covered_task_arm_groups=len(detailed))


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state())


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    torch.cuda.set_rng_state(state['cuda'].cpu())


def setup_run(cfg, datasets):
    root = Path(cfg.save_dir) / cfg.exp_name
    source = Path(__file__).resolve().parent
    files = [source / name for name in (
        'train.py', 'train.sh', 'conf/standready.yaml', 'requirements.txt',
        'dataset.py',
    )]
    for package in ('model', 'losses', 'utils'):
        files.extend(sorted((source / package).glob('*.py')))
    source_hashes = {str(f.relative_to(source)): sha256(f) for f in files}
    debug = OmegaConf.to_container(cfg.debug, resolve=True)
    debug.pop('stop_after_epoch', None)
    recipe = dict(model=OmegaConf.to_container(cfg.model, resolve=True),
                  loss=OmegaConf.to_container(cfg.loss, resolve=True),
                  qformer=OmegaConf.to_container(cfg.qformer, resolve=True),
                  micro_batch_sources=cfg.micro_batch_sources,
                  train=datasets[0].signature, test=datasets[1].signature,
                  seed=cfg.seed, batch_size=cfg.batch_size, accum_steps=cfg.accum_steps,
                  world_size=distributed.world_size(),
                  deterministic_algorithms=cfg.deterministic_algorithms,
                  point_counts=[cfg.data.global_num_points, cfg.data.floor_num_points],
                  data_sampling=dict(random_subsample=cfg.data.random_subsample),
                  optimizer=dict(lr=cfg.lr, decay_rate=cfg.decay_rate, total_epoch=cfg.total_epoch,
                    warmup_epochs=cfg.warmup_epochs, warmup_start_factor=cfg.warmup_start_factor,
                    eta_min=cfg.eta_min, max_grad_norm=cfg.max_grad_norm, use_amp=cfg.use_amp),
                  distributed_options=dict(sync_batchnorm=cfg.distributed.sync_batchnorm,
                    find_unused_parameters=cfg.distributed.find_unused_parameters),
                  debug=debug, source_sha256=source_hashes)
    signature = object_hash(recipe)
    error = None
    if distributed.main_process():
        try:
            if not cfg.resume and root.exists() and any(root.iterdir()):
                raise FileExistsError('Experiment exists; choose a new exp_name or resume=true: ' + str(root))
            root.mkdir(parents=True, exist_ok=True)
            if cfg.resume:
                path = Path(cfg.resume_checkpoint_path) if cfg.resume_checkpoint_path else root / 'standready_latest.pt'
                if not path.is_file():
                    raise FileNotFoundError('Resume checkpoint missing: ' + str(path))
            else:
                atomic_json(root / 'provenance.json', dict(recipe=recipe, training_signature=signature,
                            initialization='standready_pretrained_queries_lora',
                            source_sha256=source_hashes))
                (root / 'config.yaml').write_text(OmegaConf.to_yaml(cfg, resolve=True))
                for original in files:
                    frozen = root / 'code' / original.relative_to(source)
                    frozen.parent.mkdir(parents=True, exist_ok=True)
                    frozen.write_bytes(original.read_bytes())
        except Exception as exception:
            error = str(exception)
    error = distributed.broadcast_object(error)
    if error:
        raise RuntimeError(error)
    return root, signature


def save_checkpoint(path, model, optimizer, scheduler, scaler, *, epoch, steps, best,
                    signature, cfg, metrics, states):
    temporary = path.with_name(path.name + '.tmp')
    torch.save(dict(model=distributed.unwrap(model).state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
                    total_steps=steps, best_macro_pearson_corr=best, training_signature=signature,
                    dataset_protocol_hash=metrics['dataset_protocol_hash'], rng_states=states,
                    cfg=OmegaConf.to_container(cfg, resolve=True), metrics=metrics,
                    model_initialization='random', kind='standready_online_query_lora',
                    qformer_adaptation=distributed.unwrap(model).encoder.adaptation()), temporary)
    os.replace(temporary, path)


def log_metrics(writer, run, record, cfg):
    scalars = {}
    for phase in ('train', 'val'):
        result = record[phase]
        for key, value in result['losses'].items():
            scalars[phase + '/' + key] = value
        for key, value in result['macro'].items():
            if value is not None and (phase == 'val' or key in ('mse', 'pearson_corr', 'sim')):
                scalars[phase + '/macro_' + key] = value
        if cfg.logging.wandb_per_arm and phase == 'val':
            for arm, values in result['per_arm'].items():
                for key, value in values.items():
                    if value is not None and key in ('mse', 'pearson_corr', 'sim', 'stance_error_m', 'angle_mae_deg'):
                        scalars[phase + '/' + arm + '/' + key] = value
        if cfg.logging.wandb_per_task_arm:
            for name, values in result['task_arm'].items():
                for key, value in values.items():
                    if value is not None:
                        scalars[phase + '/' + name.replace('::', '/') + '/' + key] = value
    scalars.update(epoch=record['epoch'] + 1, lr=record['lr'])
    for name, value in scalars.items():
        writer.add_scalar(name, value, record['total_steps'])
    writer.flush()
    if run:
        run.log(scalars, step=record['total_steps'])


def progress_postfix(ledger, loss_cfg, lr=None):
    """Rank-local running loss for display; global metrics are reduced at epoch end."""
    factors = loss_factors(loss_cfg)
    loss = sum(ledger.loss_sums[key] / max(ledger.loss_counts[key], 1.) * factor
               for key, factor in zip(LOSS_KEYS, factors))
    values = {'loss': f'{loss:.4f}'}
    if lr is not None:
        values['lr'] = f'{lr:.2e}'
    return values


def train_impl(cfg):
    if cfg.micro_batch_sources < 0:
        raise ValueError('micro_batch_sources must be nonnegative')
    if cfg.device == 'cpu':
        raise ValueError('PointNet++ training entry requires CUDA; select a CUDA device')
    seed_all(int(cfg.seed))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    device = torch.device('cuda', local_rank) if distributed.active() else torch.device(cfg.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    slots = distributed.local_batch_size(cfg.batch_size)
    eval_slots = distributed.local_batch_size(cfg.eval_batch_size)
    if slots % 3 or eval_slots % 3:
        raise ValueError('Global batch_size/eval_batch_size must be divisible by 3*DDP world_size (paired arms)')
    if cfg.accum_steps < 1 or cfg.num_workers < 0 or cfg.eval_num_workers < 0:
        raise ValueError('Invalid accumulation or DataLoader worker count')
    if cfg.logging.log_interval < 1:
        raise ValueError('logging.log_interval must be positive')
    if cfg.prefetch_factor < 1:
        raise ValueError('prefetch_factor must be positive')
    if cfg.worker_start_method not in ('forkserver', 'spawn'):
        raise ValueError('CUDA/NCCL workers require forkserver or spawn')
    if cfg.worker_start_method == 'forkserver':
        # Fork a clean CPU process, never a rank with CUDA/NCCL/pin-memory threads.
        # Workers re-import the main module; preload its CPU-only imports once
        # per rank instead of repeating them in every worker.
        multiprocessing.set_forkserver_preload(['torch', 'numpy', 'train'])
    datasets = [StandReadyDataset(cfg.data.data_root, split=split,
                qformer_config=OmegaConf.to_container(cfg.qformer, resolve=True),
                global_num_points=cfg.data.global_num_points, floor_num_points=cfg.data.floor_num_points,
                seed=cfg.seed, max_sources=cfg.debug.train_sources if split == 'train' else cfg.debug.eval_sources,
                sample_ids=cfg.data.train_sample_ids if split == 'train' else cfg.data.eval_sample_ids,
                max_joints=cfg.model.max_joints, verify_hashes=cfg.data.verify_hashes,
                random_subsample=cfg.data.random_subsample)
                for split in ('train', 'test')]
    root, signature = setup_run(cfg, datasets)
    sampler = DistributedSampler(datasets[0], num_replicas=distributed.world_size(), rank=distributed.rank(),
                                 shuffle=True, seed=int(cfg.seed), drop_last=True)
    def loader_options(workers):
        options = dict(num_workers=int(workers), pin_memory=cfg.pin_memory,
                       collate_fn=collate_observations)
        if workers:
            options.update(prefetch_factor=int(cfg.prefetch_factor),
                           persistent_workers=bool(cfg.persistent_workers),
                           multiprocessing_context=str(cfg.worker_start_method))
        return options

    train_loader = DataLoader(datasets[0], batch_size=slots // 3, sampler=sampler,
                drop_last=True, **loader_options(cfg.num_workers))
    eval_sampler = distributed.ExactEvalSampler(datasets[1])
    eval_loader = DataLoader(datasets[1], batch_size=eval_slots // 3, sampler=eval_sampler,
                drop_last=False, **loader_options(cfg.eval_num_workers))
    train_batches = min(len(train_loader), int(cfg.debug.max_train_batches)) if cfg.debug.max_train_batches else len(train_loader)
    eval_batches = min(len(eval_loader), int(cfg.debug.max_eval_batches)) if cfg.debug.max_eval_batches else len(eval_loader)
    if train_batches == 0:
        raise ValueError('No complete training batches; increase selected sources or lower global batch_size')
    model = build_model(cfg).to(device)
    model = distributed.wrap(model, cfg, device, sync_bn=True)
    optimizer = torch.optim.AdamW(distributed.unwrap(model).optimizer_groups(cfg))
    scheduler = build_scheduler(optimizer, cfg)
    scaler = GradScaler('cuda', enabled=bool(cfg.use_amp))
    start_epoch = steps = 0
    best = float('-inf')
    best_stance = float('inf')
    latest = root / 'standready_latest.pt'
    seed_all(int(cfg.seed) + distributed.rank())
    if cfg.resume:
        # Keep Adam's non-capturable step counters and RNG tensors on CPU.
        # load_state_dict moves momentum tensors to each parameter's device.
        checkpoint = torch.load(cfg.resume_checkpoint_path or latest, map_location='cpu', weights_only=False)
        if checkpoint.get('kind') != 'standready_online_query_lora' or checkpoint.get('training_signature') != signature:
            raise ValueError('Resume requires identical offline data, model, loss, batch and training budget')
        distributed.unwrap(model).load_state_dict(checkpoint['model'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        start_epoch = int(checkpoint['epoch']) + 1
        steps = int(checkpoint['total_steps'])
        best = float(checkpoint['best_macro_pearson_corr'])
        saved_stance = checkpoint['metrics'].get('best_macro_stance_error_m')
        best_stance = float(saved_stance) if saved_stance is not None else float('inf')
        restore_rng(checkpoint['rng_states'][distributed.rank()])
    writer = SummaryWriter(str(root / 'tensorboard')) if distributed.main_process() else distributed.NullWriter()
    run = None
    if distributed.main_process() and cfg.wandb.enabled:
        import wandb
        id_path = root / 'wandb_run_id.txt'
        run = wandb.init(project=cfg.wandb.project, entity=cfg.wandb.entity, name=cfg.exp_name,
                         id=id_path.read_text().strip() if cfg.resume and id_path.exists() else None,
                         resume='must' if cfg.resume and id_path.exists() else None,
                         mode=cfg.wandb.mode, dir=str(root), config=OmegaConf.to_container(cfg, resolve=True))
        id_path.write_text(run.id + '\n')
        atomic_json(root / 'wandb_run.json', dict(id=run.id, url=run.url, mode=cfg.wandb.mode,
                     project=cfg.wandb.project, entity=run.entity))
        run.log(dict(training_world_size=distributed.world_size(),
                     training_nominal_arm_batch=int(cfg.batch_size)*int(cfg.accum_steps)), step=steps)
    if distributed.main_process():
        tqdm.write(
            f'StandReady | GPUs={distributed.world_size()} | '
            f'trainable_params={sum(p.numel() for p in model.parameters() if p.requires_grad):,} | '
            f'global_batch={cfg.batch_size} | accum={cfg.accum_steps} | '
            f'observations/rank={slots // 3} | workers/rank={cfg.num_workers}/{cfg.eval_num_workers} | '
            f'train_labels={datasets[0].signature["valid_arm_labels"]:,} | '
            f'val_labels={datasets[1].signature["valid_arm_labels"]:,} | '
            f'start_epoch={start_epoch + 1}')
    try:
        for epoch in range(start_epoch, int(cfg.total_epoch)):
            started = time.monotonic()
            datasets[0].set_epoch(epoch)
            sampler.set_epoch(epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            ledger = MetricLedger()
            torch.cuda.reset_peak_memory_stats(device)
            train_started = previous_step_end = time.monotonic()
            first_batch_wait = steady_batch_wait = 0.
            with tqdm(islice(train_loader, train_batches), total=train_batches,
                      desc=f'Train {epoch + 1}/{cfg.total_epoch}', unit='batch',
                      dynamic_ncols=True, mininterval=1.,
                      disable=not distributed.main_process()) as train_progress:
                for i, cpu_batch in enumerate(train_progress):
                    wait = time.monotonic() - previous_step_end
                    if i == 0:
                        first_batch_wait = wait
                    else:
                        steady_batch_wait += wait
                    batch = move_batch(cpu_batch, device)
                    current_accum = min(int(cfg.accum_steps), train_batches - (i // cfg.accum_steps) * cfg.accum_steps)
                    synchronize = (i + 1) % cfg.accum_steps == 0 or i + 1 == train_batches
                    global_counts = distributed.sum_values(logical_denominators(batch))
                    chunks = list(split_sources(batch, cfg.micro_batch_sources))
                    finite_loss = True
                    for chunk_index, chunk in enumerate(chunks):
                        last_chunk = chunk_index + 1 == len(chunks)
                        with distributed.accumulation_context([model], synchronize=synchronize and last_chunk):
                            with autocast('cuda', enabled=bool(cfg.use_amp)):
                                outputs = model(**model_inputs(chunk))
                            losses, counts = compute_losses(outputs, chunk, cfg.loss)
                            total = micro_loss(losses, counts, global_counts, cfg.loss, distributed.world_size())
                            finite_loss = finite_loss and bool(torch.isfinite(total).all())
                            scaler.scale(total / current_accum).backward()
                        ledger.update(outputs, chunk, losses, counts)
                        del outputs, total, losses
                    if not distributed.globally_finite(finite_loss, device):
                        raise FloatingPointError('Nonfinite loss on at least one rank')
                    if synchronize:
                        scaler.unscale_(optimizer)
                        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                        if not distributed.globally_finite(bool(torch.isfinite(gradient_norm)), device):
                            raise FloatingPointError('Nonfinite gradient on at least one rank')
                        gradient_health = {}
                        encoder = distributed.unwrap(model).encoder
                        for name, params in [('queries', [encoder.query_tokens]),
                                             ('lora', [p for n, p in encoder.named_parameters() if 'lora_' in n and p.requires_grad])]:
                            grads = [p.grad.detach().float().square().sum() for p in params if p.grad is not None]
                            gradient_health['train_running/' + name + '_grad_norm'] = float(torch.stack(grads).sum().sqrt()) if grads else 0.
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        steps += 1
                    if distributed.main_process():
                        train_progress.set_postfix(
                            progress_postfix(ledger, cfg.loss, optimizer.param_groups[0]['lr']), refresh=False)
                    if run and synchronize and steps % int(cfg.logging.log_interval) == 0:
                        running = progress_postfix(ledger, cfg.loss)
                        run.log({'train_running/rank0_loss':float(running['loss']),
                                 'train_running/lr':float(optimizer.param_groups[0]['lr']),
                                 'train_running/epoch':epoch+1, **gradient_health,
                                 **{'train_running/lr_' + group['name']: group['lr'] for group in optimizer.param_groups}}, step=steps)
                    previous_step_end = time.monotonic()
            train_seconds = time.monotonic() - train_started
            train_metrics = ledger.compute(cfg.loss)
            model.eval()
            ledger = MetricLedger()
            eval_started = time.monotonic()
            # Bypass DDP forward: exact eval shards may contain unequal batch counts.
            with torch.inference_mode(), tqdm(islice(eval_loader, eval_batches), total=eval_batches,
                    desc=f'Val   {epoch + 1}/{cfg.total_epoch}', unit='batch',
                    dynamic_ncols=True, mininterval=1.,
                    disable=not distributed.main_process()) as eval_progress:
                for cpu_batch in eval_progress:
                    batch = move_batch(cpu_batch, device)
                    for chunk in split_sources(batch, cfg.micro_batch_sources):
                        with autocast('cuda', enabled=bool(cfg.use_amp)):
                            outputs = distributed.unwrap(model)(**model_inputs(chunk))
                        losses, counts = compute_losses(outputs, chunk, cfg.loss)
                        ledger.update(outputs, chunk, losses, counts)
                    if distributed.main_process():
                        eval_progress.set_postfix(progress_postfix(ledger, cfg.loss), refresh=False)
            eval_seconds = time.monotonic() - eval_started
            evaluation = ledger.compute(cfg.loss)
            lr_used = optimizer.param_groups[0]['lr']
            scheduler.step()
            score = evaluation['macro']['pearson_corr']
            better = score is not None and score > best
            if better:
                best = score
            stance = evaluation['macro']['stance_error_m']
            better_stance = stance is not None and stance < best_stance
            if better_stance: best_stance = stance
            memory = distributed.all_objects(torch.cuda.max_memory_allocated(device) / 2**30)
            performance = distributed.all_objects(dict(train_seconds=train_seconds,
                eval_seconds=eval_seconds, train_batches=train_batches, eval_batches=eval_batches,
                first_batch_wait_seconds=first_batch_wait,
                steady_batch_wait_seconds=steady_batch_wait,
                peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30))
            states = distributed.all_objects(rng_state())
            if distributed.main_process():
                record = dict(epoch=epoch, total_steps=steps, lr=lr_used,
                    dataset_protocol_hash=datasets[0].protocol_hash, train=train_metrics, val=evaluation,
                    gradient_health_rank0=gradient_health,
                    seconds=time.monotonic() - started, peak_allocated_gib_per_rank=memory,
                    performance_per_rank=performance,
                    best_macro_pearson_corr=best if math.isfinite(best) else None,
                    best_macro_stance_error_m=best_stance if math.isfinite(best_stance) else None)
                with (root / 'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                atomic_json(root / 'latest_metrics.json', record)
                save_checkpoint(latest, model, optimizer, scheduler, scaler, epoch=epoch, steps=steps,
                                best=best, signature=signature, cfg=cfg, metrics=record, states=states)
                if better:
                    save_checkpoint(root / 'standready_best_macro_pearson.pt', model, optimizer, scheduler,
                                    scaler, epoch=epoch, steps=steps, best=best, signature=signature,
                                    cfg=cfg, metrics=record, states=states)
                if better_stance:
                    save_checkpoint(root / 'standready_best_macro_stance.pt', model, optimizer, scheduler,
                                    scaler, epoch=epoch, steps=steps, best=best, signature=signature,
                                    cfg=cfg, metrics=record, states=states)
                log_metrics(writer, run, record, cfg)
                summary = ' | '.join(f'{key}={evaluation["macro"][key]:.4f}'
                    for key in ('mse', 'pearson_corr', 'sim') if evaluation['macro'][key] is not None)
                tqdm.write(
                    f'Epoch {epoch + 1}/{cfg.total_epoch} | '
                    f'train_loss={train_metrics["losses"]["loss"]:.4f} | '
                    f'val_loss={evaluation["losses"]["loss"]:.4f} | {summary} | '
                    f'val_labels={evaluation["valid_arm_labels"]:,} | '
                    f'time={record["seconds"]:.1f}s | peak={max(memory):.2f}GiB'
                    + (' | best' if better else ''))
            if distributed.active():
                torch.distributed.barrier()
            if cfg.debug.stop_after_epoch and epoch + 1 >= cfg.debug.stop_after_epoch:
                break
    finally:
        # Stop persistent pools while all rank-owned resources still exist.
        # DataLoader currently has no public close(); use its own shutdown path.
        for loader in (train_loader, eval_loader):
            iterator = getattr(loader, '_iterator', None)
            if iterator is not None:
                iterator._shutdown_workers()
                loader._iterator = None
        writer.close()
        if run:
            run.finish()


@hydra.main(version_base='1.3', config_path='conf', config_name='standready')
def train(cfg):
    if cfg.deterministic_algorithms:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    owned = distributed.initialize(cfg)
    try:
        train_impl(cfg)
    finally:
        if owned:
            distributed.shutdown()


if __name__ == '__main__':
    train()
