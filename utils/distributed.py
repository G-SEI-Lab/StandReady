"""StandReady distributed execution, global reductions and exact evaluation shards."""
from __future__ import annotations

import os
from datetime import timedelta
from contextlib import ExitStack, contextmanager
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Sampler

_CPU_GROUP = None


def active():
    return dist.is_available() and dist.is_initialized()


def rank():
    return dist.get_rank() if active() else 0


def world_size():
    return dist.get_world_size() if active() else 1


def main_process():
    return rank() == 0


def initialize(cfg):
    """Initialize before output writers; torchrun supplies local/global ranks."""
    global _CPU_GROUP
    enabled = bool(cfg.get("distributed", {}).get("enabled", False))
    if not enabled:
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            raise ValueError("torchrun requires distributed.enabled=true")
        return False
    if "LOCAL_RANK" not in os.environ:
        raise ValueError("DDP configuration must be launched with torchrun (use train.sh)")
    if active():
        return False
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    timeout = timedelta(minutes=int(cfg.distributed.get("timeout_minutes", 30)))
    dist.init_process_group("nccl", timeout=timeout)
    # Metadata, threshold populations and evaluation arrays stay on CPU.
    _CPU_GROUP = dist.new_group(backend="gloo", timeout=timeout)
    return True


def shutdown():
    global _CPU_GROUP
    if active():
        if _CPU_GROUP is not None:
            dist.destroy_process_group(_CPU_GROUP)
        dist.destroy_process_group()
    _CPU_GROUP = None


def unwrap(module):
    return module.module if isinstance(module, DistributedDataParallel) else module


def wrap(module, cfg, device, *, sync_bn=False):
    if not active():
        return module
    if sync_bn and bool(cfg.distributed.get("sync_batchnorm", True)):
        module = torch.nn.SyncBatchNorm.convert_sync_batchnorm(module)
    return DistributedDataParallel(
        module, device_ids=[device.index], output_device=device.index,
        find_unused_parameters=bool(cfg.distributed.get("find_unused_parameters", True)),
        broadcast_buffers=False,
    )


@contextmanager
def accumulation_context(modules, synchronize):
    with ExitStack() as stack:
        if not synchronize:
            for module in modules:
                if isinstance(module, DistributedDataParallel):
                    stack.enter_context(module.no_sync())
        yield


def local_batch_size(total):
    total = int(total)
    if total <= 0 or total % world_size():
        raise ValueError(f"Total batch size {total} must be positive and divisible by world size {world_size()}")
    return total // world_size()


class ExactEvalSampler(Sampler):
    """Never pads or repeats an evaluation sample; no per-batch collectives in eval."""
    def __init__(self, dataset, num_replicas=None, rank_index=None):
        self.size = len(dataset)
        self.replicas = world_size() if num_replicas is None else num_replicas
        self.rank_index = rank() if rank_index is None else rank_index

    def __iter__(self):
        return iter(range(self.rank_index, self.size, self.replicas))

    def __len__(self):
        return max(0, (self.size - self.rank_index + self.replicas - 1) // self.replicas)


def all_objects(value):
    if not active():
        return [value]
    result = [None] * world_size()
    dist.all_gather_object(result, value, group=_CPU_GROUP)
    return result


def broadcast_object(value):
    if not active():
        return value
    values = [value]
    dist.broadcast_object_list(values, src=0, group=_CPU_GROUP)
    return values[0]


def sum_values(values):
    return [sum(items) for items in zip(*all_objects(values))]


def globally_finite(ok, device):
    flag = torch.tensor(int(ok), device=device)
    if active():
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


class NullWriter:
    def add_scalar(self, *args, **kwargs):
        pass
    def flush(self):
        pass
    def close(self):
        pass
