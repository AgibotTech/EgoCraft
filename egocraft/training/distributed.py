# Copyright 2026 The EgoCraft Authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Process group setup and FSDP2 sharding."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from ..model.egocraft import FSDP_WRAP_CLASSES

# Spreads the per-rank seeds so ranks never share a random stream.
RANK_SEED_STRIDE = 1_000_003


@dataclass(frozen=True)
class DistInfo:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    mesh: DeviceMesh

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def init_distributed() -> DistInfo:
    """Initialize NCCL from the ``torchrun`` environment (a single process also works)."""
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size, device_id=device)
    mesh = init_device_mesh("cuda", (world_size,))
    return DistInfo(rank, local_rank, world_size, device, mesh)


def seed_everything(seed: int, rank: int) -> int:
    rank_seed = seed + rank * RANK_SEED_STRIDE
    random.seed(rank_seed)
    np.random.seed(rank_seed % 2**32)
    torch.manual_seed(rank_seed)
    return rank_seed


def shard_model(model: nn.Module, mesh: DeviceMesh, device: torch.device) -> nn.Module:
    """FSDP2 with fp32 master weights: bf16 compute copies, fp32 gradient reduction.

    Every VLM decoder layer, vision block and DiT block is its own unit; the rest shards
    with the root. The frozen goal encoder stays replicated.
    """
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False)
    ignored = set()
    if getattr(model, "goal_encoder", None) is not None:
        model.goal_encoder.to(device)
        ignored = set(model.goal_encoder.parameters())
    for module in model.modules():
        if type(module).__name__ in FSDP_WRAP_CLASSES:
            fully_shard(module, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
    fully_shard(model, mesh=mesh, mp_policy=policy, reshard_after_forward=True, ignored_params=ignored or None)
    for name, buffer in model.named_buffers():
        if buffer.device != device:
            module_name, _, buffer_name = name.rpartition(".")
            owner = model.get_submodule(module_name) if module_name else model
            owner.register_buffer(
                buffer_name, buffer.to(device), persistent=buffer_name not in owner._non_persistent_buffers_set
            )
    return model


def all_reduce_mean(values: dict[str, float], device: torch.device) -> dict[str, float]:
    if not values:
        return {}
    names = sorted(values)
    tensor = torch.tensor([values[name] for name in names], dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.AVG)
    return dict(zip(names, tensor.tolist(), strict=True))
