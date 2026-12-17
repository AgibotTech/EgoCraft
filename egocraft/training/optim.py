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
"""Parameter groups, AdamW and the learning-rate schedule."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR

from .config import OptimConfig


def _no_decay_names(module: nn.Module, prefix: str) -> set[str]:
    """Biases and 1-d vectors, norm weights and embedding tables under ``module``."""
    names = {f"{prefix}{name}" for name, p in module.named_parameters() if p.ndim < 2}
    for sub_name, sub in module.named_modules():
        if isinstance(sub, nn.Embedding) or "Norm" in type(sub).__name__:
            sub_prefix = f"{prefix}{sub_name}." if sub_name else prefix
            names.update(f"{sub_prefix}{name}" for name, _ in sub.named_parameters(recurse=False))
    return names


def param_groups(model: nn.Module, config: OptimConfig) -> list[dict[str, Any]]:
    """VLM and action-expert groups. Works on FSDP-sharded models (groups are built by name)."""
    no_decay = _no_decay_names(model.action_model, "action_model.") if config.action_no_decay_split else set()
    vlm, action, action_no_decay = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("qwen_vl_interface."):
            vlm.append(param)
        elif name.startswith("action_model."):
            (action_no_decay if name in no_decay else action).append(param)
        else:
            raise RuntimeError(f"Trainable parameter {name} is in neither the VLM nor the action expert.")
    groups = [
        {"name": "vlm", "params": vlm, "lr": config.lr * config.vlm_lr_scale, "weight_decay": config.weight_decay},
        {
            "name": "action",
            "params": action,
            "lr": config.lr * config.action_lr_scale,
            "weight_decay": config.weight_decay,
        },
    ]
    if action_no_decay:
        groups.append(
            {
                "name": "action_no_decay",
                "params": action_no_decay,
                "lr": config.lr * config.action_lr_scale,
                "weight_decay": 0.0,
            }
        )
    return groups


def build_optimizer(model: nn.Module, config: OptimConfig) -> torch.optim.Optimizer:
    return torch.optim.AdamW(param_groups(model, config), betas=tuple(config.betas), eps=config.eps)


def lr_factor(step: int, config: OptimConfig) -> float:
    """Linear warmup over ``warmup_steps``, cosine to ``min_lr_ratio`` at ``decay_steps``, then flat."""
    if step < config.warmup_steps:
        return step / max(1, config.warmup_steps)
    progress = min(1.0, (step - config.warmup_steps) / (config.decay_steps - config.warmup_steps))
    return config.min_lr_ratio + (1 - config.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def build_scheduler(optimizer: torch.optim.Optimizer, config: OptimConfig) -> LambdaLR:
    return LambdaLR(optimizer, lambda step: lr_factor(step, config))
