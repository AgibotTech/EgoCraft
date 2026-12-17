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
"""Training configuration: a YAML file plus ``section.key=value`` command-line overrides."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..data.embodiments import Embodiment
from ..model.config import EgoCraftConfig


@dataclass
class DataConfig:
    # Local LeRobot v3 dataset roots, concatenated. All share fps, cameras and action layout.
    roots: list[str] = field(default_factory=list)
    fps: int = 30
    # Camera keys without the ``observation.images.`` prefix; the first is the head camera.
    cameras: list[str] = field(default_factory=lambda: ["head", "left_wrist", "right_wrist"])
    # ``observation.state`` and ``action`` hold, per arm, head-frame xyz, rotation vector and
    # ``effector_dim`` effector channels (1 for a gripper, up to 20 for a dexterous hand).
    num_arms: int = 2
    effector_dim: int = 1
    norm_stats_path: str = ""
    color_jitter: float = 0.2
    num_workers: int = 4
    prefetch_factor: int = 4
    video_backend: str = "pyav"
    tolerance_s: float = 0.01


@dataclass
class OptimConfig:
    """AdamW with a linear warmup, then cosine decay to ``min_lr_ratio`` and a constant tail.

    The VLM trains at ``lr * vlm_lr_scale``, the action expert at ``lr * action_lr_scale``.
    Steps count optimizer updates.
    """

    lr: float = 2.5e-5
    vlm_lr_scale: float = 0.4
    action_lr_scale: float = 4.0
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 1e-8
    # Exempt action-expert biases, norms and embeddings from weight decay.
    action_no_decay_split: bool = False
    grad_clip_norm: float = 1.0
    warmup_steps: int = 1000
    decay_steps: int = 100_000
    min_lr_ratio: float = 0.1


@dataclass
class TrainConfig:
    output_dir: str = "outputs/egocraft"
    seed: int = 42
    # EgoCraft weights to start from (a saved model directory or a model.safetensors file).
    init_checkpoint: str = ""
    # Continue from the latest checkpoint in output_dir.
    resume: bool = False
    # Per-GPU micro batch; the global batch is batch_size * grad_accum_steps * world size.
    batch_size: int = 2
    grad_accum_steps: int = 2
    max_steps: int = 100_000
    log_every: int = 10
    save_every: int = 10_000
    keep_last_checkpoints: int = 3
    tf32: bool = True
    wandb_project: str = ""
    model: EgoCraftConfig = field(default_factory=EgoCraftConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)

    @property
    def embodiment(self) -> Embodiment:
        return Embodiment(tuple(self.data.cameras), self.data.num_arms, self.data.effector_dim, self.data.fps)

    def __post_init__(self) -> None:
        embodiment = self.embodiment
        self.model.cameras = embodiment.cameras
        self.model.action_mask = embodiment.action_mask
        self.model.__post_init__()
        if self.batch_size < 1 or self.grad_accum_steps < 1:
            raise ValueError("batch_size and grad_accum_steps must be positive.")
        if not 0 <= self.optim.warmup_steps < self.optim.decay_steps:
            raise ValueError("Expected 0 <= optim.warmup_steps < optim.decay_steps.")

    def to_dict(self) -> dict[str, Any]:
        return _plain(dataclasses.asdict(self))


def load_config(path: str | Path | None, overrides: list[str] | tuple[str, ...] = ()) -> TrainConfig:
    """Read a YAML config, then apply ``a.b=value`` overrides (values parsed as YAML)."""
    values: dict[str, Any] = yaml.safe_load(Path(path).read_text()) if path else {}
    values = values or {}
    for override in overrides:
        key, sep, raw = override.partition("=")
        if not sep:
            raise ValueError(f"Override {override!r} is not of the form key=value.")
        node = values
        *parents, leaf = key.removeprefix("--").split(".")
        for name in parents:
            node = node.setdefault(name, {})
        node[leaf] = yaml.safe_load(raw)
    return _build(TrainConfig, values)


def _build(cls: type, values: dict[str, Any]) -> Any:
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(values) - set(fields))
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {unknown}")
    kwargs = {}
    for name, value in values.items():
        nested = {"model": EgoCraftConfig, "data": DataConfig, "optim": OptimConfig}.get(name)
        if cls is TrainConfig and nested is not None:
            value = _build(nested, value or {})
        elif isinstance(value, str) and fields[name].type in ("float", "int"):
            # YAML 1.1 reads exponents without a dot (``1e-5``) as strings.
            value = float(value) if fields[name].type == "float" else int(value)
        kwargs[name] = value
    return cls(**kwargs)


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value
