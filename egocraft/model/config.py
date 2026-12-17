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
"""Model configuration, stored as ``config.json`` next to the weights."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CONFIG_NAME = "config.json"


@dataclass
class EgoCraftConfig:
    """Qwen3.5-VL backbone with a layerwise flow-matching action expert.

    State and actions live on a 52-d canvas; ``action_mask`` marks the slots an
    embodiment supervises. With ``use_goal_image_flow`` the action expert also denoises
    the frozen DINOv3 tokens of the head camera ``chunk_size`` frames ahead.
    """

    # https://huggingface.co/Qwen/Qwen3.5-4B
    qwen_model_name: str = "Qwen/Qwen3.5-4B"
    # https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m
    dino_model_name: str = "facebook/dinov3-vits16-pretrain-lvd1689m"
    attn_implementation: str = "sdpa"

    state_dim: int = 52
    action_dim: int = 52
    action_mask: tuple[bool, ...] = (True,) * 52
    chunk_size: int = 30
    n_action_steps: int = 15

    # Model input: per camera, frames at these offsets (in dataset frames) from now.
    cameras: tuple[str, ...] = ("base", "left_wrist", "right_wrist")
    observation_history_offsets: tuple[int, ...] = (0,)
    image_resolution: tuple[int, int] = (448, 448)

    # Action expert.
    action_expert_dim: int = 1280
    attention_head_dim: int = 64
    dropout: float = 0.2
    self_attention_interval: int = 4
    repeated_diffusion_steps: int = 8
    num_inference_steps: int = 4
    state_dropout_prob: float = 0.0

    # Goal-image flow on frozen DINOv3 tokens of the future head frame.
    use_goal_image_flow: bool = False
    goal_image_size: int = 224
    goal_loss_weight: float = 1.0

    gradient_checkpointing: bool = False
    # "ffn" checkpoints the action-expert feed-forward, "blocks" whole blocks.
    checkpoint_mode: str = "ffn"

    def __post_init__(self) -> None:
        self.action_mask = tuple(bool(x) for x in self.action_mask)
        self.cameras = tuple(self.cameras)
        self.observation_history_offsets = tuple(int(x) for x in self.observation_history_offsets)
        self.image_resolution = tuple(int(x) for x in self.image_resolution)
        offsets = self.observation_history_offsets
        if not offsets or offsets[-1] != 0 or any(a >= b for a, b in zip(offsets, offsets[1:], strict=False)):
            raise ValueError(f"observation_history_offsets must increase strictly and end at 0, got {offsets}.")
        if len(self.action_mask) != self.action_dim:
            raise ValueError(f"action_mask has {len(self.action_mask)} entries for action_dim={self.action_dim}.")
        if not 1 <= self.n_action_steps <= self.chunk_size:
            raise ValueError(f"n_action_steps must be in [1, chunk_size={self.chunk_size}].")
        if self.num_inference_steps < 1 or self.repeated_diffusion_steps < 1:
            raise ValueError("num_inference_steps and repeated_diffusion_steps must be positive.")
        if self.checkpoint_mode not in ("ffn", "blocks"):
            raise ValueError(f"checkpoint_mode must be 'ffn' or 'blocks', got {self.checkpoint_mode!r}.")
        if not 0.0 <= self.state_dropout_prob <= 1.0:
            raise ValueError(f"state_dropout_prob must be in [0, 1], got {self.state_dropout_prob}.")

    @property
    def num_images(self) -> int:
        return len(self.cameras) * len(self.observation_history_offsets)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _jsonable(getattr(self, f.name)) for f in dataclasses.fields(self)}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> EgoCraftConfig:
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(values) - names)
        if unknown:
            raise ValueError(f"Unknown EgoCraftConfig fields: {unknown}")
        return cls(**values)

    def save(self, directory: str | Path) -> None:
        path = Path(directory) / CONFIG_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, directory: str | Path) -> EgoCraftConfig:
        path = Path(directory)
        if path.is_dir():
            path = path / CONFIG_NAME
        return cls.from_dict(json.loads(path.read_text()))


def _jsonable(value: Any) -> Any:
    return list(value) if isinstance(value, tuple) else value
