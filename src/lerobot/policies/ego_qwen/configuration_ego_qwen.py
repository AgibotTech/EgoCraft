#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

# Placeholder name. Replace EgoQwen / egoqwen uniformly at submission time.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from lerobot.configs import NormalizationMode, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

from .scheduler_ego_qwen import EgoQwenOptimizerClockSchedulerConfig

DEFAULT_IMAGE_SIZE = 448

# One training job selects one embodiment. Hands share the 52-d head-frame canvas.
# The gripper's internal pack id is "90d"; callers select it with embodiment="gripper".
# RoboTwin uses the recorded head-frame end-effector, not the G2 kinematics.
_HANDS = {
    "gripper": {
        "pack_kind": "90d",
        "robot_type": "g2a",
        "fps": 30,
        "cameras": ("top_head", "hand_left", "hand_right"),
    },
    "wuji": {
        "pack_kind": "wuji",
        "robot_type": "g2a_wuji",
        "fps": 30,
        "cameras": ("top_head", "hand_left", "hand_right"),
    },
    "robocasa365": {
        "pack_kind": "robocasa365",
        "robot_type": "robocasa365",
        "fps": 20,
        "cameras": ("robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right"),
    },
    "robotwin": {
        "pack_kind": "aloha_head_eef",
        "robot_type": "agilex_sim",
        "fps": 15,
        "cameras": ("cam_high", "cam_left_wrist", "cam_right_wrist"),
    },
}


@PreTrainedConfig.register_subclass("egoqwen")
@dataclass
class EgoQwenConfig(PreTrainedConfig):
    """Qwen3.5-VL plus a layerwise flow-matching action head.

    Quantile normalization happens inside the policy, after the hand adapter pads
    state and action onto the 52-d canvas. LeRobot's own normalizer stays IDENTITY.
    ``embodiment`` selects the gripper, Wuji hand, RoboTwin, or RoboCasa365. One job trains one embodiment.
    The dataset task string is the language prompt.

    Args:
        n_obs_steps: Number of observation steps.
        chunk_size: Action prediction horizon, in frames.
        n_action_steps: Number of action steps to execute.
        max_state_dim: State width after padding.
        max_action_dim: Action width after padding.
        embodiment: ``gripper``, ``wuji``, ``robotwin``, or ``robocasa365``.
    """

    qwen_model_name: str = "/mnt/huangyan/models/Qwen/Qwen3.5-VL-4B-Instruct"
    dino_model_name: str = "/mnt/huangyan/models/Dino/dinov3-vits16-pretrain-lvd1689m"

    n_obs_steps: int = 1
    chunk_size: int = 30  # action horizon, in frames
    n_action_steps: int = 30

    # Shorter state and action vectors are padded to these dimensions.
    max_state_dim: int = 52
    max_action_dim: int = 52

    image_resolution: tuple[int, int] = (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
    # "gripper" is the 1-DoF gripper. "wuji" is the 20-DoF Wuji hand.
    # "robotwin" is the Aloha head-frame end-effector layout.
    embodiment: str = "gripper"
    attn_implementation: str = "flash_attention_2"
    use_wrist_dino: bool = False
    state_dropout_prob: float = 0.5
    use_goal_image_flow: bool = True
    gradient_checkpointing: bool = True
    uniform_weight_decay: bool = False
    observation_history_offsets: tuple[int, ...] = (0,)
    num_inference_steps: int = 4
    # Opt-in frozen atomic/composite roots, concatenated without rewriting data.
    robocasa365_dataset_roots: tuple[str, ...] = ()
    scheduler_accumulation_steps: int = 1
    # "ffn" checkpoints the action-expert feed-forward. "blocks" checkpoints whole blocks.
    checkpoint_mode: str = "ffn"

    # Quantile stats, applied after padding. Empty until the train command sets it.
    norm_stats_path: str = ""
    # Task-model safetensors, loaded in the policy. Not a LeRobot pretrained_path.
    init_checkpoint: str = ""

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
        }
    )

    # Optimizer settings. Group multipliers (VLM 0.4x, action 4x) are applied in the policy.
    optimizer_lr: float = 2.5e-5
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.05
    optimizer_grad_clip_norm: float = 1.0
    optimizer_fused: bool = False

    # Scheduler settings: RoboCasa365 uses optimizer steps; other embodiments use microsteps.
    # Only the standard cosine preset rescales for short runs.
    scheduler_warmup_steps: int = 2_000
    scheduler_decay_steps: int = 20_000
    scheduler_decay_lr: float = 1e-6

    def __post_init__(self) -> None:
        super().__post_init__()
        offsets = self.observation_history_offsets
        if (
            not offsets
            or offsets[-1] != 0
            or any(isinstance(x, bool) or not isinstance(x, int) or x > 0 for x in offsets)
            or any(a >= b for a, b in zip(offsets, offsets[1:], strict=False))
        ):
            raise ValueError("observation_history_offsets must increase strictly and end at zero.")
        if self.embodiment == "robocasa365" and (
            self.use_goal_image_flow or self.max_state_dim != 52 or self.max_action_dim != 52
        ):
            raise ValueError("RoboCasa365 requires action-only training on the 52D canvas.")
        if min(self.num_inference_steps, self.scheduler_accumulation_steps, self.n_action_steps) < 1:
            raise ValueError("Inference, accumulation and execution counts must be positive.")
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) cannot be greater than chunk_size ({self.chunk_size})"
            )
        if self.checkpoint_mode not in ("blocks", "ffn"):
            raise ValueError(f"checkpoint_mode must be 'blocks' or 'ffn', got {self.checkpoint_mode!r}.")
        if not 0.0 <= self.state_dropout_prob <= 1.0:
            raise ValueError(f"state_dropout_prob must be in [0, 1], got {self.state_dropout_prob}.")
        if self.max_state_dim < 1 or self.max_action_dim < 1:
            raise ValueError("max_state_dim and max_action_dim must be positive.")
        if self.embodiment not in _HANDS:
            raise ValueError(f"embodiment must be one of {sorted(_HANDS)}, got {self.embodiment!r}.")

    @property
    def pack_kind(self) -> str:
        """Internal layout id for this hand. The gripper's id is ``90d``."""
        return _HANDS[self.embodiment]["pack_kind"]

    @property
    def robot_type(self) -> str:
        """Robot-type string used for this embodiment's mask and norm stats."""
        return _HANDS[self.embodiment]["robot_type"]

    @property
    def dataset_fps(self) -> int:
        """Frame rate this embodiment's dataset is stored at."""
        return _HANDS[self.embodiment]["fps"]

    @property
    def cameras(self) -> tuple[str, str, str]:
        """Dataset camera names: head, left wrist, right wrist."""
        return _HANDS[self.embodiment]["cameras"]

    def set_dataset_feature_metadata(self, features: dict[str, Any]) -> None:
        """Stash the raw dataset feature spec. `make_policy` calls this; it is not saved."""
        self._dataset_features = features

    def validate_features(self) -> None:
        if not self.input_features:
            return
        required = (*(f"{OBS_IMAGES}.{name}" for name in self.cameras), OBS_STATE)
        missing = [key for key in required if key not in self.input_features]
        if missing:
            raise ValueError(f"EgoQwen is missing dataset features: {missing}")
        if self.action_feature is None:
            raise ValueError("EgoQwen requires an action feature.")

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
            fused=self.optimizer_fused,
        )

    def get_scheduler_preset(self):
        if self.embodiment == "robocasa365":
            return EgoQwenOptimizerClockSchedulerConfig(
                num_warmup_steps=self.scheduler_warmup_steps,
                num_decay_steps=self.scheduler_decay_steps,
                accumulation_steps=self.scheduler_accumulation_steps,
                min_lr_ratio=0.1,
            )
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def image_observation_delta_indices(self) -> list[int]:
        if not self.use_goal_image_flow:
            return list(self.observation_history_offsets)
        # Current frame, plus the head goal one chunk ahead.
        # At 30 fps that goal is +1.0s. RoboTwin is stored at 15 fps, so the same 30 frames are +2.0s.
        # LeRobot applies this list to every camera. The policy keeps the future head
        # and drops the future wrist frames.
        return [0, self.chunk_size]

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None


def robocasa365_config(**overrides) -> EgoQwenConfig:
    """The RoboCasa365 history4 recipe (optimizer-step schedule)."""
    settings = {
        "embodiment": "robocasa365",
        "push_to_hub": False,
        "n_obs_steps": 4,
        "observation_history_offsets": (-6, -4, -2, 0),
        "use_goal_image_flow": False,
        "gradient_checkpointing": False,
        "attn_implementation": "sdpa",
        "state_dropout_prob": 0.0,
        "uniform_weight_decay": True,
        "optimizer_weight_decay": 1e-8,
        "n_action_steps": 15,
        "num_inference_steps": 4,
        "scheduler_warmup_steps": 1000,
        "scheduler_decay_steps": 100000,
        "scheduler_accumulation_steps": 2,
    }
    settings.update(overrides)
    return EgoQwenConfig(**settings)
