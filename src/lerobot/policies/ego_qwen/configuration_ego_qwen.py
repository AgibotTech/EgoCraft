#!/usr/bin/env python

# Placeholder name. Replace EgoQwen / egoqwen uniformly at submission time.
from dataclasses import dataclass, field
from typing import Any

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig

DEFAULT_IMAGE_SIZE = 448

# One training job selects one hand. Both hands share the 52-d head-frame canvas.
# Forge's pack name for the 1-DoF gripper is "90d"; that name stays inside the adapter.
_HANDS = {
    "gripper": {"forge_kind": "90d", "robot_type": "g2a"},
    "wuji": {"forge_kind": "wuji", "robot_type": "g2a_wuji"},
}


@PreTrainedConfig.register_subclass("egoqwen")
@dataclass
class EgoQwenConfig(PreTrainedConfig):
    """Qwen3.5-VL plus a layerwise flow-matching action head.

    Quantile normalization happens inside the policy, after the hand adapter pads
    state and action onto the 52-d canvas. LeRobot's own normalizer stays IDENTITY.
    ``embodiment`` selects the gripper or the Wuji hand. One job trains one hand.
    The dataset task string is the language prompt.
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
    embodiment: str = "gripper"
    attn_implementation: str = "flash_attention_2"
    use_wrist_dino: bool = False
    state_dropout_prob: float = 0.5
    # "ffn" checkpoints the action-expert feed-forward. "blocks" checkpoints whole blocks.
    checkpoint_mode: str = "ffn"

    # Forge quantile stats, applied after padding. Empty until the train command sets it.
    norm_stats_path: str = ""
    # Forge task-model safetensors, loaded in the policy. Not a LeRobot pretrained_path.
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

    # Scheduler settings, counted in trainer micro-steps.
    # These auto-scale when --steps is shorter than scheduler_decay_steps.
    scheduler_warmup_steps: int = 2_000
    scheduler_decay_steps: int = 20_000
    scheduler_decay_lr: float = 1e-6

    def __post_init__(self) -> None:
        super().__post_init__()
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
    def forge_kind(self) -> str:
        """Pack name understood by Forge. The gripper's pack name is ``90d``."""
        return _HANDS[self.embodiment]["forge_kind"]

    @property
    def robot_type(self) -> str:
        """Robot-type string Forge uses for this hand's mask and norm stats."""
        return _HANDS[self.embodiment]["robot_type"]

    def set_dataset_feature_metadata(self, features: dict[str, Any]) -> None:
        """Stash the raw dataset feature spec. `make_policy` calls this; it is not saved."""
        self._dataset_features = features

    def validate_features(self) -> None:
        if not self.input_features:
            return
        required = (
            "observation.images.top_head",
            "observation.images.hand_left",
            "observation.images.hand_right",
            "observation.state",
        )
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

    def get_scheduler_preset(self) -> CosineDecayWithWarmupSchedulerConfig:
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
        # Current frame, plus the head goal one chunk ahead. At 30 fps that goal is +1.0s.
        # LeRobot applies this list to every camera. The policy keeps the future head
        # and drops the future wrist frames.
        return [0, self.chunk_size]

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
