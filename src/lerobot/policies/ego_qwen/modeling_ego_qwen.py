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
"""Qwen3.5-VL with a layerwise flow-matching action head.

One training job selects one hand, the gripper or the Wuji hand. Quantile
normalization runs inside the policy, after that hand is packed onto the 52-d canvas.
"""

from __future__ import annotations

import logging
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import DTypeLike
from torch import Tensor

from lerobot.configs import PreTrainedConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
from lerobot.utils.import_utils import require_package

from ..pretrained import PreTrainedPolicy
from .configuration_ego_qwen import EgoQwenConfig

logger = logging.getLogger(__name__)

_CHECKPOINT_PREFIXES = (
    "_task_model._backbone.",
    "module._task_model._backbone.",
)
_TOP_HEAD = f"{OBS_IMAGES}.top_head"
_HAND_LEFT = f"{OBS_IMAGES}.hand_left"
_HAND_RIGHT = f"{OBS_IMAGES}.hand_right"
_CAMERA_KEYS = (_TOP_HEAD, _HAND_LEFT, _HAND_RIGHT)
_GOAL_CAMERA_PREFERENCE = ("base_0_rgb", "top_head")


def _as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.dtype == object:
        raise TypeError(f"Expected a numeric array, got object dtype with shape {array.shape}.")
    return array


def _prompt_at(batch: dict[str, Any], index: int) -> str:
    task = batch.get("task")
    if task is None:
        raise KeyError("EgoQwen expects the dataset task string on the batch.")
    if isinstance(task, list | tuple):
        return str(task[index])
    array = _as_numpy(task)
    if array.ndim == 0:
        return str(array.item())
    return str(array[index])


def _camera_frame(images: torch.Tensor, index: int) -> np.ndarray:
    """Return one camera as CHW, or a ``[T, C, H, W]`` stack when several times were loaded."""
    if images.ndim == 5:
        return _as_numpy(images[index])
    if images.ndim == 4:
        return _as_numpy(images[index])
    raise ValueError(f"Expected a batched camera tensor, got shape {tuple(images.shape)}.")


def _first_time(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 4:
        return frame[0]
    return frame


def goal_pixel_values(samples: list[dict]) -> torch.Tensor:
    """``(B, 3, H, W)`` float pixels in ``[0, 1]`` for the frozen DINO encoder."""
    frames = []
    for sample in samples:
        goal = sample["goal_image"]
        key = next(name for name in _GOAL_CAMERA_PREFERENCE if name in goal)
        frames.append(np.asarray(goal[key]))
    stacked = np.stack(frames)
    if stacked.shape[-1] == 3:
        stacked = np.transpose(stacked, (0, 3, 1, 2))
    elif stacked.shape[1] != 3:
        raise ValueError(f"Goal image must be HWC or CHW, got {stacked.shape}.")
    pixels = torch.from_numpy(np.ascontiguousarray(stacked))
    if pixels.dtype == torch.uint8:
        return pixels.float() / 255.0
    return pixels.float()


def stack_vector(samples: list[dict], key: str, dtype: DTypeLike) -> torch.Tensor:
    return torch.from_numpy(np.stack([np.asarray(sample[key], dtype=dtype) for sample in samples]))


class EgoQwenBatchAdapter:
    """Per-sample transforms for one hand.

    Unpacks the LeRobot batch, then runs reindex, the head-frame adapter, resize,
    color jitter, pad, the layout mask, and quantile normalization.
    """

    def __init__(self, config: Any):
        self.config = config
        self._features: dict | None = None
        self._pipelines: dict[tuple[bool, bool], list] = {}

    def _dataset_features(self) -> dict:
        if self._features is None:
            features = getattr(self.config, "_dataset_features", None)
            meta = getattr(self.config, "_runtime_dataset_meta", None)
            if features is None and meta is not None:
                features = meta.features
            if features is None:
                raise RuntimeError(
                    "EgoQwen needs the dataset feature spec. Train with lerobot-train so "
                    "make_policy can attach it."
                )
            fps = getattr(meta, "fps", None)
            if fps is not None and fps != self.config.dataset_fps:
                raise ValueError(
                    f"EgoQwen embodiment {self.config.embodiment} expects {self.config.dataset_fps} fps, got {fps}."
                )
            self._features = features
        return self._features

    def _pipeline(self, with_actions: bool, *, training: bool) -> list:
        cached = self._pipelines.get((with_actions, training))
        if cached is not None:
            return cached
        if not self.config.norm_stats_path:
            raise ValueError("EgoQwen requires --policy.norm_stats_path.")
        from lerobot.policies.ego_qwen.vendor.data.pack52 import (
            AlohaHeadEefInputs,
            adapter_for,
            aloha_eef_mask,
            valid_action_mask,
        )
        from lerobot.policies.ego_qwen.vendor.data.transform import pi_transforms as transforms
        from lerobot.policies.ego_qwen.vendor.goals import split_camera_goals

        height, width = self.config.image_resolution

        robot_type = self.config.robot_type
        pack_kind = self.config.pack_kind
        head, left, right = self.config.cameras
        camera_keys = {
            "top_head": f"{OBS_IMAGES}.{head}",
            "hand_left": f"{OBS_IMAGES}.{left}",
            "hand_right": f"{OBS_IMAGES}.{right}",
        }

        def force_robot_type(data: dict) -> dict:
            data["robot_type"] = robot_type
            return data

        def drop_future_wrists(data: dict) -> dict:
            # Every camera is loaded at [current, goal] because LeRobot has one image
            # delta list. The SFT supervises only the future top_head frame.
            images = data["images"]
            for name in ("hand_left", "hand_right"):
                frame = images[name]
                if getattr(frame, "ndim", 0) == 4:
                    images[name] = frame[0]
            return data

        def split_head_goal(data: dict) -> dict:
            data = split_camera_goals(data, cameras=("top_head",))
            for name in ("hand_left", "hand_right"):
                frame = data["images"][name]
                if getattr(frame, "ndim", 0) == 4:
                    if frame.shape[0] != 1:
                        raise ValueError(f"{name} still has {frame.shape[0]} frames after the wrist slice.")
                    data["images"][name] = frame[0]
            if "goal_image" in data:
                data["goal_image"] = {"top_head": data["goal_image"]["top_head"]}
            return data

        steps: list = []
        if pack_kind != "aloha_head_eef":
            steps.append(transforms.ReindexStatesAndActions([self._dataset_features()]))
        steps.extend(
            [
                force_robot_type,
                transforms.RepackTransform(
                    {
                        "images": camera_keys,
                        "state": OBS_STATE,
                        "actions": ACTION,
                        "prompt": "prompt",
                        "robot_type": "robot_type",
                    }
                ),
                drop_future_wrists,
                split_head_goal,
                AlohaHeadEefInputs() if pack_kind == "aloha_head_eef" else adapter_for(pack_kind),
                transforms.ResizeImages(height, width),
            ]
        )
        if training:
            # Current cameras only, after resize and before the 52-d pad.
            # Defaults are brightness/contrast/saturation 0.2.
            from lerobot.policies.ego_qwen.vendor.data.s_color_jitter import SFTColorJitterImages

            steps.append(SFTColorJitterImages())
        steps.append(
            transforms.PadStatesAndActions(
                model_state_dim=self.config.max_state_dim,
                model_action_dim=self.config.max_action_dim,
            )
        )
        if with_actions:
            steps.append(
                transforms.AddActionMaskByRobotType(
                    robot_type_to_layout_mask={
                        robot_type: list(
                            aloha_eef_mask()
                            if pack_kind == "aloha_head_eef"
                            else valid_action_mask(pack_kind)
                        )
                    },
                    oracle_action_mask=False,
                )
            )
        steps.append(
            transforms.NormalizeByRobotType(
                norm_stats_paths={robot_type: self.config.norm_stats_path},
                use_quantiles=True,
            )
        )
        self._pipelines[(with_actions, training)] = steps
        return steps

    def samples_from_batch(self, batch: dict[str, Any], *, training: bool) -> list[dict]:
        if self.config.embodiment == "robocasa365":
            from .robocasa365 import samples_from_batch

            return samples_from_batch(self.config, batch, training=training)
        head, left, right = (f"{OBS_IMAGES}.{name}" for name in self.config.cameras)
        camera_keys = (head, left, right)
        images = {key: batch[key] for key in camera_keys}
        state = batch[OBS_STATE]
        action = batch.get(ACTION)
        action_is_pad = batch.get("action_is_pad")
        batch_size = int(state.shape[0])
        has_actions = isinstance(action, torch.Tensor)
        if training and not has_actions:
            raise KeyError("Training batch is missing `action`.")
        pipeline = self._pipeline(has_actions, training=training)
        prepared: list[dict] = []
        for index in range(batch_size):
            top = _camera_frame(images[head], index)
            if training and (top.ndim != 4 or top.shape[0] < 2):
                raise ValueError(
                    "Training needs the current and future head frames. "
                    f"Got shape {top.shape}. image_observation_delta_indices must be [0, chunk_size]."
                )
            sample = {
                head: top,
                left: _first_time(_camera_frame(images[left], index)),
                right: _first_time(_camera_frame(images[right], index)),
                OBS_STATE: _as_numpy(state[index]),
                "prompt": _prompt_at(batch, index),
                "robot_type": self.config.robot_type,
            }
            if isinstance(action, torch.Tensor):
                sample[ACTION] = _as_numpy(action[index])
            if action_is_pad is not None:
                sample["action_is_pad"] = _as_numpy(action_is_pad[index])
            for step in pipeline:
                sample = step(sample)
            if training and "goal_image" not in sample:
                raise ValueError("Training requires a future top_head goal image.")
            prepared.append(sample)
        return prepared


class EgoQwenPolicy(PreTrainedPolicy):
    """Qwen3.5-VL plus a layerwise flow-matching action head, for one G2 hand.

    ``forward`` builds ``qwen_inputs``, padded quantile actions, and goal pixels,
    then returns the action loss plus the weighted goal-image loss. The initialization
    file is a task-model safetensors directory, not a LeRobot ``config.json`` repo,
    so it is loaded here instead of through ``from_pretrained``.
    """

    config_class = EgoQwenConfig
    name = "egoqwen"
    # Repeated blocks inside Qwen3.5-VL and the layerwise action DiT.
    _fsdp_wrap_modules = ["Qwen3_5DecoderLayer", "Qwen3_5VisionBlock", "BasicTransformerBlock"]

    def __init__(
        self,
        config: EgoQwenConfig,
        dataset_stats: dict[str, Any] | None = None,
        **kwargs: Any,
    ):
        """
        Args:
            config: Policy configuration class instance.
        """
        del dataset_stats
        kwargs.pop("load_init_checkpoint", None)
        require_package("transformers", extra="egoqwen")
        require_package("omegaconf", extra="egoqwen")
        super().__init__(config)
        config.validate_features()
        self.config = config
        from lerobot.policies.ego_qwen.vendor.model.base_model.qwen3_starvla.qwen_pi import Qwen_PI

        self.model = Qwen_PI(config=self._framework_config())
        self._enable_checkpointing()
        if config.init_checkpoint:
            self._load_init_checkpoint(config.init_checkpoint)
        self.adapter = EgoQwenBatchAdapter(config)
        self._unnormalize: Any = None
        self.reset()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_name_or_path,
        *,
        config: EgoQwenConfig | None = None,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        trust_remote_code: bool | None = None,
        strict: bool = False,
        **kwargs,
    ):
        """Load a LeRobot checkpoint without also reading the initialization weights."""
        if config is None:
            config = PreTrainedConfig.from_pretrained(
                pretrained_name_or_path=pretrained_name_or_path,
                force_download=force_download,
                resume_download=resume_download,
                proxies=proxies,
                token=token,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                revision=revision,
                trust_remote_code=bool(trust_remote_code),
                **kwargs,
            )
        saved = config.init_checkpoint
        config.init_checkpoint = ""
        try:
            policy = super().from_pretrained(
                pretrained_name_or_path,
                config=config,
                force_download=force_download,
                resume_download=resume_download,
                proxies=proxies,
                token=token,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                revision=revision,
                trust_remote_code=trust_remote_code,
                strict=strict,
                **kwargs,
            )
        finally:
            config.init_checkpoint = saved
        policy.config.init_checkpoint = saved
        return policy

    def reset(self) -> None:
        """Clear the action queue at the start of an episode."""
        self._action_queue: deque[Tensor] = deque([], maxlen=self.config.n_action_steps)

    def get_optim_params(self) -> list[dict[str, Any]]:
        """Return VLM and action-expert groups with their learning-rate multipliers."""
        from lerobot.policies.ego_qwen.vendor.optim_groups import _build_starvla_optim_groups

        groups = _build_starvla_optim_groups(
            self.model,
            lr_mult_vlm=0.4,
            lr_mult_action=4.0,
            decay_mult_vlm=1.0 if self.config.uniform_weight_decay else 0.0,
            decay_mult_action=1.0,
            action_no_decay_split=not self.config.uniform_weight_decay,
        )
        base_lr = self.config.optimizer_lr
        weight_decay = self.config.optimizer_weight_decay
        return [
            {
                "params": group["params"],
                "lr": base_lr * float(group["lr_mult"]),
                "weight_decay": weight_decay * float(group["decay_mult"]),
            }
            for group in groups
        ]

    def forward(self, batch: dict[str, Tensor], reduction: str = "mean") -> tuple[Tensor, dict | None]:
        """Compute the training loss.

        ``reduction="none"`` is not available: the action expert returns one scalar.
        """
        if reduction not in {"mean", "none"}:
            raise ValueError(f"Unsupported loss reduction: {reduction!r}")
        if reduction == "none":
            raise NotImplementedError("EgoQwen returns a scalar training loss.")
        if self.training and "qwen_inputs" not in batch:
            model_batch = self._training_batch(batch)
        elif "qwen_inputs" in batch:
            model_batch = batch
        else:
            raise KeyError("EgoQwen eval forward expects samples built by predict_action_chunk, not forward.")
        output = self.model(model_batch)
        loss = output["action_loss"]
        logs = {"action_loss": _scalar(output["action_loss"])}
        image_loss = output.get("img_loss")
        if image_loss is not None:
            weight = float(self.model.config.framework.action_model.img_loss_weight)
            loss = loss + weight * image_loss
            logs["img_loss"] = _scalar(image_loss)
        dropout = output.get("state_dropout_fraction")
        if dropout is not None:
            logs["state_dropout_fraction"] = _scalar(dropout)
        return loss, logs

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], *, noise: Tensor | None = None) -> Tensor:
        """Return the unnormalized action chunk, shaped ``(B, chunk_size, 52)``."""
        del noise
        samples = self.adapter.samples_from_batch(batch, training=False)
        examples = [_predict_example(sample) for sample in samples]
        normalized = self.model.predict_action(examples)["normalized_actions"]
        actions = self._unnormalize_actions(normalized)
        return torch.from_numpy(np.ascontiguousarray(actions)).to(device=self._device(), dtype=torch.float32)

    @torch.no_grad()
    def predict_native_action_chunk(self, batch: dict[str, Tensor], *, base_mode_gate: bool = True) -> Tensor:
        """RoboCasa365 native12 commands after inverse quantiles and discretization."""
        if self.config.embodiment != "robocasa365":
            raise ValueError("Native12 output requires embodiment=robocasa365.")
        from .robocasa365 import native_actions

        packed = self.predict_action_chunk(batch).cpu().numpy()
        commands = native_actions(packed, base_mode_gate=base_mode_gate)
        return torch.from_numpy(commands).to(self._device())

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], *, noise: Tensor | None = None) -> Tensor:
        """Return the next action, shaped ``(B, 52)``."""
        self.eval()
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch, noise=noise)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()

    def _framework_config(self):
        from omegaconf import OmegaConf

        from lerobot.policies.ego_qwen.vendor.data.pack52 import aloha_eef_mask, valid_action_mask

        # Qwen3.5-VL plus the layerwise action expert, with the qwenA SFT overrides.
        gripper_mask = list(valid_action_mask("90d"))
        wuji_mask = list(valid_action_mask("wuji"))
        robotwin_mask = list(aloha_eef_mask())
        robot_ids = {
            "HumanEgoDex": 0,
            "Franka": 1,
            "franka_libero": 1,
            "widowx": 2,
            "google_robot": 3,
            "A2D": 4,
            "G2A": 5,
            "g2a": 5,
            "g2a_sim": 5,
            "maxinsights": 0,
            "g2a_o10": 5,
            "g2a_wuji": 5,
            "arx": 6,
            "arx_sim": 6,
            "agilex": 7,
            "agilex_sim": 7,
            "maxinsights_human": 8,
            "ego3": 0,
            "pretrain_vision": 8,
        }
        masks = {
            "G2A": gripper_mask,
            "g2a": gripper_mask,
            "g2a_sim": gripper_mask,
            "g2a_wuji": wuji_mask,
            "agilex_sim": robotwin_mask,
        }
        if self.config.embodiment == "robocasa365":
            from .robocasa365 import action_mask

            robot_ids["robocasa365"] = 10
            masks["robocasa365"] = action_mask().tolist()
        tokens = 588 if self.config.use_wrist_dino else 196
        cfg = OmegaConf.create(
            {
                "framework": {
                    "name": "QwenPI",
                    "knowledge_isolation": False,
                    "qwenvl": {
                        "base_vlm": self.config.qwen_model_name,
                        "vlm_variant": "qwen35",
                        "attn_implementation": self.config.attn_implementation,
                        "vl_layer_stride": 1,
                        "vl_downsample_dim": 1280,
                        "freeze_vlm": False,
                        "freeze_vit": False,
                        "gradient_checkpointing": self.config.gradient_checkpointing,
                    },
                    "action_model": {
                        "action_dim": self.config.max_action_dim,
                        "state_dim": self.config.max_state_dim,
                        "action_horizon": self.config.chunk_size,
                        "use_state": True,
                        "state_dropout_prob": self.config.state_dropout_prob,
                        "add_pos_embed": True,
                        "max_seq_len": 1024,
                        "num_target_vision_tokens": tokens,
                        "repeated_diffusion_steps": 8,
                        "noise_beta_alpha": 1.5,
                        "noise_beta_beta": 1.0,
                        "noise_s": 0.999,
                        "num_timestep_buckets": 1000,
                        "num_inference_timesteps": self.config.num_inference_steps,
                        "use_embodiment_tokens": False,
                        "tokens_per_embodiment": 1,
                        "use_embodiment_learnable_tokens": False,
                        "use_future_vision_tokens": False,
                        "use_goal_img_flow": self.config.use_goal_image_flow,
                        "use_action_learnable_tokens": True,
                        "use_state_learnable_tokens": True,
                        "layerwise_final_norm": False,
                        "goal_img_vlm_dim": 2560,
                        "goal_img_stats_path": "",
                        "img_loss_weight": 1.0 if self.config.use_goal_image_flow else 0.0,
                        "target_encoder": "dinov3" if self.config.use_goal_image_flow else "qwen_self",
                        "target_encoder_path": self.config.dino_model_name,
                        "target_encoder_image_size": 224,
                        "target_encoder_pool": 1,
                        "target_encoder_dim": 384,
                        "target_flow_space": "native",
                        "target_standardize": False,
                        "num_embodiments": 11 if self.config.embodiment == "robocasa365" else 9,
                        "robot_type_to_id": robot_ids,
                        "robot_type_to_action_mask": masks,
                        "use_wrist_dino": self.config.use_wrist_dino,
                        "dropout_wrist_dino": self.config.use_wrist_dino,
                        "wrist_dino_dropout_prob": 0.5,
                        "compact_wrist_dino": True,
                        "share_diffusion_conditioning": self.config.embodiment != "robocasa365",
                        "checkpoint_mode": self.config.checkpoint_mode,
                        "diffusion_model_cfg": {
                            "dropout": 0.2,
                            "final_dropout": True,
                            "interleave_self_attention": False,
                            "action_self_attention_interval": 4,
                            "norm_type": "ada_norm",
                            "positional_embeddings": None,
                            "attention_head_dim": 64,
                            "output_dim": 1024,
                        },
                    },
                }
            }
        )
        return cfg

    def _enable_checkpointing(self) -> None:
        if not self.config.gradient_checkpointing:
            return
        vlm = self.model.qwen_vl_interface.model
        if hasattr(vlm, "gradient_checkpointing_enable"):
            vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        dit = getattr(self.model.action_model, "model", None)
        if dit is not None:
            dit.gradient_checkpointing = True

    def _load_init_checkpoint(self, directory: str) -> None:
        path = Path(directory)
        if path.is_dir():
            path = path / "model.safetensors"
        if not path.is_file():
            raise FileNotFoundError(f"EgoQwen init checkpoint not found: {path}")
        from safetensors.torch import load_file

        raw = load_file(str(path))
        stripped = {_strip_checkpoint_key(key): value for key, value in raw.items()}
        if self.config.embodiment == "robocasa365" and not self.config.use_goal_image_flow:
            # S5 initialization has a DINO encoder and four goal-flow parameters.
            # Only these known, unused vision weights may be dropped. The action
            # and VLM tensors still load strictly, as does the final 1373-tensor model.
            unused = {
                key
                for key in stripped
                if key.startswith("_target_encoder.")
                or key
                in {
                    "action_model.img_in_proj.weight",
                    "action_model.img_in_proj.bias",
                    "action_model.img_out_proj.weight",
                    "action_model.img_out_proj.bias",
                }
            }
            if unused:
                logger.info("Dropping %d unused S5 goal-image tensors.", len(unused))
                stripped = {key: value for key, value in stripped.items() if key not in unused}
        incompatible = self.model.load_state_dict(stripped, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "Initialization checkpoint does not match Qwen_PI. "
                f"missing={incompatible.missing_keys[:12]} "
                f"unexpected={incompatible.unexpected_keys[:12]}"
            )
        logger.info("Loaded initialization weights from %s (%d tensors).", path, len(stripped))

    def _training_batch(self, batch: dict[str, Tensor]) -> dict[str, Any]:
        samples = self.adapter.samples_from_batch(batch, training=True)
        device = self._device()
        qwen_inputs = self._qwen_inputs(samples)
        result = {
            "qwen_inputs": qwen_inputs,
            "actions": stack_vector(samples, "actions", np.float32).to(device),
            "action_mask": stack_vector(samples, "action_mask", bool).to(device),
            "state": stack_vector(samples, "state", np.float32).to(device),
        }
        if self.config.use_goal_image_flow:
            result["goal_pixel_values"] = goal_pixel_values(samples).to(device)
        return result

    def _qwen_inputs(self, samples: list[dict]) -> dict[str, Tensor]:
        images: list[list] = []
        masks: list[list[bool]] = []
        for sample in samples:
            cameras = list(sample["image"])
            images.append([sample["image"][camera] for camera in cameras])
            image_mask = sample.get("image_mask", {})
            masks.append([bool(image_mask.get(camera, True)) for camera in cameras])
        return self.model.qwen_vl_interface.build_qwenvl_inputs(
            images=images,
            instructions=[str(sample["prompt"]) for sample in samples],
            image_mask=masks,
            robot_types=[str(sample["robot_type"]) for sample in samples],
        )

    def _unnormalize_actions(self, normalized: np.ndarray) -> np.ndarray:
        if self._unnormalize is None:
            from lerobot.policies.ego_qwen.vendor.data.transform.pi_transforms import Unnormalize
            from lerobot.policies.ego_qwen.vendor.utils.pi_utils import normalize as pi_normalize

            if not self.config.norm_stats_path:
                raise ValueError("EgoQwen requires --policy.norm_stats_path.")
            self._unnormalize = Unnormalize(
                {"actions": pi_normalize.load(self.config.norm_stats_path)["actions"]}, use_quantiles=True
            )
        restored = self._unnormalize({"actions": np.asarray(normalized, dtype=np.float32)})
        return np.asarray(restored["actions"], dtype=np.float32)

    def _device(self) -> torch.device:
        return next(self.model.parameters()).device


def _strip_checkpoint_key(key: str) -> str:
    for prefix in _CHECKPOINT_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _predict_example(sample: dict) -> dict:
    cameras = list(sample["image"])
    image_mask = sample.get("image_mask", {})
    return {
        "image": [sample["image"][camera] for camera in cameras],
        "lang": str(sample["prompt"]),
        "image_mask": [bool(image_mask.get(camera, True)) for camera in cameras],
        "robot_type": str(sample["robot_type"]),
        "state": np.asarray(sample["state"], dtype=np.float32),
    }


def _scalar(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return float(value.detach().item())
    return float(value)
