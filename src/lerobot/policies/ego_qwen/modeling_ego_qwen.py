#!/usr/bin/env python

from __future__ import annotations

import logging
import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import DTypeLike
from torch import Tensor

from lerobot.policies.pretrained import PreTrainedPolicy

from .configuration_ego_qwen import EgoQwenConfig

logger = logging.getLogger(__name__)

_CHECKPOINT_PREFIXES = (
    "_task_model._backbone.",
    "module._task_model._backbone.",
)
_CAMERA_KEYS = (
    "observation.images.top_head",
    "observation.images.hand_left",
    "observation.images.hand_right",
)
_GOAL_CAMERA_PREFERENCE = ("base_0_rgb", "top_head")


def ensure_forge_importable() -> None:
    try:
        import forge_universal  # noqa: F401
    except ImportError:
        forge_src = Path(__file__).resolve().parents[5] / "forge" / "src"
        if not (forge_src / "forge_universal").is_dir():
            raise ImportError(
                f"forge_universal is not importable and was not found at {forge_src}."
            ) from None
        sys.path.insert(0, str(forge_src))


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


class EgoQwenForgeAdapter:
    """Per-sample Forge transforms for one hand.

    Reindex, the head-frame adapter, resize, pad, the layout mask and quantile
    normalization stay in Forge. This only unpacks the LeRobot batch and calls them.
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
            if fps is not None and fps != 30:
                raise ValueError(f"EgoQwen expects 30 fps, got {fps}.")
            self._features = features
        return self._features

    def _pipeline(self, with_actions: bool, *, training: bool) -> list:
        cached = self._pipelines.get((with_actions, training))
        if cached is not None:
            return cached
        if not self.config.norm_stats_path:
            raise ValueError("EgoQwen requires --policy.norm_stats_path.")
        ensure_forge_importable()
        from forge_universal.data.dataset.g2_lerobot import split_camera_goals
        from forge_universal.data.pack52 import adapter_for, valid_action_mask
        from forge_universal.data.transform import pi_transforms as transforms

        height, width = self.config.image_resolution

        robot_type = self.config.robot_type
        forge_kind = self.config.forge_kind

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

        steps: list = [
            transforms.ReindexStatesAndActions([self._dataset_features()]),
            force_robot_type,
            transforms.RepackTransform(
                {
                    "images": {
                        "top_head": "observation.images.top_head",
                        "hand_left": "observation.images.hand_left",
                        "hand_right": "observation.images.hand_right",
                    },
                    "state": "observation.state",
                    "actions": "action",
                    "prompt": "prompt",
                    "robot_type": "robot_type",
                }
            ),
            drop_future_wrists,
            split_head_goal,
            adapter_for(forge_kind),
            transforms.ResizeImages(height, width),
        ]
        if training:
            # Same step as the Forge SFT: current cameras only, after resize and
            # before the 52-d pad. Defaults are brightness/contrast/saturation 0.2.
            from forge_universal.data.s_color_jitter import SFTColorJitterImages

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
                    robot_type_to_layout_mask={robot_type: list(valid_action_mask(forge_kind))},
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
        images = {key: batch[key] for key in _CAMERA_KEYS}
        state = batch["observation.state"]
        action = batch.get("action")
        batch_size = int(state.shape[0])
        has_actions = isinstance(action, torch.Tensor)
        if training and not has_actions:
            raise KeyError("Training batch is missing `action`.")
        pipeline = self._pipeline(has_actions, training=training)
        prepared: list[dict] = []
        for index in range(batch_size):
            top = _camera_frame(images["observation.images.top_head"], index)
            if training and (top.ndim != 4 or top.shape[0] < 2):
                raise ValueError(
                    "Training needs the current and future top_head frames. "
                    f"Got shape {top.shape}. image_observation_delta_indices must be [0, chunk_size] "
                    "and the dataset must be 30 fps."
                )
            sample = {
                "observation.images.top_head": top,
                "observation.images.hand_left": _first_time(
                    _camera_frame(images["observation.images.hand_left"], index)
                ),
                "observation.images.hand_right": _first_time(
                    _camera_frame(images["observation.images.hand_right"], index)
                ),
                "observation.state": _as_numpy(state[index]),
                "prompt": _prompt_at(batch, index),
                "robot_type": self.config.robot_type,
            }
            if isinstance(action, torch.Tensor):
                sample["action"] = _as_numpy(action[index])
            for step in pipeline:
                sample = step(sample)
            if training and "goal_image" not in sample:
                raise ValueError("Training requires a future top_head goal image.")
            prepared.append(sample)
        return prepared


class EgoQwenPolicy(PreTrainedPolicy):
    """LeRobot wrapper around Forge ``Qwen_PI`` for one G2 hand.

    ``forward`` builds the same ``qwen_inputs`` / padded quantile actions / goal pixels
    the Forge task consumes, then returns that task's action loss plus the weighted
    goal-image loss. The Forge checkpoint is a task-model safetensors file, not a
    LeRobot ``config.json`` repo, so it is loaded here instead of through
    ``from_pretrained``.
    """

    config_class = EgoQwenConfig
    name = "egoqwen"

    def __init__(self, config: EgoQwenConfig, **kwargs: Any):
        kwargs.pop("load_init_checkpoint", None)
        super().__init__(config)
        config.validate_features()
        self.config = config
        ensure_forge_importable()
        from forge_universal.model.base_model.qwen3_starvla.qwen_pi import Qwen_PI

        self.model = Qwen_PI(config=self._framework_config())
        self._enable_checkpointing()
        if config.init_checkpoint:
            self._load_forge_checkpoint(config.init_checkpoint)
        self.adapter = EgoQwenForgeAdapter(config)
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
        """Load a LeRobot checkpoint without also reading the Forge init weights."""
        from lerobot.configs.policies import PreTrainedConfig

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

    def _framework_config(self):
        from forge_universal.data.pack52 import valid_action_mask
        from omegaconf import OmegaConf

        # Same graph as forge_universal.training.geniesim_s4.build_model_config, then the
        # qwenA SFT overrides. Built here so training does not import the Forge trainer.
        gripper_mask = list(valid_action_mask("90d"))
        wuji_mask = list(valid_action_mask("wuji"))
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
        }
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
                        "gradient_checkpointing": True,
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
                        "num_inference_timesteps": 4,
                        "use_embodiment_tokens": False,
                        "tokens_per_embodiment": 1,
                        "use_embodiment_learnable_tokens": False,
                        "use_future_vision_tokens": False,
                        "use_goal_img_flow": True,
                        "use_action_learnable_tokens": True,
                        "use_state_learnable_tokens": True,
                        "layerwise_final_norm": False,
                        "goal_img_vlm_dim": 2560,
                        "goal_img_stats_path": "",
                        "img_loss_weight": 1.0,
                        "target_encoder": "dinov3",
                        "target_encoder_path": self.config.dino_model_name,
                        "target_encoder_image_size": 224,
                        "target_encoder_pool": 1,
                        "target_encoder_dim": 384,
                        "target_flow_space": "native",
                        "target_standardize": False,
                        "num_embodiments": 9,
                        "robot_type_to_id": robot_ids,
                        "robot_type_to_action_mask": masks,
                        "use_wrist_dino": self.config.use_wrist_dino,
                        "dropout_wrist_dino": self.config.use_wrist_dino,
                        "wrist_dino_dropout_prob": 0.5,
                        "compact_wrist_dino": True,
                        "share_diffusion_conditioning": True,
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
        vlm = self.model.qwen_vl_interface.model
        if hasattr(vlm, "gradient_checkpointing_enable"):
            vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        dit = getattr(self.model.action_model, "model", None)
        if dit is not None:
            dit.gradient_checkpointing = True

    def _load_forge_checkpoint(self, directory: str) -> None:
        path = Path(directory)
        if path.is_dir():
            path = path / "model.safetensors"
        if not path.is_file():
            raise FileNotFoundError(f"EgoQwen init checkpoint not found: {path}")
        from safetensors.torch import load_file

        raw = load_file(str(path))
        stripped = {_strip_checkpoint_key(key): value for key, value in raw.items()}
        incompatible = self.model.load_state_dict(stripped, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "Forge checkpoint does not match Qwen_PI. "
                f"missing={incompatible.missing_keys[:12]} "
                f"unexpected={incompatible.unexpected_keys[:12]}"
            )
        logger.info("Loaded Forge init weights from %s (%d tensors).", path, len(stripped))

    def get_optim_params(self) -> list[dict[str, Any]]:
        from forge_universal.model.task.qwen3_starvla_task_flow import _build_starvla_optim_groups

        groups = _build_starvla_optim_groups(
            self.model,
            lr_mult_vlm=0.4,
            lr_mult_action=4.0,
            decay_mult_vlm=0.0,
            decay_mult_action=1.0,
            action_no_decay_split=True,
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

    def reset(self) -> None:
        self._action_queue: deque[Tensor] = deque([], maxlen=self.config.n_action_steps)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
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

    def _training_batch(self, batch: dict[str, Tensor]) -> dict[str, Any]:
        samples = self.adapter.samples_from_batch(batch, training=True)
        device = self._device()
        qwen_inputs = self._qwen_inputs(samples)
        return {
            "qwen_inputs": qwen_inputs,
            "actions": stack_vector(samples, "actions", np.float32).to(device),
            "action_mask": stack_vector(samples, "action_mask", bool).to(device),
            "state": stack_vector(samples, "state", np.float32).to(device),
            "goal_pixel_values": goal_pixel_values(samples).to(device),
        }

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

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        del kwargs
        samples = self.adapter.samples_from_batch(batch, training=False)
        examples = [_predict_example(sample) for sample in samples]
        normalized = self.model.predict_action(examples)["normalized_actions"]
        actions = self._unnormalize_actions(normalized)
        return torch.from_numpy(np.ascontiguousarray(actions)).to(device=self._device(), dtype=torch.float32)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        self.eval()
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch, **kwargs)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()

    def _unnormalize_actions(self, normalized: np.ndarray) -> np.ndarray:
        if self._unnormalize is None:
            from forge_universal.data.transform.pi_transforms import Unnormalize
            from forge_universal.utils.pi_utils import normalize as pi_normalize

            if not self.config.norm_stats_path:
                raise ValueError("EgoQwen requires --policy.norm_stats_path.")
            self._unnormalize = Unnormalize(
                pi_normalize.load(self.config.norm_stats_path), use_quantiles=True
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
