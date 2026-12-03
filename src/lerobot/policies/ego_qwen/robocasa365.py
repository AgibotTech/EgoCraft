"""RoboCasa365 native controller layout and history, matching the 150k evaluator.

No controller scale, achieved-pose delta, G2 kinematics or second normalization
is applied. State19/action15 are the OpenWAM training representation.
"""

from __future__ import annotations

import hashlib
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

PACK_INDICES = (0, 1, 2, 3, 4, 5, 6, 46, 47, 48, 49, 50)
CAMERAS = ("robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right")
IMAGE_SLOTS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
OFFSETS = (-6, -4, -2, 0)
NORM_SHA256 = "e43de1675eaa637fa74e11e65d32b0b7ffea293f8498831852e784e049de83ed"


def action_mask() -> np.ndarray:
    mask = np.zeros(52, dtype=bool)
    mask[list(PACK_INDICES)] = True
    return mask


def _array(value: Any, width: int) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    value = np.asarray(value, dtype=np.float32)
    if value.ndim < 1 or value.shape[-1] != width or not np.isfinite(value).all():
        raise ValueError(f"Expected finite RoboCasa365 {width}D values.")
    return value


def _rotvec(basis: np.ndarray) -> np.ndarray:
    x, y = basis[..., :3], basis[..., 3:]
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norm < 1e-6):
        raise ValueError("Degenerate RoboCasa365 rotation.")
    x = x / norm
    y = y - np.sum(x * y, axis=-1, keepdims=True) * x
    norm = np.linalg.norm(y, axis=-1, keepdims=True)
    if np.any(norm < 1e-6):
        raise ValueError("Collinear RoboCasa365 rotation.")
    y = y / norm
    matrix = np.stack([x, y, np.cross(x, y)], axis=-1)
    return Rotation.from_matrix(matrix.reshape(-1, 3, 3)).as_rotvec().reshape(*basis.shape[:-1], 3)


def pack_state(value: Any) -> np.ndarray:
    value = _array(value, 19)
    out = np.zeros((*value.shape[:-1], 52), dtype=np.float32)
    out[..., :3], out[..., 3:6], out[..., 6] = value[..., :3], _rotvec(value[..., 3:9]), value[..., 9]
    out[..., 46:49], out[..., 49:52] = value[..., 10:13], _rotvec(value[..., 13:19])
    return out


def pack_actions(value: Any) -> np.ndarray:
    value = _array(value, 15)
    out = np.zeros((*value.shape[:-1], 52), dtype=np.float32)
    out[..., :3], out[..., 3:6], out[..., 6] = value[..., :3], _rotvec(value[..., 3:9]), value[..., 9]
    out[..., 46:51] = value[..., 10:15]
    return out


def native_actions(value: Any, *, base_mode_gate: bool = False) -> np.ndarray:
    out = _array(value, 52)[..., PACK_INDICES].copy()
    out[..., :6] = np.clip(out[..., :6], -1, 1)
    out[..., 6] = np.where(-out[..., 6] >= 0.5, 1, -1)
    out[..., 11] = np.where(out[..., 11] >= 0.5, 1, -1)
    if base_mode_gate:
        out[..., 7:10] = np.where((out[..., 11] < 0)[..., None], 0, out[..., 7:10])
    return out


def _uint8_frames(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    if np.issubdtype(value.dtype, np.floating):
        value = (255 * value).astype(np.uint8)
    if value.ndim == 4 and value.shape[-1] != 3 and value.shape[1] == 3:
        value = value.transpose(0, 2, 3, 1)
    if value.ndim != 4 or value.shape[-1] != 3 or value.dtype != np.uint8:
        raise ValueError(f"Expected uint8 THWC or TCHW history, got {value.shape}/{value.dtype}.")
    return value


def samples_from_batch(config, batch: dict, *, training: bool) -> list[dict]:
    from .vendor.data.s_color_jitter import SFTColorJitterImages
    from .vendor.data.transform.pi_transforms import Normalize, ResizeImages
    from .vendor.utils.pi_utils.normalize import load

    cached = getattr(config, "_robocasa365_transforms", None)
    if cached is None:
        path = Path(config.norm_stats_path)
        path = path / "norm_stats.json" if path.is_dir() else path
        if hashlib.sha256(path.read_bytes()).hexdigest() != NORM_SHA256:
            raise ValueError("RoboCasa365 normalization differs from the frozen 150k recipe.")
        cached = (
            Normalize(load(config.norm_stats_path), use_quantiles=True),
            ResizeImages(*config.image_resolution),
        )
        config._robocasa365_transforms = cached
    normalizer, resize = cached
    samples = []
    for i in range(len(batch[OBS_STATE])):
        frames = [_uint8_frames(batch[f"{OBS_IMAGES}.{cam}"][i]) for cam in CAMERAS]
        if any(len(value) != len(config.observation_history_offsets) for value in frames):
            raise ValueError("Each RoboCasa365 camera must contain the configured history frames.")
        # Exact upstream insertion order: 3 old left, 3 old wrist, 3 old right,
        # followed by the three current views. This is 12 independent images.
        images = {
            f"{slot}_hist_{t}": frame
            for slot, stack in zip(IMAGE_SLOTS, frames, strict=True)
            for t, frame in enumerate(stack[:-1])
        }
        images.update({slot: stack[-1] for slot, stack in zip(IMAGE_SLOTS, frames, strict=True)})
        task = batch["task"][i] if isinstance(batch["task"], (list, tuple)) else batch["task"]
        prompt = str(task).strip()
        if not prompt or prompt == "description unavailable":
            raise ValueError("RoboCasa365 requires an unchanged nonempty task instruction.")
        sample = {
            "state": pack_state(batch[OBS_STATE][i]),
            "image": images,
            "image_mask": dict.fromkeys(images, True),
            "prompt": prompt,
            "robot_type": "robocasa365",
            "domain_id": 10,
            "action_mask": action_mask(),
        }
        if ACTION in batch:
            actions = pack_actions(batch[ACTION][i])
            if "action_is_pad" in batch:
                pad = np.asarray(batch["action_is_pad"][i].cpu(), dtype=bool)
                actions[pad, :6] = 0
                actions[pad, 46:50] = 0
            sample["actions"] = actions
        elif training:
            raise KeyError("Training requires action targets.")
        sample = resize(sample)
        if training:
            sample = SFTColorJitterImages()(sample)
        samples.append(normalizer(sample))
    return samples


def state19_from_observation(obs: dict) -> np.ndarray:
    def rot6d(quaternion):
        matrix = Rotation.from_quat(np.asarray(quaternion, np.float32).reshape(-1)[:4]).as_matrix()
        return np.concatenate([matrix[:, 0], matrix[:, 1]])

    # OpenWAM maps finger separation to the training gripper OPEN command.
    return np.concatenate(
        [
            np.asarray(obs["state.end_effector_position_relative"]).reshape(-1)[:3],
            rot6d(obs["state.end_effector_rotation_relative"]),
            [
                np.clip(
                    2.0
                    * float(
                        np.asarray(obs["state.gripper_qpos"], np.float32)[0]
                        - np.asarray(obs["state.gripper_qpos"], np.float32)[1]
                    )
                    / 0.1
                    - 1.0,
                    -1.0,
                    1.0,
                )
            ],
            np.asarray(obs["state.base_position"]).reshape(-1)[:3],
            rot6d(obs["state.base_rotation"]),
        ]
    ).astype(np.float32)


def environment_action(command: Any) -> dict[str, np.ndarray]:
    value = _array(command, 12)
    if value.shape != (12,):
        raise ValueError("Expected a single native12 command.")
    return {
        name: value[start:end]
        for name, start, end in (
            ("action.end_effector_position", 0, 3),
            ("action.end_effector_rotation", 3, 6),
            ("action.gripper_close", 6, 7),
            ("action.base_motion", 7, 11),
            ("action.control_mode", 11, 12),
        )
    }


class RoboCasa365History:
    """Append one observation EVERY control step, including queued-action steps."""

    def __init__(self, offsets: tuple[int, ...] = OFFSETS):
        if (
            not offsets
            or offsets[-1] != 0
            or any(a >= b for a, b in zip(offsets, offsets[1:], strict=False))
            or any(x > 0 for x in offsets)
        ):
            raise ValueError("History offsets must increase strictly and end at zero.")
        self.offsets = offsets
        self.frames: deque[dict[str, np.ndarray]] = deque(maxlen=1 - offsets[0])

    def reset(self) -> None:
        self.frames.clear()

    def append(self, obs: dict) -> None:
        self.frames.append({cam: np.array(obs[f"video.{cam}"], dtype=np.uint8, copy=True) for cam in CAMERAS})

    def batch(self, obs: dict, *, device: str = "cpu") -> dict:
        if not self.frames:
            raise ValueError("Append the current control-step observation before making a batch.")
        batch = {
            f"{OBS_IMAGES}.{cam}": torch.from_numpy(
                np.stack([self.frames[max(0, len(self.frames) - 1 + offset)][cam] for offset in self.offsets])
            )
            .permute(0, 3, 1, 2)
            .unsqueeze(0)
            .to(device)
            for cam in CAMERAS
        }
        batch[OBS_STATE] = torch.from_numpy(state19_from_observation(obs)).unsqueeze(0).to(device)
        batch["task"] = [str(obs["annotation.human.task_description"])]
        return batch
