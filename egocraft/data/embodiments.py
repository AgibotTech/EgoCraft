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
"""The 52-d action space shared by people and robots, and how a LeRobot dataset maps onto it.

Each arm owns 26 slots, the left arm 0-25 and the right arm 26-51: end-effector xyz (3) and
rotation vector (3) in the head-camera frame, then up to 20 effector channels (1 for a parallel
gripper, 20 for a dexterous hand). Unused slots are masked out of the loss.

A LeRobot dataset stores, per arm in that order, ``[xyz, rotvec, effector]``:

* ``observation.state``: the absolute head-frame pose and effector.
* ``action``: the absolute target pose and effector of each future step.

On the canvas the action pose becomes a delta relative to the current pose (translation
difference, rotation ``target * current^-1``); effector channels stay absolute.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

CANVAS_DIM = 52
ARM_SLOTS = 26
POSE_DIM = 6
MAX_EFFECTOR_DIM = ARM_SLOTS - POSE_DIM


def _array(value: Any, width: int) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    value = np.asarray(value, dtype=np.float32)
    if value.ndim < 1 or value.shape[-1] != width or not np.isfinite(value).all():
        raise ValueError(f"Expected finite {width}-d values, got shape {value.shape}.")
    return value


@dataclass(frozen=True)
class Embodiment:
    """One or two arms with ``effector_dim`` effector channels each.

    ``cameras`` are the dataset camera keys without the ``observation.images.`` prefix; the
    first is the head camera, whose frame the poses are expressed in.
    """

    cameras: tuple[str, ...]
    num_arms: int = 2
    effector_dim: int = 1
    fps: int = 0

    def __post_init__(self) -> None:
        if not self.cameras:
            raise ValueError("Set at least one camera.")
        if self.num_arms not in (1, 2):
            raise ValueError(f"num_arms must be 1 or 2, got {self.num_arms}.")
        if not 1 <= self.effector_dim <= MAX_EFFECTOR_DIM:
            raise ValueError(f"effector_dim must be in [1, {MAX_EFFECTOR_DIM}], got {self.effector_dim}.")

    @classmethod
    def from_action_mask(cls, cameras: tuple[str, ...], action_mask: tuple[bool, ...]) -> Embodiment:
        """The embodiment a model config was trained for."""
        num_arms = 2 if any(action_mask[ARM_SLOTS:]) else 1
        return cls(tuple(cameras), num_arms, sum(action_mask[:ARM_SLOTS]) - POSE_DIM)

    @property
    def arm_dim(self) -> int:
        return POSE_DIM + self.effector_dim

    @property
    def dim(self) -> int:
        """Width of ``observation.state`` and ``action`` in the dataset."""
        return self.num_arms * self.arm_dim

    @property
    def slots(self) -> list[int]:
        return [arm * ARM_SLOTS + i for arm in range(self.num_arms) for i in range(self.arm_dim)]

    @property
    def action_mask(self) -> tuple[bool, ...]:
        slots = set(self.slots)
        return tuple(index in slots for index in range(CANVAS_DIM))

    def _canvas(self, value: np.ndarray) -> np.ndarray:
        out = np.zeros((*value.shape[:-1], CANVAS_DIM), dtype=np.float32)
        out[..., self.slots] = value
        return out

    @property
    def _poses(self) -> list[slice]:
        return [slice(arm * self.arm_dim, arm * self.arm_dim + POSE_DIM) for arm in range(self.num_arms)]

    def pack_state(self, value: Any) -> np.ndarray:
        return self._canvas(_array(value, self.dim))

    def pack_actions(self, value: Any, action_is_pad: np.ndarray | None = None, state: Any = None) -> np.ndarray:
        """Absolute targets ``(T, dim)`` to canvas actions relative to ``state``.

        Padded steps past the episode end command no pose change.
        """
        actions = _array(value, self.dim).copy()
        current = _array(state, self.dim)
        for pose in self._poses:
            target, now = actions[..., pose], np.broadcast_to(current[..., pose], actions[..., pose].shape)
            actions[..., pose.start : pose.start + 3] = target[..., :3] - now[..., :3]
            relative = (
                Rotation.from_rotvec(target[..., 3:].reshape(-1, 3))
                * Rotation.from_rotvec(now[..., 3:].reshape(-1, 3)).inv()
            )
            actions[..., pose.start + 3 : pose.stop] = relative.as_rotvec().reshape(target[..., 3:].shape)
            if action_is_pad is not None:
                actions[np.asarray(action_is_pad, dtype=bool), pose] = 0
        return self._canvas(actions)

    def to_native(self, value: Any, state: Any) -> np.ndarray:
        """Unnormalized canvas actions back to absolute targets in the dataset layout."""
        actions = _array(value, CANVAS_DIM)[..., self.slots].copy()
        current = _array(state, self.dim)
        for pose in self._poses:
            delta, now = actions[..., pose], np.broadcast_to(current[..., pose], actions[..., pose].shape)
            actions[..., pose.start : pose.start + 3] = delta[..., :3] + now[..., :3]
            absolute = Rotation.from_rotvec(delta[..., 3:].reshape(-1, 3)) * Rotation.from_rotvec(
                now[..., 3:].reshape(-1, 3)
            )
            actions[..., pose.start + 3 : pose.stop] = absolute.as_rotvec().reshape(delta[..., 3:].shape)
        return actions
