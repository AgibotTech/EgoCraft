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
"""Raw observation (and action chunk) to a model sample, shared by training and inference."""

from __future__ import annotations

import random
from typing import Any

import numpy as np

from ..model.config import EgoCraftConfig
from .embodiments import Embodiment
from .image import color_jitter, resize_with_pad, to_uint8_frames
from .normalize import QuantileNormalizer


class SampleTransform:
    """Build ``{"images", "prompt", "state", "actions"?, "goal_image"?}`` for one sample.

    ``images`` lists the history frames of every camera (camera-major, oldest first), then
    the current frame of every camera, all resized with padding. Training applies one color
    jitter to all of them. State and actions are packed onto the canvas and normalized.
    """

    def __init__(
        self,
        config: EgoCraftConfig,
        embodiment: Embodiment,
        normalizer: QuantileNormalizer,
        *,
        training: bool,
        color_jitter: float = 0.2,
    ):
        self.config = config
        self.embodiment = embodiment
        self.normalizer = normalizer
        self.training = training
        self.color_jitter = color_jitter

    def __call__(
        self,
        frames: dict[str, Any],
        state: Any,
        prompt: str,
        actions: Any | None = None,
        action_is_pad: Any | None = None,
        rng: random.Random | None = None,
    ) -> dict[str, Any]:
        """``frames`` maps each camera to its ``len(observation_history_offsets)`` frames.

        With goal-image flow, the head camera carries one more frame: the goal.
        """
        height, width = self.config.image_resolution
        num_frames = len(self.config.observation_history_offsets)
        stacks, goal = [], None
        for index, camera in enumerate(self.embodiment.cameras):
            stack = to_uint8_frames(frames[camera])
            if index == 0 and self.config.use_goal_image_flow and len(stack) == num_frames + 1:
                stack, goal = stack[:-1], stack[-1]
            if len(stack) != num_frames:
                raise ValueError(f"Camera {camera} has {len(stack)} frames, expected {num_frames}.")
            stacks.append([resize_with_pad(frame, height, width) for frame in stack])
        images = [frame for stack in stacks for frame in stack[:-1]] + [stack[-1] for stack in stacks]
        if self.training:
            images = color_jitter(images, self.color_jitter, rng)

        prompt = str(prompt).strip()
        if not prompt:
            raise ValueError("EgoCraft needs a non-empty task instruction.")
        state = np.asarray(state)
        sample = {
            "images": images,
            "prompt": prompt,
            "state": self.normalizer.normalize("state", self.embodiment.pack_state(state)),
        }
        if actions is not None:
            pad = None if action_is_pad is None else np.asarray(action_is_pad, dtype=bool)
            packed = self.embodiment.pack_actions(np.asarray(actions), pad, state)
            sample["actions"] = self.normalizer.normalize("actions", packed)
        if self.config.use_goal_image_flow:
            if goal is None and self.training:
                raise ValueError("Goal-image flow training needs the future head frame.")
            if goal is not None:
                sample["goal_image"] = resize_with_pad(goal, height, width)
        return sample
