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
"""Camera history for closed-loop rollouts."""

from __future__ import annotations

from collections import deque

import numpy as np


class ObservationHistory:
    """Camera frames of the last control steps, for the model's history offsets.

    Append the frames of every control step (also the steps that execute queued actions).
    Before the episode has enough frames, the oldest one is repeated.
    """

    def __init__(self, offsets: tuple[int, ...], cameras: tuple[str, ...]):
        self.offsets = offsets
        self.cameras = cameras
        self.frames: deque[dict[str, np.ndarray]] = deque(maxlen=1 - offsets[0])

    def reset(self) -> None:
        self.frames.clear()

    def append(self, frames: dict[str, np.ndarray]) -> None:
        """``frames`` maps each camera to its current ``(H, W, 3)`` uint8 image."""
        self.frames.append({cam: np.array(frames[cam], dtype=np.uint8, copy=True) for cam in self.cameras})

    def stacked(self) -> dict[str, np.ndarray]:
        """``(T, H, W, 3)`` uint8 frames per camera, oldest first."""
        if not self.frames:
            raise ValueError("Append the current observation first.")
        last = len(self.frames) - 1
        return {
            cam: np.stack([self.frames[max(0, last + offset)][cam] for offset in self.offsets]) for cam in self.cameras
        }
