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
"""Batch samples and build the Qwen3.5-VL inputs, on CPU (in dataloader workers)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from ..model.vlm import build_vlm_inputs, load_processor


class EgoCraftCollator:
    """Picklable collate function; each worker loads its own copy of the Qwen processor."""

    def __init__(self, processor_source: str):
        self.processor_source = processor_source
        self._processor = None

    @property
    def processor(self):
        if self._processor is None:
            self._processor = load_processor(self.processor_source)
        return self._processor

    def __getstate__(self) -> dict[str, Any]:
        return {"processor_source": self.processor_source, "_processor": None}

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        batch: dict[str, Any] = {
            "qwen_inputs": build_vlm_inputs(
                self.processor, [s["images"] for s in samples], [s["prompt"] for s in samples]
            ),
            "state": torch.from_numpy(np.stack([s["state"] for s in samples])),
        }
        if "actions" in samples[0]:
            batch["actions"] = torch.from_numpy(np.stack([s["actions"] for s in samples]))
        if "goal_image" in samples[0]:
            goals = np.stack([s["goal_image"] for s in samples]).transpose(0, 3, 1, 2)
            batch["goal_pixels"] = torch.from_numpy(np.ascontiguousarray(goals)).float() / 255.0
        return batch
