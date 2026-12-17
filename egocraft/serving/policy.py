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
"""Inference: raw observations in, absolute dataset-layout actions out."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..data.embodiments import Embodiment
from ..data.normalize import QuantileNormalizer
from ..data.transforms import SampleTransform
from ..model import EgoCraftModel, build_vlm_inputs, load_processor, processor_source


class EgoCraftPolicy:
    """A trained EgoCraft model with its normalizer and embodiment.

    ``predict`` takes per-camera frame stacks (the configured history offsets), the raw
    dataset-layout state and the task instruction, and returns the full action chunk.
    """

    def __init__(
        self,
        model: EgoCraftModel,
        normalizer: QuantileNormalizer,
        embodiment: Embodiment,
        processor_source: str,
        device: str | torch.device = "cuda",
    ):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.embodiment = embodiment
        self.normalizer = normalizer
        self.processor = load_processor(processor_source)
        self.transform = SampleTransform(model.config, embodiment, normalizer, training=False)

    @classmethod
    def from_pretrained(
        cls,
        directory: str | Path,
        *,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float32,
    ) -> EgoCraftPolicy:
        """Load a ``pretrained/`` directory written by training (it holds ``norm_stats.json``)."""
        model = EgoCraftModel.from_pretrained(directory, dtype=dtype)
        return cls(
            model,
            QuantileNormalizer.load(directory),
            Embodiment.from_action_mask(model.config.cameras, model.config.action_mask),
            processor_source(directory, model.config),
            device=device,
        )

    @torch.no_grad()
    def predict_canvas(
        self,
        frames: dict[str, np.ndarray],
        state: np.ndarray,
        prompt: str,
        noise: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Unnormalized canvas actions ``(chunk_size, 52)``."""
        sample = self.transform(frames, state, prompt)
        # Qwen3.5's linear attention only applies the padding mask for batches larger than one,
        # so a single query runs as a batch of two identical samples.
        inputs = build_vlm_inputs(self.processor, [sample["images"]] * 2, [sample["prompt"]] * 2)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        state_tensor = torch.from_numpy(np.stack([sample["state"]] * 2)).to(self.device)
        if noise is not None:
            noise = noise.reshape(1, *noise.shape[-2:]).expand(2, -1, -1)
        normalized = self.model.predict_action(inputs, state_tensor, noise=noise)[0]
        return self.normalizer.unnormalize("actions", normalized.float().cpu().numpy())

    def predict(self, frames: dict[str, np.ndarray], state: np.ndarray, prompt: str, **kwargs: Any) -> np.ndarray:
        """Absolute targets in the dataset layout, ``(chunk_size, dim)``."""
        return self.embodiment.to_native(self.predict_canvas(frames, state, prompt, **kwargs), state)
