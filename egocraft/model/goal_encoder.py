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
"""Frozen DINOv3 encoder of the goal image."""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from transformers import DINOv3ViTModel

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class DINOv3GoalEncoder(nn.Module):
    """Frozen DINOv3 patch tokens, ``(B, (image_size / patch)^2, hidden)``.

    The CLS and register tokens are dropped so the output is a square grid.
    The module stays in eval mode and never receives gradients.
    """

    def __init__(self, model_name: str, image_size: int = 224):
        super().__init__()
        self.image_size = image_size
        self.register_buffer("_pixel_mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_pixel_std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.model = DINOv3ViTModel.from_pretrained(model_name, dtype=torch.float32)
        config = self.model.config
        grid, remainder = divmod(image_size, int(config.patch_size))
        if remainder:
            raise ValueError(f"image_size={image_size} is not divisible by patch_size={config.patch_size}.")
        self.num_tokens = grid * grid
        self.out_dim = int(config.hidden_size)
        self._num_prefix_tokens = 1 + int(config.num_register_tokens)
        self.eval()
        self.requires_grad_(False)

    def train(self, mode: bool = True) -> DINOv3GoalEncoder:
        return super().train(False)

    @torch.no_grad()
    def encode(self, goal_pixels: Tensor, microbatch_size: int = 64) -> Tensor:
        """Encode ``(B, 3, H, W)`` pixels in ``[0, 1]`` to ``(B, num_tokens, out_dim)``."""
        pixels = goal_pixels.to(dtype=self._pixel_mean.dtype)
        if pixels.shape[-2:] != (self.image_size, self.image_size):
            pixels = F.interpolate(
                pixels,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        pixels = (pixels - self._pixel_mean) / self._pixel_std
        params = next(self.model.parameters())
        chunks = []
        for start in range(0, pixels.shape[0], microbatch_size):
            chunk = pixels[start : start + microbatch_size].to(dtype=params.dtype, device=params.device)
            hidden = self.model(pixel_values=chunk).last_hidden_state
            chunks.append(hidden[:, self._num_prefix_tokens :, :].float())
        return torch.cat(chunks, dim=0).detach()
