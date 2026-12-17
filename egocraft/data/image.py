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
"""Image conversion, aspect-preserving resize and color jitter."""

from __future__ import annotations

import random

import numpy as np
import torch
from PIL import Image, ImageEnhance


def to_uint8_frames(value: torch.Tensor | np.ndarray) -> np.ndarray:
    """``(T, C, H, W)`` / ``(T, H, W, C)`` uint8 or ``[0, 1]`` float to ``(T, H, W, C)`` uint8."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    if np.issubdtype(value.dtype, np.floating):
        value = np.clip(np.rint(255 * value), 0, 255).astype(np.uint8)
    if value.ndim == 3:
        value = value[None]
    if value.ndim == 4 and value.shape[-1] != 3 and value.shape[1] == 3:
        value = value.transpose(0, 2, 3, 1)
    if value.ndim != 4 or value.shape[-1] != 3 or value.dtype != np.uint8:
        raise ValueError(f"Expected RGB frames as THWC or TCHW, got {value.shape}/{value.dtype}.")
    return value


def resize_with_pad(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize ``HWC`` uint8 keeping the aspect ratio, then zero-pad to ``(height, width)``."""
    if image.shape[:2] == (height, width):
        return image
    pil = Image.fromarray(image)
    cur_width, cur_height = pil.size
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    resized = pil.resize((resized_width, resized_height), resample=Image.BILINEAR)
    canvas = Image.new(resized.mode, (width, height), 0)
    canvas.paste(resized, (max(0, int((width - resized_width) / 2)), max(0, int((height - resized_height) / 2))))
    return np.array(canvas)


def color_jitter(images: list[np.ndarray], strength: float, rng: random.Random | None = None) -> list[np.ndarray]:
    """Brightness, contrast and saturation jitter with one factor set shared by all images."""
    if strength <= 0:
        return images
    rng = rng or random
    factors = [1 + rng.uniform(-strength, strength) for _ in range(3)]
    jittered = []
    for frame in images:
        image = Image.fromarray(frame)
        for operator, factor in zip(
            (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color), factors, strict=True
        ):
            image = operator(image).enhance(factor)
        jittered.append(np.array(image, copy=True))
    return jittered
