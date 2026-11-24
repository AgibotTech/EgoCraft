"""S5 input-only RGB augmentation matching the reviewed RoboTwin PIL jitter."""
from __future__ import annotations

from dataclasses import dataclass
import random

import numpy as np
from PIL import Image, ImageEnhance


@dataclass(frozen=True)
class ColorJitterImages:
    brightness: float = 0.2
    contrast: float = 0.2
    saturation: float = 0.2

    def __post_init__(self):
        if any(
            not np.isfinite(v) or not 0 <= v <= 1
            for v in (self.brightness, self.contrast, self.saturation)
        ):
            raise ValueError("Color jitter strengths must be finite and in [0, 1]")

    def __call__(self, data):
        # Vision-only sources share the action modality. VQA has its own
        # processor/conversations and must pass through without any RNG draw.
        if data.get("modality") == "vlm":
            return data
        if data.get("modality") != "action":
            raise ValueError("S5 color jitter expects tagged action/vision or VQA samples")
        strengths = (self.brightness, self.contrast, self.saturation)
        if not any(strengths):
            return data
        factors = [1 + random.uniform(-v, v) for v in strengths]
        images = {}
        for key, frame in data["image"].items():
            frame = np.asarray(frame)
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3:
                raise ValueError("ColorJitterImages expects uint8 RGB HWC images")
            image = Image.fromarray(frame)
            for operator, factor in zip(
                (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color),
                factors,
                strict=True,
            ):
                image = operator(image).enhance(factor)
            images[key] = np.array(image, copy=True)
        # Future targets, state, action, masks, prompt and VQA stay untouched.
        return {**data, "image": images}
