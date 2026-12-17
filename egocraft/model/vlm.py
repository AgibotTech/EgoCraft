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
"""Qwen3.5-VL backbone and its chat-template inputs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration


class Qwen35VLBackbone(Qwen3_5ForConditionalGeneration):
    """``Qwen3_5ForConditionalGeneration`` that always runs under bf16 autocast."""

    def forward(self, **kwargs: Any):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return super().forward(**kwargs)


def load_processor(model_name: str):
    processor = AutoProcessor.from_pretrained(model_name)
    processor.tokenizer.padding_side = "left"
    return processor


def build_vlm_inputs(
    processor, images: Sequence[Sequence[np.ndarray]], prompts: Sequence[str]
) -> dict[str, torch.Tensor]:
    """One user turn per sample: its images in order, then the task prompt.

    Runs on CPU, so dataloader workers can build the inputs.
    """
    if len(images) != len(prompts):
        raise ValueError(f"Got {len(images)} image lists for {len(prompts)} prompts.")
    messages = [
        [
            {
                "role": "user",
                "content": [{"type": "image", "image": image} for image in sample_images]
                + [{"type": "text", "text": prompt}],
            }
        ]
        for sample_images, prompt in zip(images, prompts, strict=True)
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        processor_kwargs={"padding": True},
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    return dict(inputs)


class QwenVLInterface(nn.Module):
    """Holds the Qwen3.5-VL model as ``.model`` so checkpoint keys read ``qwen_vl_interface.model.*``."""

    def __init__(
        self,
        model_name: str,
        attn_implementation: str,
        dtype: torch.dtype = torch.float32,
        pretrained: bool = True,
    ):
        """``pretrained=False`` builds the architecture of ``model_name`` without its weights."""
        super().__init__()
        if pretrained:
            self.model = Qwen35VLBackbone.from_pretrained(
                model_name, attn_implementation=attn_implementation, dtype=dtype
            )
        else:
            config = AutoConfig.from_pretrained(model_name)
            self.model = Qwen35VLBackbone._from_config(config, attn_implementation=attn_implementation, dtype=dtype)

    @property
    def hidden_size(self) -> int:
        return int(self.model.config.text_config.hidden_size)

    @property
    def num_layers(self) -> int:
        return int(self.model.config.text_config.num_hidden_layers)

    def forward(self, **kwargs: Any):
        return self.model(**kwargs)
