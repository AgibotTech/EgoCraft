#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

from typing import Any

import torch

from lerobot.processor import (
    PolicyAction,
    PolicyProcessorPipeline,
    make_default_pre_post_processors,
)

from .configuration_ego_qwen import EgoQwenConfig


def make_egoqwen_pre_post_processors(
    config: EgoQwenConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Create the pre- and post-processing pipelines for EgoQwen.

    The pipelines follow the default LeRobot steps: rename, batch dimension, and
    device placement. State and action quantiles are computed on the padded 52-d
    canvas after the hand adapter, so they stay inside the policy. The config
    mapping is IDENTITY and this pipeline must not add a second normalizer.
    """
    return make_default_pre_post_processors(config, dataset_stats=dataset_stats)
