#!/usr/bin/env python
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
"""Package a ``model.safetensors`` of this network as a self-contained EgoCraft model directory.

Accepts EgoCraft weights and the same network saved by other trainers (for example a LeRobot
policy checkpoint, whose keys carry a ``model.`` prefix). The model settings come from a
training config:

    python scripts/convert_checkpoint.py --weights path/to/model.safetensors \
        --config configs/lerobot.yaml --output checkpoints/egocraft
"""

from __future__ import annotations

import argparse
from pathlib import Path

from egocraft.data.normalize import QuantileNormalizer
from egocraft.model import EgoCraftModel
from egocraft.training.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="model.safetensors or its directory.")
    parser.add_argument("--config", required=True, help="Training YAML with the model and data settings.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("overrides", nargs="*", help="key=value config overrides, e.g. model.qwen_model_name=...")
    args = parser.parse_args()

    config = load_config(args.config, args.overrides)
    model = EgoCraftModel(config.model, pretrained_backbones=False)
    model.load_weights(args.weights)
    model.save_pretrained(args.output)
    if config.data.norm_stats_path:
        QuantileNormalizer.load(config.data.norm_stats_path).save(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
