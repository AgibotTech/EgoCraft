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
"""Compute canvas normalization statistics for LeRobot datasets of one embodiment.

Reads only the parquet frames (no video). For every sampled frame it packs the state and the
following ``chunk_size`` actions, relative to that state as in training, and writes q01/q99
(and mean/std/min/max) to ``<output>/norm_stats.json``:

    python scripts/compute_norm_stats.py --config configs/lerobot.yaml --output assets/my_data \
        data.roots=[/path/to/lerobot_dataset] data.num_arms=2 data.effector_dim=1

``--max-frames`` subsamples uniformly at random to bound memory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from egocraft.data.normalize import QuantileNormalizer, quantile_stats
from egocraft.training.config import load_config


def read_episodes(roots: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(states, actions)`` per episode, in frame order."""
    episodes = []
    for root in roots:
        for file in sorted(Path(root).glob("data/*/*.parquet")):
            table = pq.read_table(file, columns=["episode_index", "frame_index", "observation.state", "action"])
            index = np.asarray(table.column("episode_index").to_pylist())
            order = np.lexsort((np.asarray(table.column("frame_index").to_pylist()), index))
            states = np.asarray(table.column("observation.state").to_pylist(), dtype=np.float32)[order]
            actions = np.asarray(table.column("action").to_pylist(), dtype=np.float32)[order]
            for episode in np.unique(index):
                rows = index[order] == episode
                episodes.append((states[rows], actions[rows]))
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Training YAML with the data and chunk settings.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=0, help="0 uses every frame.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("overrides", nargs="*", help="key=value config overrides.")
    args = parser.parse_args()

    config = load_config(args.config, args.overrides)
    embodiment, horizon = config.embodiment, config.model.chunk_size
    episodes = read_episodes(config.data.roots)
    frames = [(e, t) for e, (states, _) in enumerate(episodes) for t in range(len(states))]
    if args.max_frames and len(frames) > args.max_frames:
        keep = np.random.default_rng(args.seed).choice(len(frames), args.max_frames, replace=False)
        frames = [frames[i] for i in sorted(keep)]

    states, chunks = [], []
    for e, t in frames:
        episode_states, episode_actions = episodes[e]
        # LeRobot pads past the episode end by repeating the last action.
        steps = np.minimum(np.arange(t, t + horizon), len(episode_actions) - 1)
        states.append(embodiment.pack_state(episode_states[t]))
        chunks.append(
            embodiment.pack_actions(episode_actions[steps], steps != np.arange(t, t + horizon), episode_states[t])
        )
    stats = {
        "state": quantile_stats(np.stack(states)),
        "actions": quantile_stats(np.concatenate(chunks)),
    }
    QuantileNormalizer(stats).save(args.output)
    print(f"Wrote {args.output / 'norm_stats.json'} from {len(frames)} frames.")


if __name__ == "__main__":
    main()
