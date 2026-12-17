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
"""Quantile normalization of the 52-d state and action canvas.

``norm_stats.json`` holds ``{"norm_stats": {"state": {...}, "actions": {...}}}`` with at
least ``q01`` and ``q99`` per key. Values map to ``[-1, 1]`` and are clipped there.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

NORM_STATS_NAME = "norm_stats.json"
_EPS = 1e-6


class QuantileNormalizer:
    def __init__(self, stats: dict[str, dict[str, list[float]]]):
        self.stats = stats
        self._q = {
            key: (np.asarray(entry["q01"], dtype=np.float32), np.asarray(entry["q99"], dtype=np.float32))
            for key, entry in stats.items()
        }

    @classmethod
    def load(cls, path: str | Path) -> QuantileNormalizer:
        path = Path(path)
        if path.is_dir():
            path = path / NORM_STATS_NAME
        return cls(json.loads(path.read_text())["norm_stats"])

    def save(self, directory: str | Path) -> None:
        path = Path(directory) / NORM_STATS_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"norm_stats": self.stats}, indent=2) + "\n")

    def normalize(self, key: str, value: np.ndarray) -> np.ndarray:
        q01, q99 = self._q[key]
        return np.clip((value - q01) / (q99 - q01 + _EPS) * 2.0 - 1.0, -1.0, 1.0).astype(np.float32)

    def unnormalize(self, key: str, value: np.ndarray) -> np.ndarray:
        q01, q99 = self._q[key]
        return ((value + 1.0) / 2.0 * (q99 - q01 + _EPS) + q01).astype(np.float32)


def quantile_stats(values: np.ndarray) -> dict[str, list[float]]:
    """Per-dimension mean/std/min/max and the 1st/99th percentiles of ``(N, D)`` values."""
    values = np.asarray(values, dtype=np.float64)
    q01, q99 = np.quantile(values, [0.01, 0.99], axis=0)
    return {
        "mean": values.mean(0).tolist(),
        "std": values.std(0).tolist(),
        "q01": q01.tolist(),
        "q99": q99.tolist(),
        "min": values.min(0).tolist(),
        "max": values.max(0).tolist(),
    }
