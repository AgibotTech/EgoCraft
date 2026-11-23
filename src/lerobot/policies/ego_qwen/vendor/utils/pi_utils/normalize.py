import json
import logging
import os
import pathlib
from typing import Any

import numpy as np
import numpydantic
import pydantic
import tqdm

logger = logging.getLogger(__name__)


@pydantic.dataclasses.dataclass
class NormStats:
    mean: numpydantic.NDArray
    std: numpydantic.NDArray
    q01: numpydantic.NDArray | None = None  # 1st quantile
    q99: numpydantic.NDArray | None = None  # 99th quantile
    min: numpydantic.NDArray | None = None  # absolute minimum (for min/max norm)
    max: numpydantic.NDArray | None = None  # absolute maximum (for min/max norm)


class RunningStats:
    """Compute running statistics of a batch of vectors."""

    def __init__(self):
        self._count = 0
        self._mean = None
        self._mean_of_squares = None
        self._min = None
        self._max = None
        self._histograms = None
        self._bin_edges = None
        self._num_quantile_bins = 5000  # for computing quantiles on the fly

    def update(self, batch: np.ndarray) -> None:
        """Update the running statistics with a batch of vectors.

        Args:
            vectors (np.ndarray): An array where all dimensions except the last are batch dimensions.
        """
        batch = batch.reshape(-1, batch.shape[-1])
        num_elements, vector_length = batch.shape
        if self._count == 0:
            self._mean = np.mean(batch, axis=0)
            self._mean_of_squares = np.mean(batch**2, axis=0)
            self._min = np.min(batch, axis=0)
            self._max = np.max(batch, axis=0)
            self._histograms = [
                np.zeros(self._num_quantile_bins) for _ in range(vector_length)
            ]
            self._bin_edges = [
                np.linspace(
                    self._min[i] - 1e-10,
                    self._max[i] + 1e-10,
                    self._num_quantile_bins + 1,
                )
                for i in range(vector_length)
            ]
        else:
            if vector_length != self._mean.size:
                raise ValueError(
                    "The length of new vectors does not match the initialized vector length."
                )
            new_max = np.max(batch, axis=0)
            new_min = np.min(batch, axis=0)
            max_changed = np.any(new_max > self._max)
            min_changed = np.any(new_min < self._min)
            self._max = np.maximum(self._max, new_max)
            self._min = np.minimum(self._min, new_min)

            if max_changed or min_changed:
                self._adjust_histograms()

        self._count += num_elements

        batch_mean = np.mean(batch, axis=0)
        batch_mean_of_squares = np.mean(batch**2, axis=0)

        # Update running mean and mean of squares.
        self._mean += (batch_mean - self._mean) * (num_elements / self._count)
        self._mean_of_squares += (batch_mean_of_squares - self._mean_of_squares) * (
            num_elements / self._count
        )

        self._update_histograms(batch)

    def get_statistics(self) -> NormStats:
        """Compute and return the statistics of the vectors processed so far.

        Returns:
            dict: A dictionary containing the computed statistics.
        """
        if self._count < 2:
            raise ValueError("Cannot compute statistics for less than 2 vectors.")

        variance = self._mean_of_squares - self._mean**2
        stddev = np.sqrt(np.maximum(0, variance))
        q01, q99 = self._compute_quantiles([0.01, 0.99])
        return NormStats(
            mean=self._mean,
            std=stddev,
            q01=q01,
            q99=q99,
            min=self._min,
            max=self._max,
        )

    def _adjust_histograms(self):
        """Adjust histograms when min or max changes."""
        for i in range(len(self._histograms)):
            old_edges = self._bin_edges[i]
            new_edges = np.linspace(
                self._min[i], self._max[i], self._num_quantile_bins + 1
            )

            # Redistribute the existing histogram counts to the new bins
            new_hist, _ = np.histogram(
                old_edges[:-1], bins=new_edges, weights=self._histograms[i]
            )

            self._histograms[i] = new_hist
            self._bin_edges[i] = new_edges

    def _update_histograms(self, batch: np.ndarray) -> None:
        """Update histograms with new vectors."""
        for i in range(batch.shape[1]):
            hist, _ = np.histogram(batch[:, i], bins=self._bin_edges[i])
            self._histograms[i] += hist

    def _compute_quantiles(self, quantiles):
        """Compute quantiles based on histograms."""
        results = []
        for q in quantiles:
            target_count = q * self._count
            q_values = []
            for hist, edges in zip(self._histograms, self._bin_edges, strict=True):
                cumsum = np.cumsum(hist)
                idx = np.searchsorted(cumsum, target_count)
                q_values.append(edges[idx])
            results.append(np.array(q_values))
        return results


class _NormStatsDict(pydantic.BaseModel):
    norm_stats: dict[str, NormStats]


def serialize_json(norm_stats: dict[str, NormStats]) -> str:
    """Serialize the running statistics to a JSON string."""
    return _NormStatsDict(norm_stats=norm_stats).model_dump_json(indent=2)


def deserialize_json(data: str) -> dict[str, NormStats]:
    """Deserialize the running statistics from a JSON string."""
    return _NormStatsDict(**json.loads(data)).norm_stats


def save(directory: pathlib.Path | str, norm_stats: dict[str, NormStats]) -> None:
    """Save the normalization stats to a directory."""
    path = pathlib.Path(directory) / "norm_stats.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialize_json(norm_stats))


def load(directory: pathlib.Path | str) -> dict[str, NormStats]:
    """Load the normalization stats from a directory."""
    if os.path.isfile(directory):
        path = pathlib.Path(directory)
    elif os.path.isdir(directory):
        path = pathlib.Path(directory) / "norm_stats.json"
    else:
        raise ValueError("Invalid path for norm stats.")
    logger.info(f"Loading norm stats from: {str(path)}")
    if not path.exists():
        logger.error(f"***Norm stats file not found at: {path}, skipping***")
        raise FileNotFoundError(f"Norm stats file not found at: {path}")
    return deserialize_json(path.read_text())


def _to_numpy(values: Any) -> np.ndarray:
    """Convert numpy/torch-like values to a numpy array for statistics."""
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    return np.asarray(values)


def _get_batch_value(batch: Any, key: str) -> Any:
    """Read ``state`` / ``actions`` from supported norm-stats batch layouts."""
    if key == "state":
        if isinstance(batch, dict) and "state" in batch:
            return batch["state"]
        if isinstance(batch, dict) and "observation" in batch:
            observation = batch["observation"]
            if isinstance(observation, dict):
                return observation["state"]
            return observation.state
    if isinstance(batch, dict) and key in batch:
        return batch[key]
    raise KeyError(f"Cannot find key={key!r} in norm-stats batch.")


def compute_norm_stats(
    dataloader: Any,
    *,
    keys: tuple[str, ...] = ("state", "actions"),
    max_frames: int | None = None,
) -> dict[str, NormStats]:
    """Compute normalization statistics from a dataloader.

    Supports both legacy PI batches
    ``{"observation": SimpleNamespace(state=...), "actions": ...}`` and the
    simpler qwen3-style ``{"state": ..., "actions": ...}`` layout.
    """
    running = {key: RunningStats() for key in keys}
    seen = 0
    total = getattr(dataloader, "_num_batches", None)

    for batch in tqdm.tqdm(dataloader, total=total, desc="Computing stats"):
        first_values = _to_numpy(_get_batch_value(batch, keys[0]))
        batch_size = int(first_values.shape[0])
        take = batch_size
        if max_frames is not None:
            remaining = int(max_frames) - seen
            if remaining <= 0:
                break
            take = min(take, remaining)
        for key in keys:
            values = _to_numpy(_get_batch_value(batch, key))
            if values.shape[0] == batch_size:
                values = values[:take]
            flat = values.reshape(-1, values.shape[-1])
            if len(flat) == 0:
                continue
            running[key].update(flat)
        seen += take
        if max_frames is not None and seen >= int(max_frames):
            break

    return {key: running[key].get_statistics() for key in keys}


def compute_and_save_norm_stats(
    dataloader: Any,
    *,
    output_dir: pathlib.Path | str,
    keys: tuple[str, ...] = ("state", "actions"),
    max_frames: int | None = None,
) -> dict[str, NormStats]:
    """Compute and save normalization statistics to ``output_dir``."""
    norm_stats = compute_norm_stats(dataloader, keys=keys, max_frames=max_frames)
    logger.info("Writing stats to: %s", output_dir)
    save(output_dir, norm_stats)
    return norm_stats
