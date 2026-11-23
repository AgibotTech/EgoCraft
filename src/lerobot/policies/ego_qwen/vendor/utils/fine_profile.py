"""Env-gated region timers and fake switches for throughput profiling.

``S3_FINE_PROF=1`` turns on ``region(name)``: ``torch.cuda.synchronize()``
before and after the block (same semantics as agibotforge
``ProfileStopwatch(sync_before_stopwatch=True)``), so each region is charged
its own GPU time.  Sync breaks CPU/GPU overlap, so the per-step total under
fine profiling is an upper bound; compare regions, not the total.

``S3_FAKE=a,b`` skips the named code paths (see ``FAKES``) to measure how
much throughput each one costs.  Faked runs train on wrong data; perf only.

``S3_NVTX=1`` adds the same region names as NVTX CPU ranges WITHOUT CUDA
synchronization when S3_FINE_PROF=0. S3_NSYS=1 also records sampled CPU region
durations via nsys_profile. All are no-ops when their env vars are unset.
"""

from __future__ import annotations

import contextlib
import logging
import os
import statistics
import time
from collections import defaultdict
from collections.abc import Iterator

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("S3_FINE_PROF", "0") == "1"
NVTX_ENABLED = os.environ.get("S3_NVTX", "0") == "1"
ANNOTATIONS_ENABLED = NVTX_ENABLED or os.environ.get("S3_NSYS", "0") == "1"

FAKES = {
    # Reuse the first action batch's Qwen processor output (skip PIL +
    # apply_chat_template + pixel_values H2D) for every later batch.
    "qwen_proc",
    # Keep observation.images on the host: the action branch only reads
    # qwen_inputs, so the raw-camera H2D copy is never consumed.
    "obs_h2d",
}
_ACTIVE_FAKES = frozenset(
    name.strip() for name in os.environ.get("S3_FAKE", "").split(",") if name.strip()
)
_unknown = _ACTIVE_FAKES - FAKES
if _unknown:
    raise ValueError(
        f"S3_FAKE has unknown entries {sorted(_unknown)}; known {sorted(FAKES)}"
    )

_costs: dict[str, list[float]] = defaultdict(list)
_bytes: dict[str, list[int]] = defaultdict(list)


def fake(name: str) -> bool:
    return name in _ACTIVE_FAKES


def _can_sync() -> bool:
    # Dataloader workers are forked; CUDA calls there would re-init and crash.
    return torch.utils.data.get_worker_info() is None and torch.cuda.is_available()


@contextlib.contextmanager
def region(name: str) -> Iterator[None]:
    if not ENABLED:
        if ANNOTATIONS_ENABLED and torch.utils.data.get_worker_info() is None:
            from lerobot.policies.ego_qwen.vendor.utils import nsys_profile

            with nsys_profile.region(name):
                yield
        else:
            yield
        return
    if not _can_sync():
        yield
        return
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        torch.cuda.synchronize()
        _costs[name].append(time.perf_counter() - t0)


def record_bytes(name: str, tree) -> None:
    """Accumulate the host-side tensor/ndarray payload of ``tree`` under ``name``."""
    # Workers do not call flush(); accumulating here would grow without bound.
    if not ENABLED or torch.utils.data.get_worker_info() is not None:
        return
    _bytes[name].append(_tree_nbytes(tree))


def _tree_nbytes(tree) -> int:
    if isinstance(tree, torch.Tensor):
        return 0 if tree.is_cuda else tree.numel() * tree.element_size()
    if hasattr(tree, "nbytes") and hasattr(tree, "dtype"):
        return int(tree.nbytes)
    if isinstance(tree, dict):
        return sum(_tree_nbytes(v) for v in tree.values())
    if isinstance(tree, list | tuple):
        return sum(_tree_nbytes(v) for v in tree)
    if hasattr(tree, "to_dict"):
        return _tree_nbytes(tree.to_dict())
    if hasattr(tree, "items"):
        return sum(_tree_nbytes(v) for _, v in tree.items())
    return 0


def flush(step: int) -> None:
    """Log per-region mean seconds / call count since the last flush, then reset."""
    if not ENABLED or not (_costs or _bytes):
        return
    parts = [
        f"{name}={statistics.mean(v):.4f}s*{len(v)}"
        for name, v in sorted(_costs.items())
    ]
    parts += [
        f"{name}={statistics.mean(v) / 2**20:.1f}MiB*{len(v)}"
        for name, v in sorted(_bytes.items())
    ]
    logger.info(
        "FINE_PROF step=%d fakes=%s %s",
        step,
        ",".join(sorted(_ACTIVE_FAKES)) or "-",
        " ".join(parts),
    )
    _costs.clear()
    _bytes.clear()
