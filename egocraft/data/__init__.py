"""Data pipeline. Submodules import lazily so simulator clients avoid torch and LeRobot."""

import importlib

_EXPORTS = {
    "EgoCraftCollator": "collate",
    "EgoCraftDataset": "dataset",
    "ResumableDistributedSampler": "dataset",
    "delta_timestamps": "dataset",
    "seed_worker": "dataset",
    "Embodiment": "embodiments",
    "ObservationHistory": "history",
    "QuantileNormalizer": "normalize",
    "SampleTransform": "transforms",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        return getattr(importlib.import_module(f".{_EXPORTS[name]}", __name__), name)
    raise AttributeError(name)
