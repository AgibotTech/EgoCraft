"""Inference. ``EgoCraftPolicy`` is imported lazily so clients only need NumPy and msgpack."""


def __getattr__(name: str):
    if name == "EgoCraftPolicy":
        from .policy import EgoCraftPolicy

        return EgoCraftPolicy
    raise AttributeError(name)
