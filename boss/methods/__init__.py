"""Search strategies (single / BoN / CSVD / BOSS / Adaptive BOSS).

The strategy modules import numpy (and, indirectly through the backends, torch),
so they are resolved lazily: ``from boss.methods import configs`` works on a
CPU-only machine without numpy, while ``boss.methods.janus_methods`` is imported
on first use.
"""

from __future__ import annotations

__all__ = ["configs", "janus_methods", "uniar_methods"]


def __getattr__(name: str):
    if name in __all__:
        import importlib

        return importlib.import_module(f"boss.methods.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
