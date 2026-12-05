"""External judges and the RGB-path self-verifier.

The judge classes import torch/transformers lazily (inside ``__init__``), and
the concrete classes are resolved on first attribute access, so importing this
package on a CPU-only machine works and only the analysis scripts are usable.
"""

from __future__ import annotations

from boss.judges.base import VLMJudge
from boss.judges.runner import judge_manifest, judge_method_dir, judge_questions

__all__ = [
    "VLMJudge",
    "judge_questions",
    "judge_method_dir",
    "judge_manifest",
    "QwenJudge",
    "OvisJudge",
    "UniARSelfJudge",
]

_LAZY = {
    "QwenJudge": ("boss.judges.qwen", "QwenJudge"),
    "OvisJudge": ("boss.judges.ovis", "OvisJudge"),
    "UniARSelfJudge": ("boss.judges.uniar_self", "UniARSelfJudge"),
}


def __getattr__(name: str):
    if name in _LAZY:
        import importlib

        module, attr = _LAZY[name]
        return getattr(importlib.import_module(module), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
