"""BOSS: Best-of-N with Suffix Search.

Reference implementation of the test-time search strategies studied in
"When Does Test-Time Compute Help? Diversity-Preserving Search for
Compositional Image Generation" (AAAI-27).

The package is deliberately split by concern:

* :mod:`boss.methods` -- the search strategies (BoN / CSVD / BOSS / Adaptive BOSS)
  and the named configurations used in the paper.
* :mod:`boss.models`  -- generator/verifier backends (Janus-Pro, UniAR).
* :mod:`boss.judges`  -- external VLM judges (Qwen-3.5-9B VL, Ovis-U1-3B).
* :mod:`boss.grading` -- VQA question templates and answer grading (shared by
  every verifier and every judge, so the two can never drift apart).
* :mod:`boss.stats`   -- paired tests, McNemar, correlation, kappa.
* :mod:`boss.compute` -- full-generation-equivalent (FGE) accounting.

Command-line entry points live under ``scripts/``.
"""

__version__ = "1.0.0"

__all__ = [
    "compute",
    "grading",
    "io_utils",
    "judges",
    "methods",
    "models",
    "paths",
    "stats",
]
