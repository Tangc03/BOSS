"""Filesystem layout and environment overrides.

Nothing in the repository hard-codes an absolute path.  Everything is resolved
relative to the repository root, and the two third-party model codebases that
cannot be installed from PyPI (Janus and UniAR) are located through environment
variables:

``BOSS_JANUS_ROOT``  directory containing the ``janus`` package
                     (https://github.com/deepseek-ai/Janus)
``BOSS_UNIAR_ROOT``  directory containing the ``uniar`` package and
                     ``inference/visual_inputs.py``
                     (https://github.com/ShareLab-SII/UniAR)

``scripts/shell/setup_third_party.sh`` clones both into ``third_party/``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"
THIRD_PARTY_DIR = REPO_ROOT / "third_party"

#: 800 GenEval-2 prompts with their atomic VQA decomposition (``vqa_list``) and
#: the per-question skill labels (``skills``).
PROMPTS_PATH = DATA_DIR / "geneval2.jsonl"


def janus_root() -> Path:
    """Directory that provides ``janus.models``."""
    return Path(os.environ.get("BOSS_JANUS_ROOT", THIRD_PARTY_DIR / "Janus"))


def uniar_root() -> Path:
    """Directory that provides ``uniar`` and ``inference.visual_inputs``."""
    return Path(os.environ.get("BOSS_UNIAR_ROOT", THIRD_PARTY_DIR / "UniAR"))


def add_janus_to_path() -> Path:
    """Put the Janus code base on ``sys.path`` and return it."""
    root = janus_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def add_uniar_to_path() -> Path:
    """Put the UniAR code base on ``sys.path`` and return it."""
    root = uniar_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def add_repo_to_path() -> Path:
    """Make ``import boss`` work when a script is run directly."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    return REPO_ROOT
