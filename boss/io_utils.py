"""JSONL helpers shared by every driver and analysis script.

All runs are resumable: drivers append one record per prompt to a JSONL file and
skip ``prompt_idx`` values that are already present.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set


def read_jsonl(path: str | os.PathLike) -> List[dict]:
    """Read a JSONL file into a list (empty list if the file is missing)."""
    out: List[dict] = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def iter_jsonl(path: str | os.PathLike) -> Iterator[dict]:
    """Stream a JSONL file."""
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def append_jsonl(path: str | os.PathLike, record: dict) -> None:
    """Append one record, creating parent directories as needed."""
    parent = os.path.dirname(os.fspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def by_prompt_idx(path: str | os.PathLike) -> Dict[int, dict]:
    """Index a JSONL file by ``prompt_idx`` (last record wins)."""
    return {r["prompt_idx"]: r for r in read_jsonl(path)}


def done_prompt_idxs(path: str | os.PathLike, key: str = "prompt_idx") -> Set[int]:
    """Set of ``prompt_idx`` values already present in a resumable output file."""
    return {r[key] for r in read_jsonl(path)}


def load_prompts(path: str | os.PathLike, limit: int = 0) -> List[dict]:
    """Load the prompt file.

    Each line must carry ``prompt``, ``vqa_list`` and (optionally) ``skills``.
    ``limit <= 0`` keeps every prompt.
    """
    items = read_jsonl(path)
    if limit and limit > 0:
        items = items[:limit]
    return items


def write_json(path: str | os.PathLike, obj: Any) -> None:
    parent = os.path.dirname(os.fspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def write_text(path: str | os.PathLike, text: str) -> None:
    parent = os.path.dirname(os.fspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def ensure_dir(path: str | os.PathLike) -> str:
    os.makedirs(path, exist_ok=True)
    return os.fspath(path)


def sat_rate(verdicts: Iterable[dict]) -> float:
    """Fraction of questions answered correctly (Eq. 1 of the paper)."""
    verdicts = list(verdicts)
    if not verdicts:
        return 0.0
    return sum(int(v["correct"]) for v in verdicts) / len(verdicts)


def verdict_record(
    prompt_idx: int,
    prompt: str,
    skills: Optional[List[str]],
    verdicts: List[dict],
    key_prefix: str = "qwen",
    extra: Optional[dict] = None,
) -> dict:
    """Build a judge record in the schema the analysis scripts consume.

    ``key_prefix`` selects the metric names: ``qwen`` yields ``qwen_sat_rate`` /
    ``qwen_n_correct`` / ``qwen_n_total`` (judge A of the paper), ``judge``
    yields ``judge_sat_rate`` / ... (judge B).
    """
    record = {
        "prompt_idx": prompt_idx,
        "prompt": prompt,
        "skills": skills or [],
        "verdicts": verdicts,
        f"{key_prefix}_sat_rate": sat_rate(verdicts),
        f"{key_prefix}_n_correct": sum(int(v["correct"]) for v in verdicts),
        f"{key_prefix}_n_total": len(verdicts),
    }
    if extra:
        record.update(extra)
    return record
