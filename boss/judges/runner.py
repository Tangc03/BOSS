"""Shared judging loop: question rendering, grading, output schema, resume.

Two input layouts are supported:

``judge_method_dir``
    a driver output directory containing ``results.jsonl`` (one record per
    prompt with ``details`` = self-verifier question/answer pairs) plus the
    saved images.  This is what every Janus / UniAR configuration produces.

``judge_manifest``
    a ``manifest.json`` listing ``{"idx", "prompt", "skills", "vqa_list",
    "samples"}`` -- several images per prompt, used by the sanity runs and the
    UniAR latent-vs-RGB validation.

Both write one JSONL record per judged image, appending and skipping
``prompt_idx`` (plus ``sample_idx``) values that are already present, so an
interrupted run can simply be restarted.
"""

from __future__ import annotations

import json
import os
import time
from typing import Iterable, List, Optional, Sequence, Tuple

from boss.grading import build_question, grade
from boss.io_utils import append_jsonl, read_jsonl, verdict_record

QaPair = Tuple[str, str]


def judge_questions(
    judge,
    image,
    qa_pairs: Sequence[QaPair],
    style: str = "t0",
    answer_key: Optional[str] = None,
    keep_style_question: bool = False,
) -> List[dict]:
    """Ask every question of one image and grade the answers.

    ``qa_pairs`` are ``(question, expected)`` tuples exactly as stored in
    ``details`` / ``vqa_list``; the rendered question string comes from
    :func:`boss.grading.build_question`.
    """
    key = answer_key or judge.answer_key
    verdicts: List[dict] = []
    for question, expected in qa_pairs:
        q_text = build_question(question, expected, style)
        answer = judge.ask(image, q_text)
        verdict = {
            "question": question,
            "expected": expected,
            key: answer,
            "correct": int(grade(answer, expected)),
        }
        if keep_style_question:
            verdict["style_question"] = q_text
        verdicts.append(verdict)
    return verdicts


def judge_method_dir(
    judge,
    method_dir: str,
    out_name: str = "qwen_verdicts.jsonl",
    *,
    style: str = "t0",
    key_prefix: str = "qwen",
    num_samples: int = 0,
    resume: bool = True,
    keep_style_question: bool = False,
    log_every: int = 1,
) -> str:
    """Judge every record of ``<method_dir>/results.jsonl``.

    ``num_samples > 0`` keeps only records with ``prompt_idx < num_samples``.
    Returns the path of the verdict file.
    """
    from PIL import Image

    results_path = os.path.join(method_dir, "results.jsonl")
    out_path = os.path.join(method_dir, out_name)
    records = read_jsonl(results_path)
    if num_samples > 0:
        records = [r for r in records if r["prompt_idx"] < num_samples]
    done = set()
    if resume and os.path.exists(out_path):
        done = {r["prompt_idx"] for r in read_jsonl(out_path)}
    print(f"[{judge.name}] {len(records)} records, {len(done)} already done -> {out_path}")

    t0 = time.time()
    n = 0
    for rec in records:
        if rec["prompt_idx"] in done:
            continue
        img_path = rec["image_path"]
        if not os.path.exists(img_path):
            print(f"  missing image: {img_path}")
            continue
        image = Image.open(img_path).convert("RGB")
        qa_pairs = [(d["question"], d["expected"]) for d in rec["details"]]
        verdicts = judge_questions(
            judge, image, qa_pairs, style=style,
            keep_style_question=keep_style_question,
        )
        record = verdict_record(
            rec["prompt_idx"], rec["prompt"], rec.get("skills", []),
            verdicts, key_prefix=key_prefix,
        )
        append_jsonl(out_path, record)
        n += 1
        if log_every and n % log_every == 0:
            rate = n / max(time.time() - t0, 1e-3) * 60
            print(f"[{rec['prompt_idx']:4d}] sat={record[f'{key_prefix}_sat_rate']:.2f} "
                  f"({len(verdicts)}q) | {rate:.1f}/min")
    print(f"[{judge.name}] done: {n} judged in {(time.time() - t0) / 60:.1f} min")
    return out_path


def judge_manifest(
    judge,
    manifest_path: str,
    out_path: str,
    *,
    style: str = "t0",
    key_prefix: str = "qwen",
    answer_key: Optional[str] = None,
    resume: bool = True,
    keep_style_question: bool = False,
    log_every: int = 5,
) -> str:
    """Judge every ``(prompt, sample)`` image listed in a manifest.json."""
    from PIL import Image

    with open(manifest_path) as f:
        manifest = json.load(f)
    done = set()
    if resume and os.path.exists(out_path):
        done = {(r["prompt_idx"], r["sample_idx"]) for r in read_jsonl(out_path)}
    print(f"[{judge.name}] {len(manifest)} manifest entries, {len(done)} samples done")

    t0 = time.time()
    n = 0
    for entry in manifest:
        for si, img_path in enumerate(entry["samples"]):
            key = (entry["idx"], si)
            if key in done:
                continue
            if not os.path.exists(img_path):
                print(f"  missing image: {img_path}")
                continue
            image = Image.open(img_path).convert("RGB")
            verdicts = judge_questions(
                judge, image, entry["vqa_list"], style=style,
                answer_key=answer_key, keep_style_question=keep_style_question,
            )
            record = verdict_record(
                entry["idx"], entry["prompt"], entry.get("skills", []),
                verdicts, key_prefix=key_prefix,
                extra={"sample_idx": si, "image_path": img_path},
            )
            append_jsonl(out_path, record)
            n += 1
            if log_every and n % log_every == 0:
                rate = n / max(time.time() - t0, 1e-3) * 60
                print(f"[{n}] idx={entry['idx']} s={si} "
                      f"sat={record[f'{key_prefix}_sat_rate']:.2f} | {rate:.1f}/min")
    print(f"[{judge.name}] done: {n} images in {(time.time() - t0) / 60:.1f} min")
    return out_path
