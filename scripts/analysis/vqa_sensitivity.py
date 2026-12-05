#!/usr/bin/env python
"""VQA template sensitivity comparison (Appendix C).

Judging with an alternative template is done by ``scripts/judge.py --style
t1|t2``; this script only *compares* the resulting verdict files against the
T0 baseline.  Same judge (Qwen-3.5-9B VL), same images -- only the question
template changes, so any difference is attributable to the VQA phrasing.

Template styles (see :mod:`boss.grading`):

``T0``  the template used throughout the paper
``T1``  instruction variant ("Look at the image carefully." + stricter answer format)
``T2``  rephrase variant (systematic rewrites of the question itself)

Usage (stdlib only, CPU, run from repo root)::

    python3 scripts/analysis/vqa_sensitivity.py \
        --results_root results/block3_full \
        --methods bon_16 boss_10_3_2_288 boss_10_2_5_288 \
        --out results/rebuttal/vqa_sensitivity.md
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from boss.io_utils import by_prompt_idx, write_text
from boss.paths import RESULTS_DIR
from boss.stats import pearson

STYLES = ("T1", "T2")


def verdict_name(style: str) -> str:
    return "qwen_verdicts.jsonl" if style == "T0" else f"qwen_verdicts_style{style}.jsonl"


def load(path: str) -> dict:
    return by_prompt_idx(path) if os.path.exists(path) else {}


def compare_style(t0: dict, ts: dict):
    """Mean sat shift, per-prompt correlation and per-question agreement."""
    idxs = sorted(set(t0) & set(ts))
    if not idxs:
        return None
    a = [t0[i]["qwen_sat_rate"] for i in idxs]
    b = [ts[i]["qwen_sat_rate"] for i in idxs]
    n = len(idxs)
    ma, mb = sum(a) / n, sum(b) / n
    qa = [v["correct"] for i in idxs for v in t0[i]["verdicts"]]
    qb = [v["correct"] for i in idxs for v in ts[i]["verdicts"]]
    agree = sum(1 for x, y in zip(qa, qb) if x == y) / len(qa)
    return {"mean_sat_t0": ma, "mean_sat": mb, "pearson": pearson(a, b),
            "agreement": agree, "n": n}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results_root", default=str(RESULTS_DIR / "block3_full"))
    p.add_argument("--methods", nargs="+",
                   default=["bon_16", "boss_10_3_2_288", "boss_10_2_5_288"])
    p.add_argument("--out", default=str(RESULTS_DIR / "rebuttal" / "vqa_sensitivity.md"))
    args = p.parse_args()

    L = ["# VQA template sensitivity (rebuttal)", "",
         "Same judge (Qwen3.5-9B VL), same images; only the question template "
         "changes. T0 = original, T1 = instruction variant, T2 = rephrase "
         "variant.", ""]

    for m in args.methods:
        d = os.path.join(args.results_root, m)
        t0 = load(os.path.join(d, verdict_name("T0")))
        lines = [f"## {m}"]
        for style in STYLES:
            stats = compare_style(t0, load(os.path.join(d, verdict_name(style))))
            if stats is None:
                lines.append(f"- {style}: MISSING (run "
                             f"`scripts/judge.py --style {style.lower()}` first)")
                continue
            lines.append(
                f"- {style}: mean sat {stats['mean_sat_t0']:.4f} -> "
                f"{stats['mean_sat']:.4f} "
                f"({100 * (stats['mean_sat'] - stats['mean_sat_t0']):+.2f}pp), "
                f"Pearson r={stats['pearson']:.3f}, "
                f"per-question agreement={stats['agreement']:.3f}")
        L += lines + [""]

    # Method deltas under each style (BOSS vs BoN-16).
    if "bon_16" in args.methods:
        L += ["## BOSS vs BoN-16 delta under each template style", "",
              "| method | style | delta (pp) | n |", "|---|---|---|---|"]
        for style in ("T0",) + STYLES:
            name = verdict_name(style)
            ts = {m: load(os.path.join(args.results_root, m, name)) for m in args.methods}
            for m in args.methods:
                if m == "bon_16":
                    continue
                idxs = sorted(set(ts["bon_16"]) & set(ts[m]))
                if not idxs:
                    continue
                diffs = [ts[m][i]["qwen_sat_rate"] - ts["bon_16"][i]["qwen_sat_rate"]
                         for i in idxs]
                L.append(f"| {m} | {style} | {100 * sum(diffs) / len(diffs):+.2f} "
                         f"| {len(idxs)} |")
        L.append("")

    write_text(args.out, "\n".join(L) + "\n")
    print(f"[compare] wrote {args.out}")


if __name__ == "__main__":
    main()
