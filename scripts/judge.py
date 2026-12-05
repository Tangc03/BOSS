#!/usr/bin/env python
"""Judge generated images with an external VLM (or UniAR's RGB self-verifier).

Every judge goes through the same question templates (:mod:`boss.grading`) and
the same grading rules, so two verdict files differ only in the model that
answered.  Output is resumable JSONL written next to the images.

Examples
--------
Judge A (Qwen-3.5-9B VL), the judge used for all paper numbers::

    python scripts/judge.py --judge qwen \
        --method_dir results/block3_full/boss_10_3_2_288 \
        --model_path models/Qwen3.5-9B

Judge B (Ovis-U1-3B), the independent replication of Appendix B::

    python scripts/judge.py --judge ovis \
        --method_dir results/block3_full/bon_16 \
        --model_path models/Ovis-U1-3B

Alternative VQA template (Appendix C)::

    python scripts/judge.py --judge qwen --style t2 \
        --method_dir results/block3_full/bon_16 --model_path models/Qwen3.5-9B

Manifest layout (several images per prompt)::

    python scripts/judge.py --judge qwen \
        --manifest results/uniar_sanity/sft/manifest.json \
        --model_path models/Qwen3.5-9B
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from boss.grading import STYLES
from boss.judges import judge_manifest, judge_method_dir

JUDGES = ("qwen", "ovis", "uniar_self")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--judge", choices=JUDGES, default="qwen")
    p.add_argument("--model_path", default=None,
                   help="judge checkpoint (defaults: BOSS_QWEN_MODEL / BOSS_OVIS_MODEL, "
                        "or the required --model_path for uniar_self)")
    p.add_argument("--method_dir", help="dir with results.jsonl + images/")
    p.add_argument("--manifest", help="manifest.json with per-prompt sample lists")
    p.add_argument("--out", default=None, help="verdict file (default: judge/style specific)")
    p.add_argument("--style", choices=STYLES, default="t0",
                   help="VQA template style (t0 = the one used in the paper)")
    p.add_argument("--max_new_tokens", type=int, default=20)
    p.add_argument("--num_samples", type=int, default=0,
                   help="0 = all; otherwise keep prompt_idx < num_samples")
    p.add_argument("--chat_template", default=None, help="uniar_self only")
    p.add_argument("--no_resume", action="store_true", help="ignore an existing verdict file")
    return p.parse_args()


def build_judge(args: argparse.Namespace):
    model_path = args.model_path
    if args.judge == "qwen":
        from boss.judges import QwenJudge
        return QwenJudge(model_path or os.environ.get("BOSS_QWEN_MODEL", "models/Qwen3.5-9B"),
                         max_new_tokens=args.max_new_tokens)
    if args.judge == "ovis":
        from boss.judges import OvisJudge
        return OvisJudge(model_path or os.environ.get("BOSS_OVIS_MODEL", "models/Ovis-U1-3B"),
                         max_new_tokens=args.max_new_tokens)
    from boss.judges import UniARSelfJudge
    if not model_path:
        raise SystemExit("--judge uniar_self requires --model_path (UniAR checkpoint)")
    return UniARSelfJudge(model_path, max_new_tokens=args.max_new_tokens,
                          chat_template=args.chat_template)


def defaults(args: argparse.Namespace):
    """``(out_name, key_prefix)`` matching the verdict files used in the paper."""
    if args.judge == "qwen":
        name = ("qwen_verdicts.jsonl" if args.style == "t0"
                else f"qwen_verdicts_style{args.style.upper()}.jsonl")
        return name, "qwen"
    if args.judge == "ovis":
        return "ovis_verdicts.jsonl", "judge"
    return "uniar_verdicts.jsonl", "uniar"


def main() -> None:
    args = parse_args()
    if bool(args.method_dir) == bool(args.manifest):
        raise SystemExit("pass exactly one of --method_dir / --manifest")

    out_name, key_prefix = defaults(args)
    judge = build_judge(args)

    if args.method_dir:
        out_path = os.path.join(args.method_dir, args.out or out_name)
        judge_method_dir(
            judge, args.method_dir, os.path.basename(out_path),
            style=args.style, key_prefix=key_prefix, num_samples=args.num_samples,
            resume=not args.no_resume, keep_style_question=(args.style != "t0"),
        )
    else:
        manifest_dir = os.path.dirname(os.path.abspath(args.manifest))
        out_path = args.out or os.path.join(manifest_dir, out_name)
        judge_manifest(
            judge, args.manifest, out_path,
            style=args.style, key_prefix=key_prefix, resume=not args.no_resume,
        )
    print(f"[judge] verdicts -> {out_path}")


if __name__ == "__main__":
    main()
