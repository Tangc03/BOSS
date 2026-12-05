"""Verifier calibration study (Appendix A of the paper).

Measures how reliably Janus-Pro's *understanding* branch can verify constraints
on its own generated images: generate an image, ask every atomic VQA question
about it, and compare the model's answer / Yes-No confidence with the expected
answer.  Reports accuracy, average confidence and the Brier score overall and
per skill.

Generation and VQA both go through :class:`boss.models.janus.JanusBackend`, so
the questions and grading rules are exactly the ones used by every run in the
paper.

Usage:
    python3 scripts/diagnostics/verifier_calibration.py \
        --model_path models/Janus-Pro-7B \
        --num_samples 200 \
        --output_dir results/diagnostics/verifier_calibration
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from boss.grading import match_answer
from boss.io_utils import append_jsonl, read_jsonl, write_json
from boss.paths import PROMPTS_PATH, RESULTS_DIR


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model_path", default=os.environ.get(
        "BOSS_JANUS_MODEL", "models/Janus-Pro-7B"))
    parser.add_argument("--data_path", default=str(PROMPTS_PATH))
    parser.add_argument("--output_dir",
                        default=str(RESULTS_DIR / "diagnostics" / "verifier_calibration"))
    parser.add_argument("--num_samples", type=int, default=200,
                        help="Number of prompts to evaluate (0=all)")
    parser.add_argument("--gen_parallel", type=int, default=4,
                        help="Parallel samples per generation call")
    parser.add_argument("--cfg_weight", type=float, default=5.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def compute_metrics(results):
    """Calibration metrics from the collected per-question results."""
    from sklearn.metrics import brier_score_loss

    metrics = {"overall_accuracy": float(np.mean([r["correct"] for r in results])),
               "total_samples": len(results)}

    # Yes/No questions: confidence = P(Yes), label = whether the answer was graded
    # correct, so the Brier score measures calibration of the verifier's own
    # confidence rather than of the constraint itself.
    yn_results = [r for r in results if str(r["expected"]).lower() in ("yes", "no")]
    if yn_results:
        yn_correct = [r["correct"] for r in yn_results]
        yn_confidence = [r["yes_prob"] for r in yn_results]
        metrics["yn_accuracy"] = float(np.mean(yn_correct))
        metrics["yn_count"] = len(yn_results)
        metrics["yn_avg_confidence"] = float(np.mean(yn_confidence))
        metrics["yn_brier"] = float(brier_score_loss(yn_correct, yn_confidence))

    skill_results = {}
    for r in results:
        skill_results.setdefault(r.get("skill", "unknown"), []).append(r)
    for skill, srs in skill_results.items():
        metrics[f"{skill}_accuracy"] = float(np.mean([r["correct"] for r in srs]))
        metrics[f"{skill}_count"] = len(srs)
        metrics[f"{skill}_avg_confidence"] = float(np.mean([r["yes_prob"] for r in srs]))

    return metrics


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    from boss.models.janus import JanusBackend

    os.makedirs(args.output_dir, exist_ok=True)
    img_dir = os.path.join(args.output_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    print(f"[calibration] loading {args.model_path} ...")
    backend = JanusBackend(args.model_path, cfg_weight=args.cfg_weight,
                           temperature=args.temperature)
    print(f"[calibration] loaded. Device: {next(backend.model.parameters()).device}")

    with open(args.data_path) as f:
        data = [json.loads(line) for line in f if line.strip()]
    if args.num_samples > 0:
        data = data[: args.num_samples]
    print(f"[calibration] evaluating {len(data)} prompts")

    checkpoint_path = os.path.join(args.output_dir, "checkpoint.jsonl")
    all_results = read_jsonl(checkpoint_path)
    start_idx = len({r["prompt_idx"] for r in all_results})
    if start_idx:
        print(f"[calibration] resuming from prompt {start_idx}")

    t0 = time.time()
    for idx in range(start_idx, len(data)):
        item = data[idx]
        prompt, vqa_list = item["prompt"], item["vqa_list"]
        skills = item.get("skills", [])

        print(f"[{idx + 1}/{len(data)}] Generating: {prompt[:60]}...")
        images, _ = backend.generate(prompt, batch=args.gen_parallel)
        img_path = os.path.join(img_dir, f"{idx:04d}.png")
        images[0].save(img_path)

        for q_idx, (question, expected) in enumerate(vqa_list):
            skill = skills[q_idx] if q_idx < len(skills) else "unknown"
            vqa_result = backend.vqa(images[0], question, expected)
            result = {
                "prompt_idx": idx,
                "prompt": prompt,
                "question": question,
                "expected": expected,
                "model_answer": vqa_result["answer"],
                "yes_logit": vqa_result["yes_logit"],
                "no_logit": vqa_result["no_logit"],
                "yes_prob": vqa_result["yes_prob"],
                "correct": int(match_answer(vqa_result["answer"], expected)),
                "skill": skill,
            }
            all_results.append(result)
            append_jsonl(checkpoint_path, result)

        elapsed = time.time() - t0
        rate = (idx - start_idx + 1) / elapsed * 60
        print(f"  VQA done. Rate: {rate:.1f} prompts/min")

    print("\n[calibration] computing metrics...")
    metrics = compute_metrics(all_results)
    write_json(os.path.join(args.output_dir, "metrics.json"), metrics)

    print("\n" + "=" * 60)
    print("VERIFIER CALIBRATION RESULTS")
    print("=" * 60)
    for k, v in sorted(metrics.items()):
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print("=" * 60)

    write_json(os.path.join(args.output_dir, "full_results.json"), all_results)
    print(f"\nResults saved to {args.output_dir}/")
    print(f"Total time: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
