#!/usr/bin/env python
"""Run the Janus-Pro test-time-scaling experiments (main results of the paper).

One process can run several configurations; the model is loaded once and every
configuration writes its own resumable ``<output_dir>/<config>/results.jsonl``
plus ``images/<prompt_idx>.png``.

Examples
--------
All main configurations (BoN-2..16, CSVD, BOSS, single, random-pick)::

    python scripts/run_janus.py --configs all \
        --model_path models/Janus-Pro-7B \
        --output_dir results/block3_full

One configuration::

    python scripts/run_janus.py --configs boss_10_3_2_288 \
        --model_path models/Janus-Pro-7B --num_samples 800

Adaptive BOSS (Phase-1-gated early exit)::

    python scripts/run_janus.py --configs adaboss_neg05_2_5_288 \
        --model_path models/Janus-Pro-7B

Configuration names are the ones in :mod:`boss.methods.configs`; each one writes
to its own sub-directory, so re-running a configuration resumes where it stopped.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from boss.io_utils import append_jsonl, done_prompt_idxs, ensure_dir, load_prompts
from boss.methods import janus_methods
from boss.methods.configs import ADAPTIVE_CONFIGS, JANUS_CONFIGS
from boss.paths import PROMPTS_PATH, RESULTS_DIR

#: Unified table: name -> (method, params).
CONFIGS = dict(JANUS_CONFIGS)
CONFIGS.update({name: ("adaptive_boss", params) for name, params in ADAPTIVE_CONFIGS.items()})

OPTIONAL_FIELDS = (
    "all_aggs", "chosen", "phase1_best_agg", "phase1_aggs",
    "phase1_max", "phase2_run", "early_exit",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", default="all",
                   help="comma-separated config names, or 'all' "
                        f"(choices: {', '.join(CONFIGS)})")
    p.add_argument("--model_path", default=os.environ.get("BOSS_JANUS_MODEL", "models/Janus-Pro-7B"))
    p.add_argument("--prompts_path", default=str(PROMPTS_PATH))
    p.add_argument("--output_dir", default=str(RESULTS_DIR / "block3_full"))
    p.add_argument("--num_samples", type=int, default=800, help="0 = all prompts")
    p.add_argument("--cfg_weight", type=float, default=5.0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_images", action="store_true",
                   help="skip writing PNGs (self-verifier-only runs)")
    return p.parse_args()


def resolve_configs(spec: str):
    if spec.strip() == "all":
        return list(CONFIGS)
    names = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        raise SystemExit(f"unknown config(s) {unknown}; choices: {list(CONFIGS)}")
    return names


def main() -> None:
    args = parse_args()
    configs = resolve_configs(args.configs)

    import numpy as np
    import torch

    from boss.models.janus import JanusBackend

    prompts = load_prompts(args.prompts_path, args.num_samples)
    print(f"[janus] {len(prompts)} prompts | configs={configs}")

    backend = JanusBackend(args.model_path, cfg_weight=args.cfg_weight,
                           temperature=args.temperature)

    for config in configs:
        method, params = CONFIGS[config]
        out_dir = os.path.join(args.output_dir, config)
        img_dir = ensure_dir(os.path.join(out_dir, "images"))
        ckpt_path = os.path.join(out_dir, "results.jsonl")
        done = done_prompt_idxs(ckpt_path)
        print(f"[janus / {config}] method={method} params={params} | "
              f"resuming {len(done)} done -> {out_dir}")

        t0 = time.time()
        n_proc = 0
        n_early = 0
        for idx, item in enumerate(prompts):
            if idx in done:
                continue
            prompt, vqa_list = item["prompt"], item["vqa_list"]
            # Per-prompt seed: the N Phase-1 samples must be independent across
            # prompts, and re-running a single prompt must reproduce it exactly.
            torch.manual_seed(args.seed + idx)
            np.random.seed(args.seed + idx)
            try:
                result = janus_methods.dispatch(backend, method, params, prompt, vqa_list,
                                                seed=args.seed)
            except Exception as exc:  # keep going: one bad prompt must not kill a sweep
                print(f"  ERROR on {idx}: {exc}")
                traceback.print_exc()
                continue

            img_path = os.path.join(img_dir, f"{idx:04d}.png")
            if not args.no_images:
                result["image"].save(img_path)

            record = {
                "prompt_idx": idx,
                "prompt": prompt,
                "skills": item.get("skills", []),
                "agg_score": result["agg_score"],
                "scores": result["scores"],
                "details": result["details"],
                "n_generations": result["n_generations"],
                "image_path": img_path,
            }
            for key in OPTIONAL_FIELDS:
                if key in result:
                    record[key] = result[key]
            append_jsonl(ckpt_path, record)

            n_proc += 1
            n_early += int(bool(result.get("early_exit")))
            rate = n_proc / max(time.time() - t0, 1e-3) * 60
            sat = float(np.mean([s >= 0.5 for s in result["scores"]]))
            print(f"[{idx + 1}/{len(prompts)}] cfg={config} sat={sat:.2f} "
                  f"agg={result['agg_score']:.3f} ngens={result['n_generations']} "
                  f"| {rate:.1f}/min")
        msg = (f"[janus / {config}] done: {n_proc} processed in "
               f"{(time.time() - t0) / 60:.1f} min")
        if method == "adaptive_boss":
            msg += f" | early exits {n_early}/{n_proc} ({100 * n_early / max(n_proc, 1):.1f}%)"
        print(msg)


if __name__ == "__main__":
    main()
