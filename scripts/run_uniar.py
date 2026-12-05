#!/usr/bin/env python
"""Run the UniAR test-time-scaling experiments (SFT and RL checkpoints).

Per prompt the driver generates **one shared pool** of ``--pool_size`` rollouts
and latent-self-verifies all of them once; every requested configuration is
derived from that pool (BoN = slice + argmax, BOSS = pool[:n] + suffix resume,
CSVD round 1 = pool[:k]).  Only the finally selected image is decoded to RGB.

Examples
--------
::

    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python \
    python scripts/run_uniar.py --configs all \
        --model_path models/UniAR-SFT \
        --output_dir results/uniar_full/sft --num_samples 800

    python scripts/run_uniar.py --configs boss_10_2_3_450 \
        --model_path models/UniAR-RL \
        --output_dir results/uniar_full/rl
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from boss.io_utils import append_jsonl, done_prompt_idxs, ensure_dir, load_prompts
from boss.methods import uniar_methods
from boss.methods.configs import UNIAR_CONFIGS
from boss.paths import PROMPTS_PATH, RESULTS_DIR

OPTIONAL_FIELDS = ("all_aggs", "chosen", "phase1_best_agg", "phase1_aggs")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", default="all",
                   help=f"comma-separated config names, or 'all' (choices: {', '.join(UNIAR_CONFIGS)})")
    p.add_argument("--model_path", required=True, help="UniAR-SFT or UniAR-RL checkpoint")
    p.add_argument("--prompts_path", default=str(PROMPTS_PATH))
    p.add_argument("--output_dir", default=str(RESULTS_DIR / "uniar_full" / "sft"))
    p.add_argument("--num_samples", type=int, default=800, help="0 = all prompts")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--cfg", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pool_size", type=int, default=16,
                   help="shared per-prompt generation pool size (>= max N and max K)")
    p.add_argument("--chat_template", default=None,
                   help="chat_template.jinja to inject when the processor has none "
                        "(the SFT processor ships without one)")
    p.add_argument("--no_images", action="store_true", help="skip decoding/saving PNGs")
    return p.parse_args()


def resolve_configs(spec: str):
    if spec.strip() == "all":
        return list(UNIAR_CONFIGS)
    names = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [n for n in names if n not in UNIAR_CONFIGS]
    if unknown:
        raise SystemExit(f"unknown config(s) {unknown}; choices: {list(UNIAR_CONFIGS)}")
    return names


def main() -> None:
    args = parse_args()
    configs = resolve_configs(args.configs)

    import numpy as np
    import torch

    from boss.models.uniar import UniARScorer

    max_needed = max(
        max(params.get("n", 1), params.get("k", 1)) for _, params in UNIAR_CONFIGS.values()
    )
    if args.pool_size < max_needed:
        raise SystemExit(f"--pool_size must be >= {max_needed} for the requested configs")

    prompts = load_prompts(args.prompts_path, args.num_samples)
    print(f"[uniar] {len(prompts)} prompts | configs={configs} pool={args.pool_size}")

    scorer = UniARScorer(args.model_path, temperature=args.temperature, cfg=args.cfg,
                         chat_template=args.chat_template)

    state = {}
    for config in configs:
        out_dir = os.path.join(args.output_dir, config)
        img_dir = ensure_dir(os.path.join(out_dir, "images"))
        ckpt_path = os.path.join(out_dir, "results.jsonl")
        state[config] = {
            "img_dir": img_dir,
            "ckpt_path": ckpt_path,
            "done": done_prompt_idxs(ckpt_path),
        }
        print(f"[uniar / {config}] resuming {len(state[config]['done'])} done -> {out_dir}")

    t0 = time.time()
    n_proc = 0
    for idx, item in enumerate(prompts):
        pending = [c for c in configs if idx not in state[c]["done"]]
        if not pending:
            continue
        prompt, vqa_list = item["prompt"], item["vqa_list"]

        torch.manual_seed(args.seed + idx)
        np.random.seed(args.seed + idx)
        try:
            pool = uniar_methods.build_pool(scorer, prompt, vqa_list, args.pool_size)
        except Exception as exc:
            print(f"  POOL ERROR on {idx}: {exc}")
            traceback.print_exc()
            continue

        for config in pending:
            st = state[config]
            method, params = UNIAR_CONFIGS[config]
            try:
                result = uniar_methods.dispatch(scorer, method, params, prompt, vqa_list, pool)
            except Exception as exc:
                print(f"  ERROR {config} on {idx}: {exc}")
                traceback.print_exc()
                continue

            img_path = os.path.join(st["img_dir"], f"{idx:04d}.png")
            if not args.no_images:
                scorer.decode_one(result["raw_best"]).save(img_path)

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
            append_jsonl(st["ckpt_path"], record)
            st["done"].add(idx)

        n_proc += 1
        rate = n_proc / max(time.time() - t0, 1e-3) * 60
        print(f"[{idx + 1}/{len(prompts)}] pool done ({len(pending)} configs) | "
              f"{rate:.2f} prompts/min ETA {(len(prompts) - n_proc) / max(rate, 1e-6):.0f}min")

    print(f"[uniar] done: {n_proc} prompts in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
