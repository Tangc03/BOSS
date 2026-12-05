"""Post-hoc AdaBOSS routing analysis for UniAR (SFT / RL), self-verify metric.

No generation. Reads existing results.jsonl only (safe to run alongside the
live generation jobs). UniAR has no Qwen verdicts yet, so quality is measured
on the model's own latent self-verify score (same metric as the mid-run
snapshot): per-prompt all_pass (all VQA sat_prob > 0.5) and mean agg_score.

Routing (exactly the Janus AdaBOSS rule):
  per prompt, let m = max(phase1_aggs)  [phase-1 = the shared bon_10 pool]
  if m >= threshold: early-exit -> take phase-1 best  (== bon_10 pick, 10 gens)
  else:              keep the full BOSS result         (n + k*m gens)
Because phase1_best_agg == bon_10 agg exactly (verified, max|diff|=0), the
early-exit branch reproduces bon_10's outcome with zero approximation.

Thresholds are swept over percentiles of the per-prompt max(phase1_aggs)
distribution (a percentile p means "early-exit the easiest p% of prompts").
For each threshold we report the P1/P2 routing split, mean generations, and
self-verify all_pass / mean-agg, bracketed by the two anchors:
  bon_10        (always early-exit, floor cost 10 gens)
  always-BOSS   (never early-exit, full backbone cost)

Usage:
    python3 scripts/analysis/uniar_adaboss_posthoc.py \
        --results_root results/uniar_full --models sft rl \
        --out results/uniar_full/adaboss_posthoc.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from boss.paths import RESULTS_DIR

BOSS_BACKBONES = ["boss_10_2_3_450", "boss_10_2_5_450", "boss_10_2_3_675"]
DEFAULT_PCTS = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


def load(path):
    d = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            d[r["prompt_idx"]] = r
    return d


def all_pass(rec, th=0.5):
    s = rec["scores"]
    return int(bool(s) and all(x > th for x in s))


def eval_routing(boss, bon10, threshold):
    """Route each prompt; return metrics over all shared prompts."""
    n_p1 = n_p2 = 0
    passes = []
    aggs = []
    gens = []
    for idx, r in boss.items():
        if idx not in bon10:
            continue
        m = max(r["phase1_aggs"])
        if m >= threshold:  # early-exit -> bon_10 outcome
            src = bon10[idx]
            n_p1 += 1
            gens.append(10)
        else:               # keep full BOSS
            src = r
            n_p2 += 1
            gens.append(r["n_generations"])
        passes.append(all_pass(src))
        aggs.append(src["agg_score"])
    n = len(passes)
    return {
        "n": n,
        "n_p1": n_p1,
        "n_p2": n_p2,
        "frac_p1": n_p1 / n if n else 0.0,
        "all_pass": float(np.mean(passes)) if passes else 0.0,
        "mean_agg": float(np.mean(aggs)) if aggs else 0.0,
        "mean_gens": float(np.mean(gens)) if gens else 0.0,
    }


def analyse_model(base, pcts, seed):
    """Return dict for one model dir (e.g. results/uniar_full/sft)."""
    bon10 = load(os.path.join(base, "bon_10", "results.jsonl"))
    bon16_path = os.path.join(base, "bon_16", "results.jsonl")
    bon16 = load(bon16_path) if os.path.exists(bon16_path) else None

    out = {"anchors": {}, "configs": {}}
    # bon_10 anchor (always early-exit)
    out["anchors"]["bon_10"] = {
        "all_pass": float(np.mean([all_pass(r) for r in bon10.values()])),
        "mean_agg": float(np.mean([r["agg_score"] for r in bon10.values()])),
        "mean_gens": 10.0,
        "n": len(bon10),
    }
    if bon16:
        out["anchors"]["bon_16"] = {
            "all_pass": float(np.mean([all_pass(r) for r in bon16.values()])),
            "mean_agg": float(np.mean([r["agg_score"] for r in bon16.values()])),
            "mean_gens": 16.0,
            "n": len(bon16),
        }

    rng = np.random.RandomState(seed)
    for cfg in BOSS_BACKBONES:
        p = os.path.join(base, cfg, "results.jsonl")
        if not os.path.exists(p):
            continue
        boss = load(p)
        shared = [i for i in boss if i in bon10]

        # always-BOSS anchor
        always = eval_routing(boss, bon10, threshold=-float("inf"))

        # calibration split (threshold picked on calib half, honest report on both)
        perm = rng.permutation(len(shared))
        half = len(shared) // 2
        calib = sorted(shared[i] for i in perm[:half])
        calib_max = sorted(max(boss[i]["phase1_aggs"]) for i in calib)

        rows = []
        for pct in pcts:
            if pct <= 0:
                thr = -float("inf")     # never early-exit == always-BOSS
            elif pct >= 100:
                thr = float("inf")      # always early-exit == bon_10
            else:
                thr = float(np.percentile(calib_max, pct))
            full = eval_routing(boss, bon10, thr)
            rows.append({
                "pct": pct,
                "threshold": (1e9 if thr == float("inf")
                              else -1e9 if thr == -float("inf") else thr),
                **full,
            })
        out["configs"][cfg] = {
            "always_boss": always,
            "n_shared": len(shared),
            "rows": rows,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default=str(RESULTS_DIR / "uniar_full"))
    ap.add_argument("--models", nargs="+", default=["sft", "rl"])
    ap.add_argument("--percentiles", nargs="+", type=float, default=DEFAULT_PCTS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(RESULTS_DIR / "uniar_full" / "adaboss_posthoc.json"))
    args = ap.parse_args()

    result = {"metric": "latent_self_verify",
              "note": "quality = self-verify all_pass / mean_agg; no Qwen judge yet",
              "models": {}}
    for m in args.models:
        base = os.path.join(args.results_root, m)
        result["models"][m] = analyse_model(base, args.percentiles, args.seed)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    # ---- console report ----
    for m, mres in result["models"].items():
        print(f"\n{'='*78}\n  UniAR-{m.upper()}  (metric: latent self-verify)\n{'='*78}")
        a = mres["anchors"]
        if "bon_10" in a:
            print(f"  anchor bon_10      : all_pass={a['bon_10']['all_pass']*100:5.1f}%  "
                  f"mean_agg={a['bon_10']['mean_agg']:+.3f}  gens=10.0")
        if "bon_16" in a:
            print(f"  anchor bon_16      : all_pass={a['bon_16']['all_pass']*100:5.1f}%  "
                  f"mean_agg={a['bon_16']['mean_agg']:+.3f}  gens=16.0")
        for cfg, c in mres["configs"].items():
            ab = c["always_boss"]
            print(f"\n  --- {cfg}  (always-BOSS: all_pass={ab['all_pass']*100:.1f}%  "
                  f"mean_agg={ab['mean_agg']:+.3f}  gens={ab['mean_gens']:.1f}) ---")
            print(f"      {'pct':>4} {'thr':>8} {'P1':>4} {'P2':>4} "
                  f"{'gens':>6} {'all_pass':>9} {'mean_agg':>9}")
            for r in c["rows"]:
                ts = ("+inf" if r["threshold"] >= 1e9 else
                      "-inf" if r["threshold"] <= -1e9 else f"{r['threshold']:+.3f}")
                print(f"      {r['pct']:>4.0f} {ts:>8} {r['n_p1']:>4} {r['n_p2']:>4} "
                      f"{r['mean_gens']:>6.2f} {r['all_pass']*100:>8.1f}% {r['mean_agg']:>+9.3f}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
