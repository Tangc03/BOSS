"""
Post-hoc adaptive routing analysis (full version).

Reconstructs bon_10 Qwen verdicts from existing BOSS runs:
  All 4 BOSS-10 configs share identical Phase-1 (deterministic seed=42).
  For any prompt where BOSS final image == Phase-1 best image, the BOSS qwen
  verdict equals bon_10's verdict.

  Across 4 BOSS-10 configs, ~611/800 prompts have at least one config where
  Phase-2 fails to beat Phase-1, so we recover bon_10 verdicts for those.

  For the remaining ~189 prompts, we mark bon_10 verdict as UNKNOWN and either
  skip them (test on the 611) or fall back to BOSS verdict (conservative — this
  treats those prompts as if always-BOSS was used regardless of routing).

Usage:
    python3 scripts/analysis/adaptive_analysis.py \
        --results_root results/block3_full \
        --out results/block3_full/adaptive_analysis.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from boss.paths import RESULTS_DIR as BOSS_RESULTS_DIR

#: Overridden by --results_root in main().
RESULTS_DIR = BOSS_RESULTS_DIR / "block3_full"


def load_results(cfg, root=None):
    out = {}
    with open((root or RESULTS_DIR) / cfg / "results.jsonl") as f:
        for line in f:
            r = json.loads(line)
            out[r["prompt_idx"]] = r
    return out


def load_verdicts(cfg, root=None):
    p = (root or RESULTS_DIR) / cfg / "qwen_verdicts.jsonl"
    if not p.exists():
        return None
    out = {}
    with open(p) as f:
        for line in f:
            r = json.loads(line)
            vs = r["verdicts"]
            all_ok = int(all(v.get("correct", 0) == 1 for v in vs))
            mean_ok = float(np.mean([v.get("correct", 0) for v in vs]))
            out[r["prompt_idx"]] = {"pass": all_ok, "mean_correct": mean_ok}
    return out


def reconstruct_bon10(boss10_cfgs, root=None):
    """Build bon_10 verdicts by taking BOSS verdicts where Phase-1 wins.
    Returns dict[idx]->verdict for prompts we can recover."""
    bon10 = {}
    for cfg in boss10_cfgs:
        results = load_results(cfg, root)
        verdicts = load_verdicts(cfg, root)
        if verdicts is None:
            continue
        for idx, r in results.items():
            if idx in bon10:
                continue
            if abs(r["agg_score"] - r["phase1_best_agg"]) < 1e-9:
                # Phase-1 won → BOSS image == bon_10's chosen image
                if idx in verdicts:
                    bon10[idx] = verdicts[idx]
    return bon10


def adaptive_eval(boss_results, boss_verdicts, bon10_verdicts, threshold,
                  fallback="conservative"):
    """Evaluate adaptive routing on ALL prompts.

    fallback for prompts routed to P1 but bon_10 verdict missing:
      'conservative' = use BOSS verdict (treats prompt as if always-BOSS)
      'skip' = exclude from metric (smaller test set)
    """
    correct_pass = 0
    correct_mean = 0.0
    n_p1 = 0
    n_p2 = 0
    n_total = 0
    n_p1_recovered = 0
    n_p1_fallback = 0
    for idx, r in boss_results.items():
        max_p1 = max(r["phase1_aggs"])
        if max_p1 >= threshold:
            if idx in bon10_verdicts:
                v = bon10_verdicts[idx]
                n_p1_recovered += 1
                n_p1 += 1
            else:
                if fallback == "skip":
                    continue
                v = boss_verdicts[idx]
                n_p1_fallback += 1
                n_p1 += 1
        else:
            v = boss_verdicts[idx]
            n_p2 += 1
        correct_pass += v["pass"]
        correct_mean += v["mean_correct"]
        n_total += 1
    return {
        "n_total": n_total,
        "pass_rate": correct_pass / n_total if n_total else 0,
        "mean_correct": correct_mean / n_total if n_total else 0,
        "n_routed_p1": n_p1,
        "n_routed_p2": n_p2,
        "n_p1_recovered": n_p1_recovered,
        "n_p1_fallback": n_p1_fallback,
    }


def calibrate_threshold(boss_results, boss_verdicts, bon10_verdicts,
                        calib_idxs, percentiles, fallback="conservative"):
    """Compute threshold values from calibration set."""
    calib_vals = sorted([max(boss_results[i]["phase1_aggs"]) for i in calib_idxs])
    out = {}
    for pct in percentiles:
        if pct >= 100:
            out[pct] = float("inf")
        elif pct <= 0:
            out[pct] = -float("inf")
        else:
            out[pct] = float(np.percentile(calib_vals, pct))
    return out


def main():
    global RESULTS_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default=str(BOSS_RESULTS_DIR / "block3_full"),
                    help="dir holding the BOSS / BoN result directories")
    ap.add_argument("--boss_configs", nargs="+", default=[
        "boss_10_2_3_288",
        "boss_10_3_2_288",
        "boss_10_2_5_288",
        "boss_10_2_3_432",
    ])
    ap.add_argument("--bon10_dir", default="bon_10")
    ap.add_argument("--bon16_dir", default="bon_16")
    ap.add_argument("--out", default=str(BOSS_RESULTS_DIR / "block3_full" / "adaptive_analysis.json"))
    ap.add_argument("--percentiles", nargs="+", type=float,
                    default=[0, 10, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65,
                             70, 75, 80, 85, 90, 95, 100])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.results_root)
    RESULTS_DIR = root

    bon10_real = load_verdicts(args.bon10_dir, root)
    bon16_v = load_verdicts(args.bon16_dir, root)

    # Reconstruct bon_10 from BOSS-10 P1-wins
    bon10_recon = reconstruct_bon10(args.boss_configs, root)
    print(f"bon_10 reconstructed verdicts: {len(bon10_recon)}/800 (from BOSS Phase-1 wins)")
    print(f"bon_10 real verdicts: {len(bon10_real) if bon10_real else 0}")

    # Use real if available, else reconstructed
    if bon10_real and len(bon10_real) >= 700:
        bon10 = bon10_real
        bon10_source = "real bon_10 run"
    else:
        bon10 = bon10_recon
        bon10_source = "reconstructed from BOSS Phase-1 wins"

    print(f"\nUsing bon_10 source: {bon10_source} (n={len(bon10)})")

    out = {"meta": {"bon10_source": bon10_source, "bon10_n": len(bon10)},
           "baselines": {}, "configs": {}}

    if bon16_v:
        out["baselines"]["bon_16"] = {
            "pass_rate": float(np.mean([v["pass"] for v in bon16_v.values()])),
            "mean_correct": float(np.mean([v["mean_correct"] for v in bon16_v.values()])),
            "n": len(bon16_v),
        }
    if bon10:
        out["baselines"]["bon_10"] = {
            "pass_rate": float(np.mean([v["pass"] for v in bon10.values()])),
            "mean_correct": float(np.mean([v["mean_correct"] for v in bon10.values()])),
            "n": len(bon10),
            "note": "may be partial if reconstructed",
        }

    rng = np.random.RandomState(args.seed)

    for cfg in args.boss_configs:
        boss_r = load_results(cfg, root)
        boss_v = load_verdicts(cfg, root)
        if boss_v is None:
            continue

        always_pass = float(np.mean([v["pass"] for v in boss_v.values()]))
        always_mean = float(np.mean([v["mean_correct"] for v in boss_v.values()]))

        all_idxs = sorted(boss_r.keys())
        perm = rng.permutation(len(all_idxs))
        n_calib = len(all_idxs) // 2
        calib_idxs = sorted([all_idxs[i] for i in perm[:n_calib]])
        test_idxs = sorted([all_idxs[i] for i in perm[n_calib:]])

        thresholds = calibrate_threshold(boss_r, boss_v, bon10,
                                         calib_idxs, args.percentiles)

        cfg_out = {
            "always_boss_pass": always_pass,
            "always_boss_mean": always_mean,
            "n_test": len(test_idxs),
            "thresholds": [],
        }
        for pct in args.percentiles:
            thr = thresholds[pct]
            # Eval on ALL 800 (full split) for transparency, but threshold from calib
            full_eval = adaptive_eval(
                boss_r, boss_v, bon10, thr, fallback="conservative")
            test_only = {idx: boss_r[idx] for idx in test_idxs}
            test_eval = adaptive_eval(
                test_only, boss_v, bon10, thr, fallback="conservative")
            cfg_out["thresholds"].append({
                "percentile": pct,
                "threshold": float(thr) if thr not in (float("inf"), -float("inf"))
                              else (1e9 if thr == float("inf") else -1e9),
                "full_800": full_eval,
                "test_held_out": test_eval,
            })
        out["configs"][cfg] = cfg_out

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {args.out}")

    print("\n=== ADAPTIVE ROUTING (full 800, calibration-based threshold) ===")
    if "bon_16" in out["baselines"]:
        b = out["baselines"]["bon_16"]
        print(f"bon_16 (full 800):  pass={b['pass_rate']:.4f}  mean={b['mean_correct']:.4f}")
    if "bon_10" in out["baselines"]:
        b = out["baselines"]["bon_10"]
        print(f"bon_10 (n={b['n']}):  pass={b['pass_rate']:.4f}  mean={b['mean_correct']:.4f}")
    print()
    for cfg, c in out["configs"].items():
        print(f"--- {cfg}  always_boss={c['always_boss_pass']:.4f} pass / {c['always_boss_mean']:.4f} mean ---")
        for t in c["thresholds"]:
            f = t["full_800"]
            r = t["test_held_out"]
            print(f"  pct={t['percentile']:>3}  thr={t['threshold']:+.3f}  "
                  f"FULL: P1={f['n_routed_p1']:>3}/P2={f['n_routed_p2']:>3} "
                  f"pass={f['pass_rate']:.4f} mean={f['mean_correct']:.4f}  "
                  f"(p1_recov={f['n_p1_recovered']}/p1_fb={f['n_p1_fallback']})")


if __name__ == "__main__":
    main()
