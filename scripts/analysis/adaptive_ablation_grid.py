"""
Adaptive BOSS hyperparameter ablation grid.

Tests Adaptive routing on each BOSS-10 Phase-2 config × threshold percentile.
Test set: 611 prompts where bon_10 verdict is recoverable from BOSS Phase-1 wins
(all 4 BOSS-10 configs share deterministic Phase-1 with seed=42).

Note: BOSS-6 configs have a different Phase-1 (n=6, not 10), so they need a
separate bon_6 reconstruction — handled separately.

Usage:
    # reconstructed Phase-1 verdicts (n=611) -> adaptive_ablation_grid.json
    python3 scripts/analysis/adaptive_ablation_grid.py \
        --results_root results/block3_full \
        --out results/block3_full/adaptive_ablation_grid.json

    # Figure D variant: real bon_10 verdicts (n=800), reconstructed bon_6
    python3 scripts/analysis/adaptive_ablation_grid.py \
        --results_root results/block3_full \
        --bon10_source real --bon6_source reconstruct \
        --out results/block3_full/adaptive_ablation_real.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from boss.paths import RESULTS_DIR as BOSS_RESULTS_DIR
from boss.stats import binom_pvalue_two_sided

#: Overridden by --results_root in main().
RESULTS_DIR = BOSS_RESULTS_DIR / "block3_full"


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
            out[r["prompt_idx"]] = {"pass": all_ok, "mean": mean_ok}
    return out


def load_results(cfg, root=None):
    out = {}
    with open((root or RESULTS_DIR) / cfg / "results.jsonl") as f:
        for line in f:
            r = json.loads(line)
            out[r["prompt_idx"]] = r
    return out


def reconstruct_phase1_only(boss_cfgs, root=None):
    """For prompts where BOSS final == phase1_best, BOSS Qwen verdict equals
    the Phase-1-only verdict. Across multiple BOSS configs sharing Phase-1,
    we can recover Phase-1-only verdict for many prompts."""
    p1_v = {}
    for cfg in boss_cfgs:
        rs = load_results(cfg, root)
        vs = load_verdicts(cfg, root)
        if vs is None:
            continue
        for idx, r in rs.items():
            if idx in p1_v:
                continue
            if abs(r["agg_score"] - r["phase1_best_agg"]) < 1e-9:
                p1_v[idx] = vs[idx]
    return p1_v


def adaptive(boss_r, boss_v, p1_v, threshold, cost_p1, cost_total, test_idxs):
    n = len(test_idxs)
    passes, means = [], []
    n_p1 = 0; n_p2 = 0
    for idx in test_idxs:
        max_p1 = max(boss_r[idx]["phase1_aggs"])
        if max_p1 >= threshold:
            v = p1_v[idx]; n_p1 += 1
        else:
            v = boss_v[idx]; n_p2 += 1
        passes.append(v["pass"]); means.append(v["mean"])
    avg_gens = (cost_p1 * n_p1 + cost_total * n_p2) / n
    return {
        "n": n, "pass": float(np.mean(passes)), "mean": float(np.mean(means)),
        "n_p1": n_p1, "n_p2": n_p2, "avg_gens": avg_gens, "passes": passes,
    }


def mcnemar(passes_a, passes_b):
    a_yes_b_no = sum(1 for x, y in zip(passes_a, passes_b) if x == 1 and y == 0)
    a_no_b_yes = sum(1 for x, y in zip(passes_a, passes_b) if x == 0 and y == 1)
    n = a_yes_b_no + a_no_b_yes
    if n == 0:
        return 1.0
    k = min(a_yes_b_no, a_no_b_yes)
    return binom_pvalue_two_sided(k, n, 0.5)


def main():
    global RESULTS_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", default=str(BOSS_RESULTS_DIR / "block3_full"))
    ap.add_argument("--bon10_source", choices=["reconstruct", "real"], default="reconstruct",
                    help="'reconstruct' recovers the Phase-1-only verdicts from the BOSS "
                         "runs themselves (n=611); 'real' reads the standalone bon_10 run "
                         "(n=800)")
    ap.add_argument("--bon6_source", choices=["reconstruct", "real"], default="reconstruct",
                    help="same for the BOSS-6 family / bon_6 run")
    ap.add_argument("--bon10_dir", default="bon_10")
    ap.add_argument("--bon6_dir", default="bon_6")
    ap.add_argument("--out", default=None,
                    help="default: <results_root>/adaptive_ablation_grid.json")
    args = ap.parse_args()
    root = Path(args.results_root)
    RESULTS_DIR = root

    boss10_cfgs = ["boss_10_2_3_288", "boss_10_3_2_288",
                   "boss_10_2_5_288", "boss_10_2_3_432"]
    boss6_cfgs = ["boss_6_2_3_288", "boss_6_2_3_432"]

    def phase1_verdicts(source, real_dir, cfgs, label):
        if source == "real":
            v = load_verdicts(real_dir, root) or {}
            print(f"Real {real_dir}: {len(v)} prompts")
            return v
        v = reconstruct_phase1_only(cfgs, root)
        print(f"Reconstructed {label}: {len(v)} prompts")
        return v

    bon10 = phase1_verdicts(args.bon10_source, args.bon10_dir, boss10_cfgs, "bon_10")
    bon6 = phase1_verdicts(args.bon6_source, args.bon6_dir, boss6_cfgs, "bon_6")

    def restrict(bon, cfgs):
        """Keep only prompts every backbone of the family actually ran."""
        keep = None
        for cfg in cfgs:
            idxs = set(load_results(cfg, root))
            keep = idxs if keep is None else (keep & idxs)
        return {i: v for i, v in bon.items() if keep is None or i in keep}

    bon10 = restrict(bon10, boss10_cfgs)
    bon6 = restrict(bon6, boss6_cfgs)

    test10 = sorted(bon10.keys())
    test6 = sorted(bon6.keys())

    bon16 = load_verdicts("bon_16", root)

    info_map = {
        "boss_10_2_3_288": {"K": 2, "M": 3, "t": 288, "cost": 16, "p1": 10, "test": test10, "bon": bon10},
        "boss_10_3_2_288": {"K": 3, "M": 2, "t": 288, "cost": 16, "p1": 10, "test": test10, "bon": bon10},
        "boss_10_2_5_288": {"K": 2, "M": 5, "t": 288, "cost": 20, "p1": 10, "test": test10, "bon": bon10},
        "boss_10_2_3_432": {"K": 2, "M": 3, "t": 432, "cost": 16, "p1": 10, "test": test10, "bon": bon10},
        "boss_6_2_3_288":  {"K": 2, "M": 3, "t": 288, "cost": 12, "p1": 6,  "test": test6,  "bon": bon6},
        "boss_6_2_3_432":  {"K": 2, "M": 3, "t": 432, "cost": 12, "p1": 6,  "test": test6,  "bon": bon6},
    }

    percentiles = [0, 10, 20, 30, 40, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]
    out = {"baselines": {}, "configs": {}}

    print(f"\n=== Baselines ===")
    print(f"bon_10 (n={len(test10)}): pass={np.mean([bon10[i]['pass'] for i in test10]):.4f}  "
          f"mean={np.mean([bon10[i]['mean'] for i in test10]):.4f}")
    print(f"bon_6  (n={len(test6)}):  pass={np.mean([bon6[i]['pass'] for i in test6]):.4f}  "
          f"mean={np.mean([bon6[i]['mean'] for i in test6]):.4f}")
    print(f"bon_16 on test10:  pass={np.mean([bon16[i]['pass'] for i in test10]):.4f}  "
          f"mean={np.mean([bon16[i]['mean'] for i in test10]):.4f}")
    out["baselines"] = {
        # keys read by scripts/analysis/figures.py (Figure D)
        "bon_10": float(np.mean([bon10[i]['pass'] for i in test10])),
        "bon_16": float(np.mean([bon16[i]['pass'] for i in test10])),
        "bon_6": float(np.mean([bon6[i]['pass'] for i in test6])) if test6 else None,
        # keys of the original reconstructed grid
        "bon_10_test10": float(np.mean([bon10[i]['pass'] for i in test10])),
        "bon_16_test10": float(np.mean([bon16[i]['pass'] for i in test10])),
        "bon_6_test6": float(np.mean([bon6[i]['pass'] for i in test6])) if test6 else None,
    }

    for cfg, info in info_map.items():
        boss_r = load_results(cfg, root)
        boss_v = load_verdicts(cfg, root)
        if boss_v is None:
            print(f"SKIP {cfg}")
            continue

        always = adaptive(boss_r, boss_v, info["bon"], float("inf"),
                          info["p1"], info["cost"], info["test"])
        always_passes = always["passes"]

        always_dict = {"pass": always["pass"], "mean": always["mean"],
                       "gens": always["avg_gens"]}
        cfg_out = {
            "K": info["K"], "M": info["M"], "t_cut": info["t"],
            "cost_total": info["cost"], "cost_p1": info["p1"],
            "n_test": len(info["test"]),
            "always": always_dict,
            "always_boss": always_dict,
            "thresholds": [],
        }

        p1_max_all = sorted([max(boss_r[i]["phase1_aggs"]) for i in boss_r])

        print(f"\n--- {cfg}  K={info['K']} M={info['M']} t={info['t']} cost={info['cost']}  "
              f"n_test={len(info['test'])}  always: pass={always['pass']:.4f}, gens={always['avg_gens']:.1f} ---")
        for pct in percentiles:
            if pct >= 100:
                thr = float("inf"); thr_str = "+inf"
            elif pct <= 0:
                thr = -float("inf"); thr_str = "-inf"
            else:
                thr = float(np.percentile(p1_max_all, pct))
                thr_str = f"{thr:+.3f}"
            adp = adaptive(boss_r, boss_v, info["bon"], thr,
                           info["p1"], info["cost"], info["test"])
            p_mc = mcnemar(adp["passes"], always_passes)
            d_pass = adp["pass"] - always["pass"]
            d_gens = adp["avg_gens"] - always["avg_gens"]
            mark = ""
            if adp["pass"] >= always["pass"] - 0.0001 and adp["avg_gens"] < always["avg_gens"]:
                mark = " *Pareto"
            sig = f" p_mc={p_mc:.3f}" if p_mc < 0.10 else ""
            print(f"  pct={pct:>3}  thr={thr_str:>8}  P1={adp['n_p1']:>3} P2={adp['n_p2']:>3}  "
                  f"pass={adp['pass']:.4f}({d_pass:+.4f})  mean={adp['mean']:.4f}  "
                  f"gens={adp['avg_gens']:.2f}({d_gens:+.2f}){mark}{sig}")
            cfg_out["thresholds"].append({
                "pct": pct,
                "thr": thr if thr not in (float("inf"), -float("inf"))
                       else (1e9 if thr == float("inf") else -1e9),
                "n_p1": adp["n_p1"], "n_p2": adp["n_p2"],
                "pass": adp["pass"], "delta_pass": d_pass,
                "mean": adp["mean"], "gens": adp["avg_gens"],
                "mcnemar_p": p_mc,
            })
        out["configs"][cfg] = cfg_out

    out_path = Path(args.out) if args.out else root / "adaptive_ablation_grid.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
