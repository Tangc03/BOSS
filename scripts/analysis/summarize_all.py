"""Cross-model Qwen-judge summary: BoN / BOSS / AdaBOSS / CSVD across
Janus-pro (block3_full), UniAR-SFT, UniAR-RL. No generation, read-only.

Metric (same convention as block3_aggregate.py):
  qwen_sat  = mean_prompt(n_correct / n_total)          # per-constraint satisfaction
  qwen_pass = mean_prompt(n_correct == n_total)         # all-constraints-pass
  mean_gens = mean_prompt(n_generations)                # compute cost

UniAR has no adaboss dir -> computed post-hoc here on the SAME Qwen metric:
  per prompt, m = max(boss.phase1_aggs); if m >= thr -> early-exit, take bon_10's
  Qwen verdict (10 gens); else take boss's Qwen verdict (boss n_generations).
  phase1 pool == bon_10 pool, so early-exit reproduces bon_10 exactly.
Janus adaboss dirs already exist with verdicts, so they're read directly.

Usage:
    python3 scripts/analysis/summarize_all.py \
        --janus_root results/block3_full \
        --uniar_root results/uniar_full \
        --out results/uniar_full/all_qwen_summary.json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from boss.paths import RESULTS_DIR

THR = 0.5  # verdict correctness threshold already baked into qwen_n_correct


def load_jsonl(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def by_idx(recs):
    return {r["prompt_idx"]: r for r in recs} if recs else {}


def qwen_metrics(verdict_recs):
    """sat_rate, all_pass over judged prompts."""
    if not verdict_recs:
        return None, None, 0
    sat = np.mean([r["qwen_sat_rate"] for r in verdict_recs])
    ap = np.mean([float(r["qwen_n_correct"] == r["qwen_n_total"]) for r in verdict_recs])
    return float(sat), float(ap), len(verdict_recs)


def self_metrics(rec):
    """Self-verify sat/pass/agg for one results record (scores in [0,1])."""
    s = rec["scores"]
    if not s:
        return None
    sat = float(np.mean([x >= THR for x in s]))
    ap = float(min(s) >= THR)
    return sat, ap, rec["agg_score"]


def config_row(cfg_dir):
    """Metrics for a normal config dir (bon/boss/csvd/adaboss)."""
    res = load_jsonl(os.path.join(cfg_dir, "results.jsonl"))
    qv = load_jsonl(os.path.join(cfg_dir, "qwen_verdicts.jsonl"))
    if res is None or qv is None:
        return None
    # align cost to judged prompts
    ri = by_idx(res)
    judged_idx = [r["prompt_idx"] for r in qv]
    gens = [ri[i]["n_generations"] for i in judged_idx if i in ri]
    sat, ap, n = qwen_metrics(qv)
    # self-verify over the same judged prompts
    sv = [self_metrics(ri[i]) for i in judged_idx if i in ri]
    sv = [x for x in sv if x]
    self_sat = float(np.mean([x[0] for x in sv])) if sv else None
    self_pass = float(np.mean([x[1] for x in sv])) if sv else None
    self_agg = float(np.mean([x[2] for x in sv])) if sv else None
    return {"sat": sat, "pass": ap, "gens": float(np.mean(gens)) if gens else None,
            "n": n, "self_sat": self_sat, "self_pass": self_pass, "self_agg": self_agg}


def adaboss_posthoc(base, backbone, thr):
    """UniAR AdaBOSS on Qwen metric. base=results/uniar_full/<model>."""
    bon10_res = by_idx(load_jsonl(os.path.join(base, "bon_10", "results.jsonl")))
    bon10_qv = by_idx(load_jsonl(os.path.join(base, "bon_10", "qwen_verdicts.jsonl")))
    boss_res = by_idx(load_jsonl(os.path.join(base, backbone, "results.jsonl")))
    boss_qv = by_idx(load_jsonl(os.path.join(base, backbone, "qwen_verdicts.jsonl")))
    if not (bon10_qv and boss_qv and boss_res):
        return None
    bon10_res = bon10_res  # for self-verify of early-exit picks
    sat_list, pass_list, gens_list = [], [], []
    ssat_list, spass_list, sagg_list = [], [], []
    n_p1 = n_p2 = 0
    for idx, br in boss_res.items():
        if idx not in bon10_qv or idx not in boss_qv:
            continue
        m = max(br["phase1_aggs"])
        if m >= thr:  # early-exit -> bon_10 outcome
            v = bon10_qv[idx]; sr = bon10_res[idx]; n_p1 += 1; g = 10
        else:         # keep BOSS
            v = boss_qv[idx]; sr = br; n_p2 += 1; g = br["n_generations"]
        sat_list.append(v["qwen_sat_rate"])
        pass_list.append(float(v["qwen_n_correct"] == v["qwen_n_total"]))
        gens_list.append(g)
        sm = self_metrics(sr)
        if sm:
            ssat_list.append(sm[0]); spass_list.append(sm[1]); sagg_list.append(sm[2])
    n = len(sat_list)
    if n == 0:
        return None
    return {"sat": float(np.mean(sat_list)), "pass": float(np.mean(pass_list)),
            "gens": float(np.mean(gens_list)), "n": n,
            "self_sat": float(np.mean(ssat_list)) if ssat_list else None,
            "self_pass": float(np.mean(spass_list)) if spass_list else None,
            "self_agg": float(np.mean(sagg_list)) if sagg_list else None,
            "frac_p1": n_p1 / n, "backbone": backbone, "thr": thr}


def fam(name):
    if name.startswith("bon"): return "BoN"
    if name.startswith("boss"): return "BOSS"
    if name.startswith("csvd"): return "CSVD"
    if name.startswith("adaboss"): return "AdaBOSS"
    return "?"


def summarize_dir(root):
    rows = {}
    for d in sorted(os.listdir(root)):
        full = os.path.join(root, d)
        if not os.path.isdir(full):
            continue
        r = config_row(full)
        if r:
            rows[d] = r
    return rows


def fmt(v, p=3):
    return "—" if v is None else f"{v:.{p}f}"


def print_table(title, rows, extra=None):
    print(f"\n### {title}")
    hdr = (f"{'config':<22}{'family':<9}{'gens':>7}"
           f"{'self_sat':>9}{'self_pass':>10}{'self_agg':>9}"
           f"{'qwen_sat':>10}{'qwen_pass':>11}{'n':>6}")
    print(hdr)
    print("-" * len(hdr))
    allrows = list(rows.items())
    for name, r in sorted(allrows, key=lambda kv: (fam(kv[0]), kv[1]["gens"] or 0)):
        print(f"{name:<22}{fam(name):<9}{fmt(r['gens'],2):>7}"
              f"{fmt(r['self_sat']):>9}{fmt(r['self_pass']):>10}{fmt(r['self_agg']):>9}"
              f"{fmt(r['sat']):>10}{fmt(r['pass']):>11}{r['n']:>6}")
    if extra:
        for name, r in extra:
            tag = f"{name}(bb={r['backbone']},thr={r['thr']:+.1f},P1={r['frac_p1']*100:.0f}%)"
            print(f"{tag:<31}{fmt(r['gens'],2):>7}"
                  f"{fmt(r['self_sat']):>9}{fmt(r['self_pass']):>10}{fmt(r['self_agg']):>9}"
                  f"{fmt(r['sat']):>10}{fmt(r['pass']):>11}{r['n']:>6}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--janus_root", default=str(RESULTS_DIR / "block3_full"))
    ap.add_argument("--uniar_root", default=str(RESULTS_DIR / "uniar_full"))
    ap.add_argument("--models", nargs="+", default=["sft", "rl"])
    ap.add_argument("--out", default=str(RESULTS_DIR / "uniar_full" / "all_qwen_summary.json"))
    args = ap.parse_args()

    summary = {}

    # ---- Janus-pro (block3_full): includes native adaboss dirs ----
    janus = summarize_dir(args.janus_root)
    summary["janus_pro"] = janus
    print_table(f"Janus-pro  ({args.janus_root})", janus)

    # ---- UniAR-SFT / RL + post-hoc AdaBOSS ----
    ADA_THRS = [-0.5, -1.0]
    ADA_BACKBONE = "boss_10_2_3_450"
    for model in args.models:
        base = os.path.join(args.uniar_root, model)
        rows = summarize_dir(base)
        extra = []
        for thr in ADA_THRS:
            r = adaboss_posthoc(base, ADA_BACKBONE, thr)
            if r:
                extra.append((f"adaboss_posthoc", r))
        summary[f"uniar_{model}"] = {"configs": rows,
                                     "adaboss_posthoc": [e[1] for e in extra]}
        print_table(f"UniAR-{model.upper()}  ({base})", rows, extra)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[save] {args.out}")


if __name__ == "__main__":
    main()
