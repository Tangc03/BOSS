"""
Inter-judge agreement analysis for the rebuttal (Reviewer 5TGH-W2).

Compares the original Qwen3.5-9B verdicts (qwen_verdicts.jsonl) with a second
independent judge's verdicts (e.g. ovis_verdicts.jsonl produced by
experiments/second_judge.py) over the SAME saved images, and checks whether
the paper's key findings survive under the second judge:

  1. Per-question raw agreement + Cohen's kappa (pooled and per skill).
  2. Per-prompt satisfaction-rate Pearson & Spearman correlation.
  3. Method-level consistency: mean sat of every method under both judges;
     BOSS-vs-BoN16 deltas under both judges on (a) all prompts and (b) the
     independent hard subsets (definition taken from
     independent_hard_analysis.json, i.e. from low-N runs judged by judge A --
     the subsets are FIXED prompt sets, so reusing them for judge B does not
     condition on judge B's evaluation of the compared methods).

Usage (stdlib only, CPU, run from repo root):
    python3 scripts/analysis/judge_agreement.py \
        --results_root results/block3_full \
        --methods bon_16 boss_10_3_2_288 boss_10_2_5_288 bon_10 \
        --judge_a qwen_verdicts.jsonl --judge_b ovis_verdicts.jsonl \
        --subsets_json results/rebuttal/independent_hard_analysis.json \
        --out results/rebuttal/judge_agreement.md
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from boss.paths import RESULTS_DIR
from boss.stats import cohens_kappa, paired_stats, pearson, spearman


# ---------------------------------------------------------------- IO helpers

def load_jsonl(path):
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[r["prompt_idx"]] = r
    return out


def sat_key(rec):
    for k in ("qwen_sat_rate", "judge_sat_rate"):
        if k in rec:
            return rec[k]
    raise KeyError("no satisfaction key found")


# ------------------------------------------------------------- stats helpers
# pearson / spearman / cohens_kappa / paired_stats come from boss.stats.


# ------------------------------------------------------------------- analysis

def per_question_stats(a_recs, b_recs, idxs):
    pooled_a, pooled_b = [], []
    per_skill = {}
    for i in idxs:
        ra, rb = a_recs[i], b_recs[i]
        for (va, sk), vb in zip(zip(ra["verdicts"], ra["skills"]), rb["verdicts"]):
            ca, cb = va["correct"], vb["correct"]
            pooled_a.append(ca)
            pooled_b.append(cb)
            per_skill.setdefault(sk, ([], []))
            per_skill[sk][0].append(ca)
            per_skill[sk][1].append(cb)
    out = {"pooled": {
        "n": len(pooled_a),
        "agreement": sum(1 for a, b in zip(pooled_a, pooled_b) if a == b) / len(pooled_a),
        "kappa": cohens_kappa(pooled_a, pooled_b),
    }, "per_skill": {}}
    for sk, (la, lb) in per_skill.items():
        out["per_skill"][sk] = {
            "n": len(la),
            "agreement": sum(1 for a, b in zip(la, lb) if a == b) / len(la),
            "kappa": cohens_kappa(la, lb),
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_root", default=str(RESULTS_DIR / "block3_full"))
    p.add_argument("--methods", nargs="+",
                   default=["bon_16", "boss_10_3_2_288", "boss_10_2_5_288", "bon_10"])
    p.add_argument("--judge_a", default="qwen_verdicts.jsonl")
    p.add_argument("--judge_b", default="ovis_verdicts.jsonl")
    p.add_argument("--subsets_json",
                   default=str(RESULTS_DIR / "rebuttal" / "independent_hard_analysis.json"))
    p.add_argument("--out", default=str(RESULTS_DIR / "rebuttal" / "judge_agreement.md"))
    args = p.parse_args()

    # hard subsets (prompt index lists) from the independent analysis
    subsets = {}
    if os.path.exists(args.subsets_json):
        with open(args.subsets_json) as f:
            prev = json.load(f)
        # rebuild index lists the same way the analysis script did
        satA = {m: load_jsonl(os.path.join(args.results_root, m, args.judge_a))
                for m in ["bon_2", "bon_4", "bon_6", "bon_16"] + args.methods}
        common = sorted(set.intersection(*[set(v.keys()) for v in satA.values()]))

        def sat(m, i):
            return satA[m][i]["qwen_sat_rate"]

        subsets["BoN-4 & BoN-6 < 0.5"] = [
            i for i in common if sat("bon_4", i) < 0.5 and sat("bon_6", i) < 0.5]
        subsets["BoN-2 & 4 & 6 < 0.5"] = [
            i for i in common if sat("bon_2", i) < 0.5 and sat("bon_4", i) < 0.5
            and sat("bon_6", i) < 0.5]
        print(f"[agreement] loaded fixed subsets: "
              + ", ".join(f"{k}(n={len(v)})" for k, v in subsets.items()))
    else:
        print("[agreement] WARNING: subsets_json not found; only overall deltas computed.")

    L = ["# Inter-judge agreement (rebuttal)", "",
         f"judge A = `{args.judge_a}`  |  judge B = `{args.judge_b}`", ""]

    # 1/2: per-question + per-prompt agreement, per method dir
    method_stats = {}
    for m in args.methods:
        ra = load_jsonl(os.path.join(args.results_root, m, args.judge_a))
        rb = load_jsonl(os.path.join(args.results_root, m, args.judge_b))
        idxs = sorted(set(ra) & set(rb))
        if not idxs:
            print(f"[agreement] {m}: judge B file missing/empty -- skipping "
                  "(run second_judge.py first)")
            continue
        qs = per_question_stats(ra, rb, idxs)
        sat_a = [sat_key(ra[i]) for i in idxs]
        sat_b = [sat_key(rb[i]) for i in idxs]
        method_stats[m] = {
            "n_prompts": len(idxs), "per_question": qs,
            "pearson": pearson(sat_a, sat_b), "spearman": spearman(sat_a, sat_b),
            "mean_sat_a": sum(sat_a) / len(sat_a), "mean_sat_b": sum(sat_b) / len(sat_b),
            "ra": ra, "rb": rb, "idxs": idxs,
        }
        L += [f"## {m} (n={len(idxs)})",
              f"- per-question agreement: {qs['pooled']['agreement']:.3f}, "
              f"Cohen's kappa: {qs['pooled']['kappa']:.3f} "
              f"({qs['pooled']['n']} questions)",
              f"- per-prompt sat correlation: Pearson r={method_stats[m]['pearson']:.3f}, "
              f"Spearman rho={method_stats[m]['spearman']:.3f}",
              f"- mean sat: A={method_stats[m]['mean_sat_a']:.4f} "
              f"B={method_stats[m]['mean_sat_b']:.4f}", ""]
        for sk, v in sorted(qs["per_skill"].items()):
            L.append(f"  - {sk}: agreement={v['agreement']:.3f}, kappa={v['kappa']:.3f} (n={v['n']})")
        L.append("")

    # 3: cross-judge method deltas
    if "bon_16" in method_stats:
        base = method_stats["bon_16"]
        L += ["## BOSS vs BoN-16 deltas under both judges", "",
              "| method | set | judge A delta (pp) | judge B delta (pp) |",
              "|---|---|---|---|"]
        for m, st in method_stats.items():
            if m == "bon_16":
                continue
            sets = {"all": st["idxs"]}
            for name, idxs in subsets.items():
                sets[name] = [i for i in idxs if i in st["ra"] and i in base["ra"]]
            for sname, idxs in sets.items():
                da = [sat_key(st["ra"][i]) - sat_key(base["ra"][i]) for i in idxs]
                db = [sat_key(st["rb"][i]) - sat_key(base["rb"][i]) for i in idxs]
                ma, ta = paired_stats(da)
                mb, tb = paired_stats(db)
                L.append(f"| {m} | {sname} (n={len(idxs)}) "
                         f"| {100*ma:+.1f} (t={ta:.1f}) | {100*mb:+.1f} (t={tb:.1f}) |")
        L.append("")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(L) + "\n")
    with open(args.out.replace(".md", ".json"), "w") as f:
        json.dump({m: {k: v for k, v in st.items() if k not in ("ra", "rb", "idxs")}
                   for m, st in method_stats.items()}, f, indent=2)
    print(f"[agreement] wrote {args.out} (+.json)")


if __name__ == "__main__":
    main()
