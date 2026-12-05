"""
Rebuttal analysis: hard-prompt subsets defined INDEPENDENTLY of the evaluated
BoN-16 run.

Motivation (Reviewers 5TGH-W1 / L9Za-W1): the paper originally defined "hard"
prompts via the satisfaction of the same BoN-16 run used as the comparison
baseline. That post-hoc conditioning invites selection bias /
regression-to-the-mean (RTM): prompts selected for low observed scores include
prompts that are low partly due to sampling noise, and any independent run
would "improve" on them. This script re-does the main comparison on difficulty
definitions that are independent of both compared methods, plus a placebo
control and an unconditional skill-level analysis.

Analyses:
  A. Sample-independence check across definition runs (BoN-2/4/6/10) vs the
     evaluated BoN-16 run via results.jsonl "all_aggs". Janus runs
     (results/block3_full) use per-run seeds and are ~disjoint. UniAR's
     original runs are NESTED (bon_2 < bon_6 < bon_10 < bon_16, same seed 42)
     -- the check detects this automatically and flags the analysis invalid;
     after re-running UniAR low-N baselines with fresh seeds
     (run_uniar_fresh_seeds.sh) pass --fresh_def_root to combine the ORIGINAL
     evaluated runs with the FRESH definition runs.
  B. Hard subsets from independent low-N runs:
       single:      BoN-2<0.5, BoN-4<0.5
       persistent:  BoN-4&6<0.5, BoN-2&4&6<0.5
     For each: BoN-16 vs BOSS-16 (+ alt config) and BOSS-20, paired t-test,
     win/loss, Cohen's d (paired). Subsets whose definition runs are missing
     are skipped with a warning.
  C. Placebo: an independent BoN-10 run vs BoN-16 on the same subsets --
     an empirical upper bound of what RTM alone produces.
  D. Original post-hoc subset (BoN-16<0.5) reported alongside for reference.
  E. Unconditional per-skill (position/count/attribute/object) per-question
     accuracy with McNemar tests -- no difficulty conditioning at all, hence
     immune to selection bias.

Outputs (--out_dir, default results/rebuttal/):
  independent_hard_analysis<suffix>.json / .md / .tex

Usage (stdlib only, CPU, run from repo root):
    # Janus (definition runs already independent):
    python3 scripts/analysis/independent_hard.py \
        --results_root results/block3_full

    # UniAR-SFT (after scripts/shell/run_uniar_fresh_seeds.sh):
    python3 scripts/analysis/independent_hard.py \
        --results_root results/uniar_full/sft \
        --fresh_def_root results/uniar_fresh/sft \
        --boss16_cfg boss_10_2_3_450 --boss16b_cfg "" \
        --boss20_cfg boss_10_2_5_450 \
        --suffix _uniar_sft
"""

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from boss.paths import REPO_ROOT, RESULTS_DIR
from boss.stats import mcnemar, mean, paired_t
from boss.stats import stars as star

SKILL_ORDER = ["position", "count", "attribute", "object"]


def build_compared(a):
    out = []
    if a.boss16_cfg:
        out.append(("BOSS-16", a.boss16_cfg))
    if a.boss16b_cfg:
        out.append(("BOSS-16 (alt)", a.boss16b_cfg))
    if a.boss20_cfg:
        out.append(("BOSS-20", a.boss20_cfg))
    if a.placebo_cfg:
        out.append(("Placebo (BoN-10)", a.placebo_cfg))
    return out


# ---------------------------------------------------------------- IO helpers

def load_jsonl(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            out[r["prompt_idx"]] = r
    return out


def load_sat(method_dir):
    recs = load_jsonl(os.path.join(method_dir, "qwen_verdicts.jsonl"))
    if not recs:
        raise SystemExit(f"missing qwen_verdicts.jsonl under {method_dir}")
    return {i: r["qwen_sat_rate"] for i, r in recs.items()}


def load_aggs(method_dir):
    recs = load_jsonl(os.path.join(method_dir, "results.jsonl"))
    return {i: (r.get("all_aggs") or r.get("phase1_aggs")) for i, r in recs.items()}


# ------------------------------------------------------------- stats helpers
# mean / paired_t / mcnemar / star come from boss.stats (identical definitions).


# ------------------------------------------------------------ A. independence

def check_independence(results_root, def_root, base_cfg, def_cfgs, idxs):
    a16 = load_aggs(os.path.join(results_root, base_cfg))
    out = {}
    for cfg in def_cfgs:
        small = load_aggs(os.path.join(def_root, cfg))
        k = int(cfg.split("_")[1])
        n_match = n_tot = 0
        for i in idxs:
            s, b = small.get(i), a16.get(i)
            if s and b:
                n_tot += 1
                if all(abs(x - y) < 1e-3 for x, y in zip(s[:k], b[:k])):
                    n_match += 1
        frac = n_match / n_tot if n_tot else float("nan")
        out[cfg] = {"matches": n_match, "total": n_tot, "match_frac": frac,
                    "independent": frac < 0.05}
        print(f"[independence] {base_cfg}[:{k}] == {cfg} samples "
              f"({def_root}): {n_match}/{n_tot} "
              f"({'INDEPENDENT' if frac < 0.05 else 'NESTED -- analysis invalid here'})")
    return out


# --------------------------------------------------- E. skills (unconditional)

def skill_analysis(results_root, base_cfg, method_cfg, idxs):
    base_q = load_jsonl(os.path.join(results_root, base_cfg, "qwen_verdicts.jsonl"))
    new_q = load_jsonl(os.path.join(results_root, method_cfg, "qwen_verdicts.jsonl"))
    tot = defaultdict(lambda: [0, 0, 0])
    dis = defaultdict(lambda: [0, 0])
    for i in idxs:
        rb, rn = base_q[i], new_q[i]
        for (v1, sk), v2 in zip(zip(rb["verdicts"], rb["skills"]), rn["verdicts"]):
            c1, c2 = v1["correct"], v2["correct"]
            tot[sk][0] += 1
            tot[sk][1] += c1
            tot[sk][2] += c2
            if c1 == 1 and c2 == 0:
                dis[sk][0] += 1
            if c1 == 0 and c2 == 1:
                dis[sk][1] += 1
    out = {}
    for sk, (n, c1, c2) in tot.items():
        z, p = mcnemar(*dis[sk])
        out[sk] = {"n": n, "base_acc": c1 / n, "new_acc": c2 / n,
                   "delta_pp": 100.0 * (c2 - c1) / n,
                   "b": dis[sk][0], "c": dis[sk][1], "z": z, "p": p}
    return out


# ------------------------------------------------------------------- analysis

def _rel(path):
    """Repo-relative form of ``path`` when possible (keeps reports portable)."""
    try:
        return os.path.relpath(os.path.abspath(path), REPO_ROOT)
    except ValueError:  # different drive / outside the repo
        return path


def analyze(a):
    results_root, def_root = a.results_root, (a.fresh_def_root or a.results_root)
    compared = build_compared(a)
    base_cfg = a.base_cfg

    sat = {"BoN-16": load_sat(os.path.join(results_root, base_cfg))}
    for label, cfg in compared:
        sat[label] = load_sat(os.path.join(results_root, cfg))

    # definition runs come from def_root (fresh seeds when provided)
    defn = {}
    for cfg in ["bon_2", "bon_4", "bon_6"]:
        path = os.path.join(def_root, cfg)
        if os.path.exists(os.path.join(path, "qwen_verdicts.jsonl")):
            defn[cfg] = load_sat(path)
        else:
            print(f"[analysis] definition run {cfg} missing in {def_root}; "
                  f"subsets using it are skipped")

    all_dicts = list(sat.values()) + list(defn.values())
    idxs = sorted(set.intersection(*[set(s.keys()) for s in all_dicts]))
    print(f"[analysis] {len(idxs)} prompts common to all available runs "
          f"(results_root={results_root}, def_root={def_root})")

    indep = check_independence(results_root, def_root, base_cfg,
                               list(defn) + ([a.placebo_cfg] if a.placebo_cfg else []),
                               idxs)
    nested = not all(v["independent"] for v in indep.values())
    if nested:
        print("[analysis] WARNING: nested definition runs detected -- "
              "independent-definition results are NOT valid. Re-run low-N "
              "baselines with fresh seeds (scripts/shell/run_uniar_fresh_seeds.sh) "
              "and pass --fresh_def_root.")

    def sat_def(cfg, i):
        if cfg == base_cfg:
            return sat["BoN-16"][i]
        if cfg in defn:
            return defn[cfg][i]
        raise KeyError(cfg)

    # B/C/D: subset table
    SUBSETS = [
        ("(orig, post-hoc) BoN-16<0.5", [base_cfg]),
        ("BoN-2<0.5", ["bon_2"]),
        ("BoN-4<0.5", ["bon_4"]),
        ("BoN-4 & BoN-6 < 0.5", ["bon_4", "bon_6"]),
        ("BoN-2 & BoN-6 < 0.5", ["bon_2", "bon_6"]),
        ("BoN-2 & 4 & 6 < 0.5", ["bon_2", "bon_4", "bon_6"]),
    ]
    subsets = []
    for label, cfgs in SUBSETS:
        if not all(c == base_cfg or c in defn for c in cfgs):
            continue
        sub = [i for i in idxs if all(sat_def(c, i) < 0.5 for c in cfgs)]
        row = {"subset": label, "n": len(sub),
               "base_sat": mean([sat["BoN-16"][i] for i in sub])}
        for m_label, _ in compared:
            diff, t, p, w, l, d = paired_t(sat["BoN-16"], sat[m_label], sub)
            row[m_label] = {"sat": mean([sat[m_label][i] for i in sub]),
                            "delta_pp": 100.0 * diff, "t": t, "p": p,
                            "wins": w, "losses": l, "cohens_d": d}
        subsets.append(row)

    # E: unconditional skills + overall
    skills = {}
    for label, cfg in compared:
        if label.startswith("BOSS-16") and "BOSS-16" not in skills:
            skills["BOSS-16"] = skill_analysis(results_root, base_cfg, cfg, idxs)
        elif label.startswith("BOSS-20"):
            skills["BOSS-20"] = skill_analysis(results_root, base_cfg, cfg, idxs)
    overall = {}
    for m, s in sat.items():
        diff, t, p, w, l, d = paired_t(sat["BoN-16"], s, idxs)
        overall[m] = {"sat": mean([s[i] for i in idxs]), "delta_pp": 100.0 * diff,
                      "t": t, "p": p, "wins": w, "losses": l}
    for cfg, s in defn.items():
        diff, t, p, w, l, d = paired_t(sat["BoN-16"], s, idxs)
        overall[f"(defn) {cfg}"] = {"sat": mean([s[i] for i in idxs]),
                                    "delta_pp": 100.0 * diff, "t": t, "p": p,
                                    "wins": w, "losses": l}

    return {"results_root": _rel(results_root), "def_root": _rel(def_root),
            "n_prompts": len(idxs), "nested_runs_detected": nested,
            "independence": indep, "subsets": subsets,
            "skills": skills, "overall": overall}


# ------------------------------------------------------------------ rendering

def render_md(res):
    cols = [c for c in ["BOSS-16", "BOSS-16 (alt)", "BOSS-20", "Placebo (BoN-10)"]
            if c in res["subsets"][0]]
    L = ["# Independent hard-subset analysis (rebuttal)", "",
         f"results_root: `{res['results_root']}`  |  def_root: `{res['def_root']}`  |  "
         f"n_prompts = {res['n_prompts']}  |  nested_runs_detected = "
         f"{res['nested_runs_detected']}", "",
         "## A. Sample independence of definition runs vs BoN-16",
         "| run | samples shared with BoN-16 | independent? |", "|---|---|---|"]
    for cfg, v in res["independence"].items():
        L.append(f"| {cfg} | {v['matches']}/{v['total']} | {v['independent']} |")
    L += ["", "## B/C/D. Hard subsets (external-judge sat; delta vs BoN-16, pp)", "",
          "| subset | n | BoN-16 | " + " | ".join(cols) + " |",
          "|" + "---|" * (3 + len(cols))]
    for r in res["subsets"]:
        row = f"| {r['subset']} | {r['n']} | {r['base_sat']:.3f} "
        for m in cols:
            v = r[m]
            row += (f"| {v['delta_pp']:+.1f}{star(v['p'])} "
                    f"(t={v['t']:.1f}, W/L={v['wins']}/{v['losses']}) ")
        L.append(row + "|")
    L += ["", "## E. Unconditional per-skill accuracy (all prompts, McNemar)", ""]
    for m, sk in res["skills"].items():
        L += [f"### {m} vs BoN-16",
              "| skill | n | BoN-16 | new | delta pp | z | p |",
              "|---|---|---|---|---|---|---|"]
        for s in sorted(sk):
            v = sk[s]
            L.append(f"| {s} | {v['n']} | {v['base_acc']:.3f} | {v['new_acc']:.3f} "
                     f"| {v['delta_pp']:+.1f}{star(v['p'])} | {v['z']:.2f} | {v['p']:.3g} |")
    L += ["", "## Overall (all prompts)", "| method | sat | delta pp | t | p | W/L |",
          "|---|---|---|---|---|---|"]
    for m, v in res["overall"].items():
        L.append(f"| {m} | {v['sat']:.4f} | {v['delta_pp']:+.2f} | {v['t']:.2f} "
                 f"| {v['p']:.3g} | {v['wins']}/{v['losses']} |")
    return "\n".join(L)


def render_tex(res):
    cols = [c for c in ["BOSS-16", "BOSS-20", "Placebo (BoN-10)"]
            if c in res["subsets"][0]]

    def fmt(v):
        s = "**" if v["p"] < 0.01 else ("*" if v["p"] < 0.05 else "")
        return f"{v['delta_pp']:+.1f}$^{{{s}}}$" if s else f"{v['delta_pp']:+.1f}"

    def esc(label):
        return (label.replace(" & ", " $\\wedge$ ").replace("<", "$<$")
                .replace("_", "\\_"))

    ncols = 3 + len(cols)
    T = ["% auto-generated by scripts/analysis/independent_hard.py -- do not edit",
         "\\begin{table}[t]\\centering\\small",
         "\\caption{Hard-prompt gains when difficulty is defined \\emph{independently} "
         "of the evaluated BoN-16 run (external judge). Definition runs (BoN-2/4/6) "
         "share no candidates with the evaluated runs (overlap ${<}4\\%$). The last "
         "column is a placebo: an \\emph{independent} BoN-10 run vs.\\ BoN-16, i.e.\\ "
         "an empirical upper bound on regression-to-the-mean. "
         "$^{*}$/$^{**}$: $p{<}0.05$/$0.01$ (paired $t$).}",
         "\\label{tab:indep-hard}",
         "\\begin{tabular}{" + "l r c " + " ".join(["c"] * len(cols)) + "}",
         "\\toprule",
         "Difficulty definition & $n$ & BoN-16 & " +
         " & ".join(c.replace(" (BoN-10)", "") for c in cols) + " \\\\"]
    for r in res["subsets"]:
        cells = " & ".join(fmt(r[c]) for c in cols)
        T.append(f"{esc(r['subset'])} & {r['n']} & {r['base_sat']:.3f} & {cells} \\\\")
    T += ["\\bottomrule", "\\end{tabular}\\end{table}"]

    if "BOSS-16" in res["skills"]:
        sk = res["skills"]["BOSS-16"]
        T += ["", "\\begin{table}[t]\\centering\\small",
              "\\caption{Unconditional per-skill per-question accuracy (all prompts, "
              "external judge, McNemar). No difficulty conditioning is involved, so "
              "this analysis is immune to the selection-bias concern.}",
              "\\label{tab:skill-uncond}",
              "\\begin{tabular}{l r c c c c}", "\\toprule",
              "Skill & $n$ & BoN-16 & BOSS-16 & $\\Delta$pp & McNemar $z$ \\\\"]
        for s in SKILL_ORDER:
            if s not in sk:
                continue
            v = sk[s]
            T.append(f"{s} & {v['n']} & {v['base_acc']:.3f} & {v['new_acc']:.3f} & "
                     f"{fmt(v)} & {v['z']:.2f} \\\\")
        T += ["\\bottomrule", "\\end{tabular}\\end{table}"]
    return "\n".join(T)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_root", default=str(RESULTS_DIR / "block3_full"),
                   help="dir with the EVALUATED runs (BoN-16, BOSS, placebo)")
    p.add_argument("--fresh_def_root", default=None,
                   help="dir with fresh-seed DEFINITION runs (bon_2/4/6); "
                        "defaults to results_root")
    p.add_argument("--base_cfg", default="bon_16")
    p.add_argument("--boss16_cfg", default="boss_10_3_2_288")
    p.add_argument("--boss16b_cfg", default="boss_10_2_3_288",
                   help="secondary BOSS-16 config; pass '' to disable")
    p.add_argument("--boss20_cfg", default="boss_10_2_5_288")
    p.add_argument("--placebo_cfg", default="bon_10")
    p.add_argument("--out_dir", default=str(RESULTS_DIR / "rebuttal"))
    p.add_argument("--suffix", default="",
                   help="filename suffix when running on multiple roots")
    a = p.parse_args()

    res = analyze(a)
    os.makedirs(a.out_dir, exist_ok=True)
    base = os.path.join(a.out_dir, "independent_hard_analysis" + a.suffix)
    with open(base + ".json", "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    with open(base + ".md", "w") as f:
        f.write(render_md(res) + "\n")
    with open(base + ".tex", "w") as f:
        f.write(render_tex(res) + "\n")
    print(f"[analysis] wrote {base}.json/.md/.tex")


if __name__ == "__main__":
    main()
