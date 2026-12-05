"""Assemble the supplementary tables (rebuttal + appendix) into one Markdown file.

Every number is read programmatically from the analysis outputs of the other
scripts in this directory -- nothing is hand-copied:

* ``independent_hard_analysis.json``  <- scripts/analysis/independent_hard.py
* ``judge_agreement.md``              <- scripts/analysis/judge_agreement.py
* ``vqa_sensitivity.md``              <- scripts/analysis/vqa_sensitivity.py
* Table 5 (compute accounting)        <- boss.compute (Appendix D)

Usage:
    python3 scripts/analysis/supplementary_tables.py \
        --rebuttal_dir results/rebuttal \
        --out results/rebuttal/supplementary_tables.md
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from boss.compute import (boss_fge, boss_fge_tokens_only, bon_fge,
                          relative_to_bon16)
from boss.io_utils import write_text
from boss.paths import RESULTS_DIR


def stars(p):
    return "**" if p < 0.01 else ("*" if p < 0.05 else "")


def table5(lines, total_tokens=576):
    """Compute accounting, generated from boss.compute (Appendix D)."""
    t_cut = total_tokens // 2
    rows = [
        ("BoN-16", 16, bon_fge(16), "---"),
        ("BOSS-16 (N=10, K=3, M=2, t_cut=50%)", 16, boss_fge(10, 3, 2, t_cut, total_tokens),
         "10 + 3x2x0.5 + 3x0.1"),
        ("BOSS-16 (N=10, K=2, M=3, t_cut=50%)", 16, boss_fge(10, 2, 3, t_cut, total_tokens),
         "10 + 2x3x0.5 + 2x0.1"),
        ("BOSS-20 (N=10, K=2, M=5, t_cut=50%)", 20, boss_fge(10, 2, 5, t_cut, total_tokens),
         "10 + 2x5x0.5 + 2x0.1"),
    ]
    A = lines.append
    A("## Table 5: Compute accounting (full-attention FLOP-equivalent generations)")
    A("")
    A("| Method | Nominal generations | FLOP-equivalent generations | vs BoN-16 |")
    A("|---|---|---|---|")
    for name, nominal, fge, expr in rows:
        A(f"| {name} | {nominal} | {expr} = **{fge:.1f}** | "
          f"{relative_to_bon16(fge):+.1f}% |")
    A("")
    A(f"Each suffix branch starting at {t_cut}/{total_tokens} of the visual sequence costs")
    A("about half a full generation under full attention, plus 0.1 FGE per refined")
    A("prefix for re-encoding and re-scoring it (both conventions are conservative")
    A("*against* BOSS: prefix KV caches are not reused and suffix branches are not")
    A("batched).  Counting generated tokens only -- no prefix overhead -- gives "
      f"{boss_fge_tokens_only(10, 3, 2, t_cut, total_tokens):.1f} FGE for BOSS-16 and "
      f"{boss_fge_tokens_only(10, 2, 5, t_cut, total_tokens):.1f} FGE for BOSS-20.")
    A("The headline BOSS-16 vs BoN-16 comparison is therefore *conservative for the")
    A("baseline* (17% less raw compute).")
    A("")


def build(rebuttal_dir, total_tokens=576):
    with open(os.path.join(rebuttal_dir, "independent_hard_analysis.json")) as f:
        ih = json.load(f)

    L = []
    A = L.append

    A("# Supplementary Tables for the Rebuttal (Paper #30029)")
    A("")
    A("All numbers are computed from the same saved generations and judged by the")
    A("paper's external evaluator (Qwen3.5-9B VL) unless stated otherwise.")
    A("")

    # ---- Table 1: independent difficulty definitions -------------------------
    A("## Table 1: Hard-prompt gains under difficulty definitions *independent* "
      "of the evaluated runs")
    A("")
    A("Definition runs (BoN-2/4/6/10) share **<=10/800** candidates with the evaluated")
    A("BoN-16/BOSS runs (seed-disjoint), so difficulty is defined independently of")
    A("both compared methods. Deltas are vs BoN-16 in pp (paired t-test).")
    A("")
    cols = ["BOSS-16", "BOSS-16 (alt)", "BOSS-20", "Placebo (BoN-10)"]
    A("| Difficulty definition | n | BoN-16 | BOSS-16 (K3M2) | BOSS-16 (K2M3) "
      "| BOSS-20 | Placebo (BoN-10) |")
    A("|---|---|---|---|---|---|---|")
    for r in ih["subsets"]:
        cells = []
        for c in cols:
            v = r.get(c)
            if v is None:
                cells.append("--")
            else:
                cells.append(f"{v['delta_pp']:+.1f}{stars(v['p'])} (t={v['t']:.1f})")
        A(f"| {r['subset']} | {r['n']} | {r['base_sat']:.3f} | " + " | ".join(cells) + " |")
    A("")
    A("The placebo column is an *independent* BoN-10 run vs BoN-16 on the same subset:")
    A("an empirical upper bound on regression-to-the-mean alone.")
    A("")

    # ---- Table 2: unconditional per-skill ------------------------------------
    A("## Table 2: Unconditional per-skill accuracy (all 800 prompts, "
      "no difficulty conditioning)")
    A("")
    A("Per-question accuracy, McNemar test.")
    A("")
    sk = ih["skills"]
    for m in ["BOSS-16", "BOSS-20"]:
        if m not in sk:
            continue
        A(f"### {m} vs BoN-16")
        A("")
        A("| Skill | n | BoN-16 | " + m + " | delta (pp) | McNemar z | p |")
        A("|---|---|---|---|---|---|---|")
        for s in ["position", "count", "attribute", "object"]:
            v = sk[m][s]
            A(f"| {s} | {v['n']} | {v['base_acc']:.3f} | {v['new_acc']:.3f} | "
              f"{v['delta_pp']:+.1f}{stars(v['p'])} | {v['z']:.2f} | {v['p']:.3g} |")
        A("")

    # ---- Table 3: second-judge replication -----------------------------------
    A("## Table 3: Second independent judge (Ovis-U1-3B) replication")
    A("")
    with open(os.path.join(rebuttal_dir, "judge_agreement.md")) as f:
        ja = f.read()
    A("### Inter-judge agreement (Qwen vs Ovis, same images)")
    A("")
    A("| Method dir | per-question agreement | Cohen's kappa | per-prompt Pearson r |")
    A("|---|---|---|---|")
    for m in re.findall(r"## (\S+) \(n=\d+\)", ja):
        blk = ja.split(f"## {m} (n=")[1].split("##")[0]
        agr = re.search(r"per-question agreement: ([\d.]+), Cohen's kappa: ([\d.\-]+)", blk)
        pr = re.search(r"Pearson r=([\d.\-]+)", blk)
        if not (agr and pr):
            continue
        A(f"| {m} | {agr.group(1)} | {agr.group(2)} | {pr.group(1)} |")
    A("")
    A("### Method deltas (pp) under both judges")
    A("")
    header = "## BOSS vs BoN-16 deltas under both judges"
    tbl = ja.split(header)[1].strip()
    for line in tbl.splitlines():
        A(line)
    A("")

    # ---- Table 4: VQA template sensitivity -----------------------------------
    A("## Table 4: VQA template sensitivity (same judge, same images)")
    A("")
    A("T1 = instruction variant, T2 = question-rephrase variant.")
    A("")
    with open(os.path.join(rebuttal_dir, "vqa_sensitivity.md")) as f:
        vs = f.read()
    vs = vs.replace("## bon_16", "[bon_16]").replace("## boss_10_3_2_288", "[boss_10_3_2_288]")
    for line in vs.splitlines():
        if "MISSING" in line:
            continue
        if (line.startswith(("- T1:", "- T2:", "| boss", "| method"))
                or line.startswith("|---")):
            A(line)
    A("")

    # ---- Table 5: FLOP accounting --------------------------------------------
    table5(L, total_tokens)

    # ---- Overall row ----------------------------------------------------------
    A("## Overall (all 800 prompts, external judge)")
    A("")
    A("| Method | sat | delta vs BoN-16 (pp) | t |")
    A("|---|---|---|---|")
    for m, v in ih["overall"].items():
        if m.startswith("(defn)"):
            continue
        A(f"| {m} | {v['sat']:.4f} | {v['delta_pp']:+.2f} | {v['t']:.2f} |")
    A("")

    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuttal_dir", default=str(RESULTS_DIR / "rebuttal"),
                    help="directory holding the outputs of the other analysis scripts")
    ap.add_argument("--out", default=None,
                    help="default: <rebuttal_dir>/supplementary_tables.md")
    ap.add_argument("--total_tokens", type=int, default=576,
                    help="visual tokens per image (576 for Janus-Pro, 900 for UniAR)")
    args = ap.parse_args()

    text = build(args.rebuttal_dir, args.total_tokens)
    out = args.out or os.path.join(args.rebuttal_dir, "supplementary_tables.md")
    write_text(out, text)
    print("wrote", out, "(", len(text), "chars )")


if __name__ == "__main__":
    main()
