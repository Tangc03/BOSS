#!/usr/bin/env python3
"""Generate Figures B, C, D for the AAAI paper.

Figure B  (difficulty amplifier): per-prompt scatter of Delta(BOSS-BoN) vs BoN-16
          baseline Qwen satisfaction, with a binned-mean line and the 0.2-0.5
          "sweet zone" highlighted.  Data: block3_full bon_16 vs boss_10_3_2_288.
Figure C  (reward hacking divergence): Janus self-verifier sat vs Qwen external
          judge sat as a function of total generations.  Data: tab:reward_hacking
          (150-prompt subset) -- BoN-2/4/6/10/16, CSVD p1k2 / p2k4, BOSS.
Figure D  (Adaptive BOSS Pareto frontier): avg generations vs pass rate for the
          adaptive threshold sweep across four Phase-2 backbones, highlighting the
          t_cut=432 backbone that Pareto-dominates always-BOSS.  Data:
          block3_full/adaptive_ablation_real.json (n=800).

Usage:
    python3 scripts/analysis/figures.py --out_dir figures
    python3 scripts/analysis/figures.py --only d \
        --adaptive_json results/block3_full/adaptive_ablation_real.json
"""
import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from boss.paths import REPO_ROOT, RESULTS_DIR

#: Overridden by --results_root / --out_dir in main().
RESULTS = RESULTS_DIR
OUT = str(REPO_ROOT / "figures")
ADAPTIVE_JSON = RESULTS_DIR / "block3_full" / "adaptive_ablation_real.json"

# ---- shared style: clean, muted, publication-quality -----------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "figure.dpi": 200,
})
C_BON = "#4C6EB1"     # slate blue
C_BOSS = "#E2725B"    # coral
C_CSVD = "#3FA7A0"    # teal
C_GAIN = "#4C6EB1"
C_LOSS = "#C44E52"


def load_sat(path):
    """Return per-prompt Qwen satisfaction rate keyed by prompt_idx."""
    out = {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            out[d["prompt_idx"]] = d["qwen_sat_rate"]
    return out


# ============================================================================
# Figure B: difficulty amplifier
# ============================================================================
def figure_b():
    bon = load_sat(os.path.join(RESULTS, "block3_full/bon_16/qwen_verdicts.jsonl"))
    boss = load_sat(os.path.join(RESULTS, "block3_full/boss_10_3_2_288/qwen_verdicts.jsonl"))
    idx = sorted(set(bon) & set(boss))
    x = np.array([bon[i] for i in idx])
    delta = np.array([boss[i] - bon[i] for i in idx])

    fig, ax = plt.subplots(figsize=(5.4, 2.7))

    # sweet-zone shading
    ax.axvspan(0.2, 0.5, color="#F4D06F", alpha=0.30, zorder=0,
               label="partial-success zone (0.2-0.5)")
    ax.axhline(0, color="0.4", lw=0.8, ls="--", zorder=1)

    # jitter x slightly for the discrete satisfaction values so points separate
    rng = np.random.default_rng(0)
    xj = x + rng.uniform(-0.012, 0.012, size=x.shape)
    colors = np.where(delta >= 0, C_GAIN, C_LOSS)
    ax.scatter(xj, delta, s=12, c=colors, alpha=0.35, edgecolors="none", zorder=2)

    # binned mean line
    bins = np.linspace(0, 1, 11)
    centers, means, ses = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (x >= lo) & (x < hi) if hi < 1.0 else (x >= lo) & (x <= hi)
        if m.sum() >= 3:
            centers.append((lo + hi) / 2)
            means.append(delta[m].mean())
            ses.append(delta[m].std(ddof=1) / np.sqrt(m.sum()))
    centers, means, ses = map(np.array, (centers, means, ses))
    ax.plot(centers, means, "-o", color="black", lw=1.6, ms=4.5,
            zorder=4, label="binned mean $\\Delta$")
    ax.fill_between(centers, means - ses, means + ses, color="black",
                    alpha=0.15, zorder=3)

    ax.set_xlabel("BoN-16 baseline satisfaction (Qwen judge)")
    ax.set_ylabel("$\\Delta$ satisfaction  (BOSS $-$ BoN-16)")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-1.05, 1.05)
    ax.legend(loc="upper right", frameon=False)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"difficulty_amplifier.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("Figure B written. n=%d prompts, sweet-zone mean Delta=%.3f"
          % (len(idx), delta[(x >= 0.2) & (x <= 0.5)].mean()))


# ============================================================================
# Figure C: reward hacking divergence (from tab:reward_hacking, 150 prompts)
# ============================================================================
def figure_c():
    # Values transcribed from Table tab:reward_hacking of the paper.  That table
    # comes from a 150-prompt subset whose intermediate runs were never released,
    # so these numbers cannot be recomputed from results/ -- they are
    # kept as constants and only plotted.  Every other figure is data-driven.
    bon_g = [2, 4, 6, 10, 16]
    bon_janus = [0.740, 0.773, 0.788, 0.827, 0.848]
    bon_qwen = [0.605, 0.634, 0.646, 0.665, 0.696]
    # CSVD points (shared-prefix tree search)
    csvd = {
        "CSVD P=1,K=2": (7.5, 0.814, 0.652),
        "CSVD P=2,K=4": (25.0, 0.861, 0.687),
    }
    boss = (16, 0.858, 0.692)

    fig, ax = plt.subplots(figsize=(5.4, 2.7))

    ax.plot(bon_g, bon_janus, "-o", color=C_BON, lw=1.8, ms=5,
            label="BoN: Janus self-verifier")
    ax.plot(bon_g, bon_qwen, "--o", color=C_BON, lw=1.8, ms=5, mfc="white",
            label="BoN: Qwen external judge")

    # CSVD highlighted
    for i, (name, (g, j, q)) in enumerate(csvd.items()):
        ax.scatter([g], [j], marker="^", s=90, color=C_CSVD,
                   edgecolor="black", lw=0.8, zorder=5,
                   label="CSVD: Janus self-verifier" if i == 0 else None)
        ax.scatter([g], [q], marker="v", s=90, facecolor="white",
                   edgecolor=C_CSVD, lw=1.4, zorder=5,
                   label="CSVD: Qwen external judge" if i == 0 else None)
        # divergence gap line
        ax.plot([g, g], [q, j], color=C_CSVD, lw=1.0, ls=":", zorder=4)

    # annotate the ranking reversal on the highest-compute CSVD point
    g, j, q = csvd["CSVD P=2,K=4"]
    ax.annotate("reward hacking:\nJanus $\\uparrow$ but Qwen $\\downarrow$\nvs BoN-16",
                xy=(g, (j + q) / 2), xytext=(15.0, 0.79),
                fontsize=8, color=C_CSVD, ha="left",
                arrowprops=dict(arrowstyle="->", color=C_CSVD, lw=1.0))

    # reference guide: BoN-16 Qwen level
    ax.axhline(bon_qwen[-1], color="0.6", lw=0.7, ls="--", zorder=0)
    ax.text(2.2, bon_qwen[-1] + 0.004, "BoN-16 Qwen level", fontsize=7.5, color="0.4")

    ax.set_xlabel("Total generations (search intensity)")
    ax.set_ylabel("Satisfaction rate")
    ax.set_xlim(0, 27)
    ax.set_ylim(0.58, 0.88)
    ax.legend(loc="lower right", frameon=False, ncol=1)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"reward_hacking_curve.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("Figure C written.")


# ============================================================================
# Figure D: Adaptive BOSS Pareto frontier (n=800)
# ============================================================================
def figure_d():
    with open(ADAPTIVE_JSON) as f:
        d = json.load(f)
    cfg = d["configs"]
    baselines = d["baselines"]

    backbones = [
        ("boss_10_2_3_288", "BOSS-16 ($K2M3, t{=}288$)", C_BON, "o"),
        ("boss_10_3_2_288", "BOSS-16 ($K3M2, t{=}288$)", "#8172B3", "s"),
        ("boss_10_2_5_288", "BOSS-20 ($K2M5, t{=}288$)", C_CSVD, "D"),
        ("boss_10_2_3_432", "BOSS-16 ($K2M3, t{=}432$)", C_BOSS, "^"),
    ]

    fig, ax = plt.subplots(figsize=(5.4, 2.6))

    for key, label, color, marker in backbones:
        c = cfg[key]
        ts = c["thresholds"]
        gens = [t["gens"] for t in ts]
        passr = [t["pass"] for t in ts]
        highlight = key == "boss_10_2_3_432"
        ax.plot(gens, passr, "-", color=color, lw=2.0 if highlight else 1.2,
                alpha=1.0 if highlight else 0.55, zorder=4 if highlight else 2)
        ax.scatter(gens, passr, s=14, color=color, alpha=0.6, zorder=3,
                   edgecolors="none")
        # always-BOSS operating point (star at max gens)
        ax.scatter([c["always"]["gens"]], [c["always"]["pass"]], marker="*",
                   s=170, color=color, edgecolor="black", lw=0.8, zorder=6,
                   label=f"{label}: always")

    # BoN baselines
    ax.scatter([16], [baselines["bon_16"]], marker="X", s=90, color="0.25",
               zorder=6, label="BoN-16")
    ax.scatter([10], [baselines["bon_10"]], marker="X", s=70, color="0.55",
               zorder=6, label="BoN-10")

    # highlight the Pareto win: t=432 adaptive beats always-BOSS at lower gens
    c432 = cfg["boss_10_2_3_432"]
    always = c432["always"]
    # find the tau=-0.05 point (pct 75)
    win = next(t for t in c432["thresholds"] if t["pct"] == 75)
    ax.annotate("Adaptive ($t{=}432$)\nPareto-dominates:\nhigher pass, fewer gens",
                xy=(win["gens"], win["pass"]),
                xytext=(16.5, 0.158), fontsize=8, color=C_BOSS, ha="left",
                arrowprops=dict(arrowstyle="->", color=C_BOSS, lw=1.0))
    ax.annotate("", xy=(win["gens"], win["pass"]),
                xytext=(always["gens"], always["pass"]),
                arrowprops=dict(arrowstyle="->", color=C_BOSS, lw=1.3, ls="--"))

    ax.set_xlabel("Average generations (compute)")
    ax.set_ylabel("Pass rate (all-VQA correct, Qwen judge)")
    ax.set_xlim(9, 21)
    ax.set_ylim(0.144, 0.187)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9,
              edgecolor="none", fontsize=7.6)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"adaptive_pareto.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("Figure D written.")


def main():
    global RESULTS, OUT, ADAPTIVE_JSON
    ap = argparse.ArgumentParser(description="Render Figures B, C, D of the paper.")
    ap.add_argument("--results_root", default=str(RESULTS_DIR),
                    help="directory holding block3_full/")
    ap.add_argument("--out_dir", default=str(REPO_ROOT / "figures"))
    ap.add_argument("--adaptive_json", default=None,
                    help="default: <results_root>/block3_full/adaptive_ablation_real.json "
                         "(produced by scripts/analysis/adaptive_ablation_grid.py "
                         "--bon10_source real --bon6_source reconstruct)")
    ap.add_argument("--only", default="bcd", help="subset of {b,c,d} to render")
    args = ap.parse_args()

    RESULTS = args.results_root
    OUT = args.out_dir
    ADAPTIVE_JSON = args.adaptive_json or os.path.join(
        args.results_root, "block3_full", "adaptive_ablation_real.json")
    os.makedirs(OUT, exist_ok=True)

    if "b" in args.only:
        figure_b()
    if "c" in args.only:
        figure_c()
    if "d" in args.only:
        figure_d()
    print("All figures saved to", OUT)


if __name__ == "__main__":
    main()
