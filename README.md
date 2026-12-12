<div align="center">

<img src="assets/banner.svg" alt="BOSS — Best-of-N with Suffix Search" width="100%">

# When Does Test-Time Compute Help? <br> Diversity-Preserving Search for Compositional Image Generation

**Chao Tang** · Peking University · **AAAI 2027**

[![AAAI 2027](https://img.shields.io/badge/AAAI-2027-17a398?style=flat-square&labelColor=101c30)](https://github.com/Tangc03/BOSS)
[![License: MIT](https://img.shields.io/badge/License-MIT-e3a92c?style=flat-square&labelColor=101c30)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-5b7ba6?style=flat-square&labelColor=101c30&logo=python&logoColor=white)](requirements.txt)
[![Code only](https://img.shields.io/badge/Release-code%20%2B%20benchmark-e4573d?style=flat-square&labelColor=101c30)](#11-reproducibility-notes-and-limitations)
[![GitHub stars](https://img.shields.io/github/stars/Tangc03/BOSS?style=flat-square&labelColor=101c30&color=7a6ff0)](https://github.com/Tangc03/BOSS/stargazers)

[**Project Page**](https://tangc03.github.io/BOSS.github.io/) ·
[**Camera-Ready Paper**](paper/aaai2027_camera_ready.pdf) ·
[**Extended Version**](paper/paper.pdf) ·
[**Citation**](#12-citation)

<img src="assets/highlights.svg" alt="Highlights: 17% less compute, +8.0 pp on hard prompts, two pitfalls avoided, three models" width="100%">

</div>

---

**BOSS** is a test-time scaling strategy for autoregressive *unified generate-and-verify*
models (Janus-Pro, UniAR). Phase 1 stays fully independent — `N` samples, no shared
prefix — and Phase 2 spends its budget only on the `K` **distinct** prefixes the model's
own verifier likes best, continuing each from a truncation point `t_cut` instead of
regenerating a whole image. The result keeps Best-of-N's diversity, avoids the reward
hacking of shared-prefix tree search, and costs **less** than the Best-of-N baseline it
is compared against (**13.3 vs 16.0** full-generation equivalents for BOSS-16 vs BoN-16).

<div align="center">
<img src="assets/method.png" alt="BoN vs CSVD vs BOSS: independent sampling, collapsed tree search, and two-phase suffix refinement" width="92%">
<br>
<sub><b>Three test-time search strategies.</b> BoN draws N independent samples (diverse, but every candidate must satisfy all constraints in one roll). CSVD grows one verifier-steered tree: a flawed early layout is inherited by every branch (diversity collapse) and the self-verifier steers token-by-token (reward hacking). BOSS keeps Phase-1 independence, then refines the suffixes of the top-K <i>distinct</i> prefixes — K independent basins, verifier used only to select, never to steer.</sub>
</div>

## Contents

1. [Why naive scaling fails](#1-why-naive-scaling-fails)
2. [The BOSS algorithm](#2-the-boss-algorithm)
3. [Results](#3-results)
4. [Adaptive BOSS](#4-adaptive-boss)
5. [Repository layout](#5-repository-layout)
6. [Installation](#6-installation)
7. [Quickstart](#7-quickstart)
8. [Methods and configurations](#8-methods-and-configurations)
9. [Paper artefact → script](#9-paper-artefact--script)
10. [Compute accounting](#10-compute-accounting-appendix-d)
11. [Reproducibility notes and limitations](#11-reproducibility-notes-and-limitations)
12. [Citation](#12-citation) · [License](#13-license)

---

## 1. Why naive scaling fails

Scaling test-time compute works beautifully for language models: sample, verify, keep
the best. Unified vision-language models make the same recipe tempting for images —
Janus-Pro can *pose its own VQA questions* about its own generations. On GenEval 2 we
find two failure modes that block it on hard compositional prompts:

| Pitfall | What happens | Evidence |
|---|---|---|
| **Reward hacking** | Tree search (CSVD) raises the *self-verifier* score while an independent judge's score **falls** — a ranking reversal | CSVD P=2,K=4: Janus 0.861 (best of all methods) but Qwen 0.687 < BoN-16's 0.696; Qwen/Janus improvement ratio **−0.69** |
| **Diversity collapse** | Shared-prefix search packs all candidates into one basin of image space; a flawed early layout is inherited by every leaf | BoN's hard-prompt curve is an inverted-U (peaks at N≈6): more candidates only give the verifier more chances to overselect |

<div align="center">
<img src="assets/reward_hacking_curve.png" alt="Reward hacking curve: BoN self-verifier and judge rise together; CSVD breaks the coupling" width="70%">
<br>
<sub><b>Reward hacking under increasing search intensity</b> (150-prompt subset). BoN's self-verifier (solid) and external judge (dashed) rise together; CSVD (triangles) breaks the coupling — highest Janus score, yet Qwen below BoN-16. Dotted bars mark the verifier/judge gap.</sub>
</div>

<div align="center">
<img src="assets/diversity_collapse.png" alt="Diversity collapse: one shared root versus K independent basins" width="70%">
<br>
<sub><b>Diversity collapse.</b> Left: shared-prefix search grows every candidate from one early token sequence. Right: independent generation spreads candidates across separate basins, giving suffix search genuinely different starting points.</sub>
</div>

## 2. The BOSS algorithm

Two phases, four parameters (`N`, `K`, `M`, `t_cut`), one rule: **the verifier selects,
it never steers.**

```text
Phase 1 — diverse independent sampling
  for j = 1..N:      x_j ~ p(· | prompt)          # full T-token generation, no shared prefix
                     s_j = self-verify(x_j, {q_i})
  x* = argmax_j s_j

Phase 2 — targeted suffix refinement
  K  = top-K indices by s_j                      # K DISTINCT prefixes, not tree siblings
  for k in K:      p_k = x_k[1 : t_cut]          # prefix carries the global layout
    for m = 1..M:  x_km ~ p(· | prompt, p_k)     # regenerate only the suffix (T - t_cut tokens)
                   if s_km > s*:  x* = x_km
  return x*
```

* **Avoiding diversity collapse** — the top-`K` prefixes come from *different* Phase-1
  samples: `K` independent basins instead of one collapsed root.
* **Limiting reward hacking** — the self-verifier influences exactly two decisions
  (final selection, prefix selection). It never guides token-by-token generation.
* **Compute** — `N + K·M` generations, but a suffix branch generates only `T − t_cut`
  tokens: BOSS-16 `(N,K,M) = (10,3,2)` costs **13.3 FGE vs BoN-16's 16.0** (−17%).

**Self-verification score (Eq. 1).** A candidate's satisfaction rate is the fraction of
atomic VQA questions whose satisfaction probability exceeds 0.5. The log-confidence
aggregate (`agg_score`) is used *only* for internal decisions — ranking candidates,
choosing top-K prefixes, Adaptive routing — and is never reported as a quality metric.

## 3. Results

GenEval 2 (800 compositional prompts, 6–10 atomic VQA questions each), external
**Qwen-3.5-9B VL** judge. Janus-Pro difficulty is defined **independently** of both
compared methods (hard = satisfaction < 0.5 under *disjoint* BoN-4 and BoN-6 runs,
n = 58); the placebo row bounds regression to the mean. UniAR rows use the post-hoc
definition (own BoN-16 < 0.5) because all UniAR runs share a sampler seed.

| Model | Method | Gens | FGE | Overall | Hard | Δ Hard (pp) | t / W-L |
|---|---|---:|---:|---:|---:|---:|---|
| **Janus-Pro 7B** | BoN-16 + rerank | 16 | 16.0 | 0.722 | 0.410 | — | — |
| | BOSS-16 (K3M2) | 16 | **13.3** | 0.723 | 0.457 | +4.7 | 1.7 / 28-17 |
| | BOSS-16 (K2M3) | 16 | **13.2** | 0.724 | 0.468 | +5.8 | 2.4 / 27-15 |
| | **BOSS-20 (K2M5)** | 20 | **15.2** | 0.729 | **0.490** | **+8.0** | **3.4 / 29-10** |
| | *placebo:* BoN-10 | 10 | 10.0 | 0.704 | 0.455 | +4.5 (n.s.) | 1.8 / 24-16 |
| **UniAR-SFT** | BoN-16 + rerank | 16 | 16.0 | 0.704 | 0.367 | — | — |
| | BOSS-16 (K2M3) | 16 | 13.2 | 0.699 | 0.455 | +8.8 | 54-9 (p=1.8e-9) |
| | BOSS-20 | 20 | 15.2 | 0.707 | 0.471 | +10.4 | 59-11 |
| **UniAR-RL** | BoN-16 + rerank | 16 | 16.0 | 0.740 | 0.380 | — | — |
| | BOSS-16 (K2M3) | 16 | 13.2 | 0.741 | 0.468 | +8.8 | 27-3 (p=6.2e-6) |
| | BOSS-20 | 20 | 15.2 | 0.744 | 0.478 | +9.8 | 29-6 |

Overall satisfaction stays within ±0.5 pp of BoN-16 for **every** model while hard
prompts improve at lower generation cost. The gain replicates under a second,
independently developed judge (Ovis-U1-3B: +7.7 pp, t = 3.5).

<details>
<summary><b>Where does BOSS help? Per-skill breakdown (Qwen judge, McNemar ** p&lt;0.01)</b></summary>

| Skill | Stratum | n | BoN | BOSS | Δ |
|---|---|---:|---:|---:|---:|
| Position | All | 554 | .565 | .626 | +.061** |
| | Mid | 192 | .318 | .526 | +.208** |
| | Hard | 43 | .070 | .395 | **+.326** |
| Count | All | 2025 | .588 | .579 | −.009 |
| | Mid | 697 | .410 | .475 | +.065** |
| | Hard | 156 | .128 | .256 | +.128** |
| Attribute | All | 1151 | .684 | .686 | +.003 |
| | Mid | 391 | .545 | .558 | +.013 |
| | Hard | 91 | .242 | .407 | +.165** |
| Object | All | 2025 | .897 | .898 | +.001 |
| | Mid | 697 | .835 | .852 | +.017 |
| | Hard | 156 | .583 | .712 | +.128** |

Spatial relations are *sequential dependencies* in AR generation: object B is placed
relative to object A, generated first. BoN must re-draw the whole layout every sample;
BOSS preserves a prefix with A placed and re-rolls the suffix to reposition B.

</details>

<div align="center">
<img src="assets/qualitative_results.png" alt="Qualitative comparison: BoN-16, CSVD and BOSS-16 on three hard prompts" width="72%">
<br>
<sub><b>Qualitative comparison on three hard prompts</b> (rows A–C): images selected by BoN-16, CSVD (P=1,K=4) and BOSS-16 (gold), with the Qwen judge's correct-answer count. C: only BOSS renders the bagel at all (3/6, 3/6, 5/6). B: BOSS resolves the nested ordering BoN and CSVD stack vertically (6/10, 6/10, 9/10). A: checkered coats and a single green giraffe (4/6, 3/6, 6/6). Examples from UniAR-RL (B, A) and UniAR-SFT (C).</sub>
</div>

## 4. Adaptive BOSS

Phase 2 is wasted on prompts the model already handles well. **Adaptive BOSS** skips it
whenever the best Phase-1 self-verifier score exceeds a threshold τ — a routing signal
that is already available for free after Phase 1.

* τ = −0.05 (≈95% confidence) routes **25%** of GenEval 2 prompts to early exit; τ = −1.0 routes **42%**.
* BOSS-20 at τ = −0.05 matches always-BOSS-20's mean correct rate (0.729) at 17.5 generations (**12.5% saving**); BOSS-16 (t=288) recovers 97% of always-BOSS pass rate at 9% lower compute (13.9 FGE, 13% below BoN-16).
* For the deeper-prefix backbone (t_cut = 432) Adaptive **Pareto-dominates** always-BOSS: **+0.75 pp** pass rate at **9% less compute** (14.5 vs 16.0 gens). Skipping Phase 2 removes localized reward hacking on prompts Phase 1 already solves.

<div align="center">
<img src="assets/adaptive_pareto.png" alt="Adaptive BOSS compute-quality frontier; deeper-prefix backbone Pareto-dominates always-BOSS" width="70%">
<br>
<sub><b>Compute–quality frontier</b> (n=800). Each curve sweeps τ for one Phase-2 backbone; stars = always-BOSS, × = BoN baselines. The coral deeper-prefix frontier lies above and to the left of always-BOSS — a strict Pareto win. Three configurations were validated by real end-to-end runs (within 0.1 pp / 0.03 gens of post-hoc predictions).</sub>
</div>

<details>
<summary><b>Difficulty amplifier: BOSS helps wherever BoN stagnates</b></summary>

<img src="assets/difficulty_amplifier.png" alt="BOSS improvement as a function of the BoN baseline score" width="70%">

BOSS improvement is almost entirely a function of the BoN baseline score: large gains
in the partial-success zone (BoN 0.2–0.5), slight degradation on easy prompts (>0.7).
Atom count alone does not predict where BOSS helps; the independently defined hard
subset is spread across all atom-count tiers. Because the x-axis is the same run that
defines the strata, part of the relationship is regression to the mean — the
independent-definition analysis (Appendix A) separates the two and recovers a smaller
but significant effect in the same direction.

</details>

## 5. Repository layout

```
BOSS/
├── boss/                      library (no hard-coded paths)
│   ├── paths.py               repo layout + BOSS_*_ROOT / BOSS_*_MODEL overrides
│   ├── grading.py             VQA templates (T0/T1/T2) + answer grading
│   ├── compute.py             full-generation-equivalent (FGE) accounting
│   ├── stats.py               paired t / McNemar / kappa / correlations (stdlib)
│   ├── io_utils.py            resumable JSONL helpers, verdict schema
│   ├── models/
│   │   ├── janus.py           Janus-Pro generation (incl. prefix resume) + self-verify
│   │   └── uniar.py           UniAR generation, suffix resume, latent self-verify
│   ├── methods/
│   │   ├── configs.py         every named configuration of the paper
│   │   ├── janus_methods.py   single / bon / bon_random / csvd / boss / adaptive_boss
│   │   └── uniar_methods.py   shared-pool bon / boss / csvd
│   └── judges/
│       ├── qwen.py            judge A: Qwen-3.5-9B VL
│       ├── ovis.py            judge B: Ovis-U1-3B
│       ├── uniar_self.py      UniAR's own RGB verifier as a judge
│       └── runner.py          shared judging loop + output schema
├── scripts/
│   ├── run_janus.py           Janus-Pro experiments (main results)
│   ├── run_uniar.py           UniAR experiments (SFT / RL)
│   ├── judge.py               external judging (Qwen / Ovis / UniAR-self, T0/T1/T2)
│   ├── ext_rerank_bon16.py    Appendix E: external-reward-reranked BoN-16
│   ├── analysis/              CPU-only analyses -> tables, figures, JSON
│   ├── diagnostics/           verifier calibration, UniAR latent-verify & suffix checks
│   └── shell/                 end-to-end pipelines
├── data/geneval2.jsonl        800 GenEval-2 prompts + atomic VQA decomposition
├── paper/                     camera-ready + extended version PDFs
├── assets/                    figures used in this README
└── results/                   not shipped — created by the scripts below
```

This is a **code-only** release: no run records, judge verdicts or generated images are
included.

## 6. Installation

```bash
pip install -r requirements.txt

# The two model code bases are not on PyPI:
bash scripts/shell/setup_third_party.sh      # clones third_party/{Janus,UniAR}

export BOSS_JANUS_ROOT="$PWD/third_party/Janus"
export BOSS_UNIAR_ROOT="$PWD/third_party/UniAR"
export BOSS_JANUS_MODEL="models/Janus-Pro-7B"
export BOSS_UNIAR_MODEL="models/UniAR-SFT"        # or models/UniAR-RL
export BOSS_QWEN_MODEL="models/Qwen3.5-9B"
export BOSS_OVIS_MODEL="models/Ovis-U1-3B"
```

Model weights are **not** downloaded by the setup script; point the `BOSS_*_MODEL`
variables (or `--model_path`) at your own checkpoints. UniAR is loaded with
`attn_implementation="flash_attention_2"`, so install `flash-attn` matching your
CUDA/torch build. The SFT processor ships without a chat template; pass
`--chat_template models/UniAR-RL/chat_template.jinja` (or set
`BOSS_UNIAR_CHAT_TEMPLATE`), which is what the paper does.

**Nothing in the repository hard-codes an absolute path** — every script resolves paths
from `boss/paths.py` and accepts CLI overrides. The CPU-side analyses need *no*
third-party package at all, only the Python standard library.

## 7. Quickstart

### 7.1 Analyses (CPU only, no GPU)

No run records are shipped, so `results/` has to be produced first by the drivers in
§7.2 (generation + judging). Once a sweep exists, every analysis runs on CPU:

```bash
bash scripts/shell/run_appendix_analyses.sh
```

or individually:

```bash
python3 scripts/analysis/independent_hard.py          # Appendix A  (stdlib only)
python3 scripts/analysis/judge_agreement.py           # Appendix B  (stdlib only)
python3 scripts/analysis/vqa_sensitivity.py           # Appendix C  (stdlib only)
python3 -m boss.compute                               # Appendix D  (stdlib only)
python3 scripts/ext_rerank_bon16.py --stage analyze   # Appendix E  (stdlib only)
python3 scripts/analysis/supplementary_tables.py      # assembled tables
python3 scripts/analysis/adaptive_analysis.py         # Adaptive BOSS routing
python3 scripts/analysis/adaptive_ablation_grid.py \
    --bon10_source real --bon6_source reconstruct     # Figure D data
python3 scripts/analysis/summarize_all.py             # cross-model summary
python3 scripts/analysis/figures.py --out_dir figures # Figures B, C, D
```

### 7.2 Run the search strategies (GPU)

```bash
# Janus-Pro: one configuration, or all of them
python3 scripts/run_janus.py --configs boss_10_3_2_288 \
    --model_path models/Janus-Pro-7B --num_samples 800
python3 scripts/run_janus.py --configs all --output_dir results/block3_full

# UniAR (all configurations of one model share a 16-candidate pool per prompt)
python3 scripts/run_uniar.py --configs all \
    --model_path models/UniAR-SFT --output_dir results/uniar_full/sft

# Judge the generated images with the paper's external evaluator
python3 scripts/judge.py --judge qwen \
    --method_dir results/block3_full/boss_10_3_2_288 \
    --model_path models/Qwen3.5-9B
```

Every driver is **resumable**: records are appended per prompt and existing
`prompt_idx` values are skipped, so an interrupted sweep can simply be restarted.
Per-prompt seeding (`seed + prompt_idx`) makes a single prompt reproducible in isolation.

<details>
<summary><b>End-to-end pipelines (whole sweeps, sharded judging, Appendix E)</b></summary>

```bash
GPU=0 bash scripts/shell/run_janus_all.sh
GPU=0 bash scripts/shell/run_uniar_all.sh
GPUS="0 1 2 3" bash scripts/shell/run_judge_all.sh
JUDGE=ovis bash scripts/shell/run_judge_all.sh          # Appendix B
STYLE=t2  bash scripts/shell/run_judge_all.sh           # Appendix C
bash scripts/shell/run_ext_rerank.sh                    # Appendix E
bash scripts/shell/run_uniar_fresh_seeds.sh             # fresh-seed low-N UniAR runs
```

</details>

## 8. Methods and configurations

| name | method | generations | note |
|---|---|---|---|
| `single` | one sample | 1 | no verifier |
| `bon_2 / 4 / 6 / 10 / 16` | Best-of-N, self-verifier reranking | N | main baseline |
| `bon_10_random` | Best-of-10, random pick | 10 | selection-signal floor |
| `csvd_p1k2`, `csvd_p1k4` | CSVD-MC tree search (P particles × K branches) | P·K + 1 | shared-prefix search |
| `boss_10_3_2_288` | **BOSS-16** (N=10, K=3, M=2, t_cut=50%) | 16 | main configuration |
| `boss_10_2_3_288` | BOSS-16 (N=10, K=2, M=3, t_cut=50%) | 16 | alternate split |
| `boss_10_2_3_432` | BOSS-16 (N=10, K=2, M=3, t_cut=75%) | 16 | deeper prefix |
| `boss_10_2_5_288` | **BOSS-20** (N=10, K=2, M=5, t_cut=50%) | 20 | strongest hard-prompt gains |
| `boss_6_2_3_288 / 432` | BOSS-12 (N=6) | 12 | cheaper Phase 1 |
| `adaboss_neg05_*`, `adaboss_neg10_*` | Adaptive BOSS, τ = −0.05 / −1.0 | 10 … N+K·M | Phase-2 skipped when max Phase-1 score ≥ τ |

Janus-Pro uses 576 visual tokens (`t_cut` 288 = 50%, 432 = 75%); UniAR uses 900
(`t_cut` 450 / 675). CSVD checkpoints: 144/288/432/576 (Janus) and 225/450/675/900
(UniAR), with early exit once the top aggregated score reaches `log(0.95)`.

## 9. Paper artefact → script

| Paper artefact | Script |
|---|---|
| Main results, Janus-Pro (BoN / CSVD / BOSS tables) | `scripts/run_janus.py` + `results/block3_full/` |
| Main results, UniAR-SFT / UniAR-RL | `scripts/run_uniar.py` + `scripts/analysis/summarize_all.py` |
| Stratified analysis by difficulty, per-skill breakdown | `scripts/analysis/independent_hard.py` |
| **Appendix A** — independent difficulty definition, RTM, placebo | `scripts/analysis/independent_hard.py` |
| Appendix A — what predicts difficulty (verifier calibration) | `scripts/diagnostics/verifier_calibration.py` |
| **Appendix B** — second judge (Ovis-U1-3B) | `scripts/judge.py --judge ovis` + `scripts/analysis/judge_agreement.py` |
| **Appendix C** — VQA template sensitivity (T0/T1/T2) | `scripts/judge.py --style t1\|t2` + `scripts/analysis/vqa_sensitivity.py` |
| **Appendix D** — corrected compute accounting (FGE) | `python3 -m boss.compute` |
| **Appendix E** — external-reward-reranked BoN-16 | `scripts/ext_rerank_bon16.py` |
| Appendix F — UniAR nesting / what was not run | `scripts/shell/run_uniar_fresh_seeds.sh` |
| Adaptive BOSS routing & Pareto frontier | `scripts/analysis/adaptive_analysis.py`, `scripts/analysis/adaptive_ablation_grid.py` |
| Figure B (difficulty amplifier) | `scripts/analysis/figures.py --only b` |
| Figure C (reward-hacking curve) | `scripts/analysis/figures.py --only c` (constants, see §11) |
| Figure D (Adaptive BOSS Pareto) | `scripts/analysis/figures.py --only d` |
| UniAR latent self-verification validation (r = 0.98) | `scripts/diagnostics/uniar_latent_verify_check.py` |
| UniAR suffix-resume correctness | `scripts/diagnostics/uniar_suffix_check.py` |
| Assembled supplementary tables | `scripts/analysis/supplementary_tables.py` |

## 10. Compute accounting (Appendix D)

One *full-generation equivalent* (FGE) is the cost of one complete visual-token
generation. A Phase-2 suffix branch starts at `t_cut` and generates only the remaining
`T − t_cut` tokens, so under full attention it costs `(T − t_cut)/T` FGE; we additionally
charge 0.1 FGE per refined prefix for re-encoding and re-scoring it. Both conventions
are conservative *against* BOSS (prefix KV caches are not reused, suffix branches are
not batched).

```bash
python3 -m boss.compute --total_tokens 576
```

| Method | (N,K,M) | Nominal | FGE | vs BoN-16 |
|---|---|---:|---:|---:|
| BoN-16 | — | 16 | 16.0 | — |
| BOSS-16 | (10,3,2) | 16 | **13.3** | −16.9% |
| BOSS-16 (alt) | (10,2,3) | 16 | 13.2 | −17.5% |
| BOSS-20 | (10,2,5) | 20 | **15.2** | −5.0% |

## 11. Reproducibility notes and limitations

* **No run records, verdicts or images are shipped.** This release is code only (plus
  the 800-prompt benchmark file). `results/` is created by `scripts/run_janus.py`,
  `scripts/run_uniar.py`, `scripts/judge.py` and `scripts/ext_rerank_bon16.py`; the
  paper's own run records and the generated PNGs are not part of the repository. Every
  analysis works from the saved scores, so it runs as soon as you have produced your
  own `results/`.
* **Figure C is not recomputable.** It plots the paper's `tab:reward_hacking`, measured
  on a 150-prompt subset whose intermediate runs were never released; the values are
  transcribed as constants in `scripts/analysis/figures.py` (clearly marked). Figures B
  and D are fully data-driven.
* **UniAR runs are nested.** All UniAR configurations share one 16-candidate pool per
  prompt (same sampler seed), so BoN-2 ⊂ BoN-6 ⊂ BoN-10 ⊂ BoN-16 and the UniAR
  hard-subset numbers remain *post-hoc* — stated in Appendix F.
  `scripts/shell/run_uniar_fresh_seeds.sh` re-runs the low-N baselines with a disjoint
  seed to enable the independent protocol.
* **Figure D BOSS-6 rows.** `adaptive_ablation_grid.py` reproduces the paper's BOSS-10
  rows exactly from your own runs (`--bon10_source real`); its two BOSS-6 rows are an
  approximate reconstruction (Figure D itself only plots the four BOSS-10 backbones).
* **Statistical tests** are two-sided; paired t-tests use the normal approximation of
  the p-value (every reported subset has n ≥ 48), and McNemar tests on pass/fail data
  use the exact binomial p-value. All of them live in `boss/stats.py`, standard-library
  only.
* **Judge prompts and grading are shared.** The self-verifier, judge A and judge B all
  go through `boss/grading.py`, so two verdict files differ *only* in the model that
  answered the question — which is what makes the reward-hacking analysis meaningful.
  Absolute satisfaction rates depend on the template (Appendix C) and on the judge
  (Appendix B), so only within-table comparisons are meaningful.

## 12. Citation

```bibtex
@inproceedings{tang2027boss,
  title     = {When Does Test-Time Compute Help? Diversity-Preserving Search
               for Compositional Image Generation},
  author    = {Tang, Chao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 13. License

MIT — see [LICENSE](LICENSE). Third-party code bases (Janus, UniAR) and model weights
keep their own licenses.

---

<div align="center">
<sub>Questions? <a href="mailto:tc_2003@stu.pku.edu.cn">tc_2003@stu.pku.edu.cn</a> · <a href="https://tangc03.github.io/BOSS.github.io/">Project page</a> · If you find this code useful, please consider starring the repository.</sub>
</div>