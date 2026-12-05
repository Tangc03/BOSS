# BOSS — Best-of-N with Suffix Search

Official code release for

> **When Does Test-Time Compute Help? Diversity-Preserving Search for
> Compositional Image Generation**
> Chao Tang, Peking University — AAAI 2027

BOSS is a test-time scaling strategy for autoregressive unified
generate-and-verify models (Janus-Pro, UniAR).  It keeps Phase 1 fully
independent (N samples, no shared prefix) and spends Phase 2 only on the K
*distinct* prefixes the model's own verifier likes best, continuing each from a
truncation point `t_cut` instead of regenerating a whole image.  The result
keeps BoN's diversity, avoids the reward hacking of shared-prefix tree search,
and costs **less** than the Best-of-N baseline it is compared against
(13.3 vs 16.0 full-generation equivalents for BOSS-16 vs BoN-16).

---

## 1. Repository layout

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
└── results/                   not shipped — created by the scripts below
```

This is a **code-only** release: no run records, judge verdicts or generated
images are included.

## 2. Installation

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

Model weights are **not** downloaded by the setup script; point the
`BOSS_*_MODEL` variables (or `--model_path`) at your own checkpoints.
UniAR is loaded with `attn_implementation="flash_attention_2"`, so install
`flash-attn` matching your CUDA/torch build.  The SFT processor ships without a
chat template; pass `--chat_template models/UniAR-RL/chat_template.jinja` (or set
`BOSS_UNIAR_CHAT_TEMPLATE`), which is what the paper does.

**Nothing in the repository hard-codes an absolute path** — every script resolves
paths from `boss/paths.py` and accepts CLI overrides.

## 3. Quickstart

### 3.1 Analyses (CPU only, no GPU)

No run records are shipped, so `results/` has to be produced first by the drivers
in §3.2 (generation + judging).  Once a sweep exists, every analysis runs on CPU:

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

### 3.2 Run the search strategies (GPU)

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
Per-prompt seeding (`seed + prompt_idx`) makes a single prompt reproducible in
isolation.

Pipelines for whole sweeps, sharded judging and the Appendix E run are in
`scripts/shell/`:

```bash
GPU=0 bash scripts/shell/run_janus_all.sh
GPU=0 bash scripts/shell/run_uniar_all.sh
GPUS="0 1 2 3" bash scripts/shell/run_judge_all.sh
JUDGE=ovis bash scripts/shell/run_judge_all.sh          # Appendix B
STYLE=t2  bash scripts/shell/run_judge_all.sh           # Appendix C
bash scripts/shell/run_ext_rerank.sh                    # Appendix E
bash scripts/shell/run_uniar_fresh_seeds.sh             # fresh-seed low-N UniAR runs
```

## 4. Methods and configurations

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
(`t_cut` 450 / 675).  CSVD checkpoints: 144/288/432/576 (Janus) and
225/450/675/900 (UniAR), with early exit once the top aggregated score reaches
`log(0.95)`.

**Self-verification score.** Eq. (1) of the paper: a candidate's satisfaction
rate is the fraction of atomic VQA questions whose satisfaction probability
exceeds 0.5.  The log-confidence aggregate (`agg_score`) is used *only* for
internal decisions — ranking candidates, choosing the top-K prefixes, and the
Adaptive routing threshold τ — and is never reported as a quality metric.

## 5. Paper artefact → script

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
| Figure C (reward-hacking curve) | `scripts/analysis/figures.py --only c` (constants, see §7) |
| Figure D (Adaptive BOSS Pareto) | `scripts/analysis/figures.py --only d` |
| UniAR latent self-verification validation (r = 0.98) | `scripts/diagnostics/uniar_latent_verify_check.py` |
| UniAR suffix-resume correctness | `scripts/diagnostics/uniar_suffix_check.py` |
| Assembled supplementary tables | `scripts/analysis/supplementary_tables.py` |

## 6. Compute accounting (Appendix D)

One *full-generation equivalent* (FGE) is the cost of one complete visual-token
generation.  A Phase-2 suffix branch starts at `t_cut` and generates only the
remaining `T − t_cut` tokens, so under full attention it costs `(T − t_cut)/T`
FGE; we additionally charge 0.1 FGE per refined prefix for re-encoding and
re-scoring it.  Both conventions are conservative *against* BOSS (prefix KV
caches are not reused, suffix branches are not batched).

```bash
python3 -m boss.compute --total_tokens 576
```

| Method | (N,K,M) | Nominal | FGE | vs BoN-16 |
|---|---|---|---|---|
| BoN-16 | — | 16 | 16.0 | — |
| BOSS-16 | (10,3,2) | 16 | **13.3** | −16.9% |
| BOSS-16 (alt) | (10,2,3) | 16 | 13.2 | −17.5% |
| BOSS-20 | (10,2,5) | 20 | **15.2** | −5.0% |

## 7. Reproducibility notes and limitations

* **No run records, verdicts or images are shipped.**  This release is code only
  (plus the 800-prompt benchmark file).  `results/` is created by
  `scripts/run_janus.py`, `scripts/run_uniar.py`, `scripts/judge.py` and
  `scripts/ext_rerank_bon16.py`; the paper's own run records and the generated
  PNGs are not part of the repository.  Every analysis works from the saved
  scores, so it runs as soon as you have produced your own `results/`.
* **Figure C is not recomputable.**  It plots the paper's
  `tab:reward_hacking`, measured on a 150-prompt subset whose intermediate runs
  were never released; the values are transcribed as constants in
  `scripts/analysis/figures.py` (clearly marked).  Figures B and D are fully
  data-driven.
* **UniAR runs are nested.**  All UniAR configurations share one 16-candidate
  pool per prompt (same sampler seed), so BoN-2 ⊂ BoN-6 ⊂ BoN-10 ⊂ BoN-16 and the
  UniAR hard-subset numbers remain *post-hoc* — this is stated in Appendix F of
  the paper.  `scripts/shell/run_uniar_fresh_seeds.sh` re-runs the low-N
  baselines with a disjoint seed to enable the independent protocol.
* **Figure D BOSS-6 rows.**  `adaptive_ablation_grid.py` reproduces the paper's
  BOSS-10 rows exactly from your own runs (`--bon10_source real`); its two BOSS-6
  rows are an approximate reconstruction (Figure D itself only plots the four
  BOSS-10 backbones).
* **Statistical tests** are two-sided; paired t-tests use the normal
  approximation of the p-value (every reported subset has n ≥ 48), and McNemar
  tests on pass/fail data use the exact binomial p-value.  All of them live in
  `boss/stats.py`, which is standard-library only.
* **Judge prompts and grading are shared.**  The self-verifier, judge A and
  judge B all go through `boss/grading.py`, so two verdict files differ *only*
  in the model that answered the question — which is what makes the
  reward-hacking analysis meaningful.  Absolute satisfaction rates depend on the
  template (Appendix C) and on the judge (Appendix B), so only within-table
  comparisons are meaningful.

## 8. Citation

```bibtex
@inproceedings{tang2027boss,
  title     = {When Does Test-Time Compute Help? Diversity-Preserving Search
               for Compositional Image Generation},
  author    = {Tang, Chao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 9. License

MIT — see [LICENSE](LICENSE).  Third-party code bases (Janus, UniAR) and model
weights keep their own licenses.
