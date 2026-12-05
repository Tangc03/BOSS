#!/usr/bin/env bash
# Regenerate every CPU-side analysis output of the paper from results/.
#
#   bash scripts/shell/run_appendix_analyses.sh
#   FIGURES=0 bash scripts/shell/run_appendix_analyses.sh   # skip matplotlib
#
# Nothing here touches a GPU or regenerates images: the scripts only read the
# results.jsonl / verdict files produced by run_janus.py, run_uniar.py and judge.py.
#
# Requires numpy for the Adaptive / UniAR / summary scripts; the four rebuttal
# analyses and the FGE table are standard-library only.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

PYTHON="${PYTHON:-python3}"
JANUS="${JANUS:-results/block3_full}"
UNIAR="${UNIAR:-results/uniar_full}"
RB="${RB:-results/rebuttal}"
FIGURES="${FIGURES:-1}"
mkdir -p "$RB"

step () { echo; echo "=== [$(date)] $* ==="; }

step "1/10 independent difficulty definitions + placebo (Appendix A)"
"$PYTHON" scripts/analysis/independent_hard.py --results_root "$JANUS" --out_dir "$RB"

step "2/10 second-judge agreement (Appendix B)"
if ls "$JANUS"/*/ovis_verdicts.jsonl >/dev/null 2>&1; then
  "$PYTHON" scripts/analysis/judge_agreement.py \
    --results_root "$JANUS" \
    --methods bon_16 boss_10_3_2_288 boss_10_2_5_288 bon_10 \
    --subsets_json "$RB/independent_hard_analysis.json" \
    --out "$RB/judge_agreement.md"
else
  echo "skip: no ovis_verdicts.jsonl under $JANUS (run scripts/judge.py --judge ovis)"
fi

step "3/10 VQA template sensitivity (Appendix C)"
if ls "$JANUS"/*/qwen_verdicts_styleT1.jsonl >/dev/null 2>&1; then
  "$PYTHON" scripts/analysis/vqa_sensitivity.py \
    --results_root "$JANUS" --methods bon_16 boss_10_3_2_288 boss_10_2_5_288 \
    --out "$RB/vqa_sensitivity.md"
else
  echo "skip: no style verdicts (run scripts/judge.py --style t1 / --style t2)"
fi

step "4/10 external-reward-reranked BoN-16 (Appendix E)"
"$PYTHON" scripts/ext_rerank_bon16.py --stage analyze \
  --block3_dir "$JANUS" --out_dir results/ext_rerank --report "$RB/ext_rerank.md"

step "5/10 compute accounting (Appendix D)"
"$PYTHON" -m boss.compute --total_tokens 576

step "6/10 supplementary tables"
"$PYTHON" scripts/analysis/supplementary_tables.py --rebuttal_dir "$RB" \
  --out "$RB/supplementary_tables.md"

step "7/10 Adaptive BOSS routing analysis (Appendix F)"
"$PYTHON" scripts/analysis/adaptive_analysis.py --results_root "$JANUS" \
  --out "$JANUS/adaptive_analysis.json"
"$PYTHON" scripts/analysis/adaptive_ablation_grid.py --results_root "$JANUS" \
  --out "$JANUS/adaptive_ablation_grid.json"
"$PYTHON" scripts/analysis/adaptive_ablation_grid.py --results_root "$JANUS" \
  --bon10_source real --bon6_source reconstruct \
  --out "$JANUS/adaptive_ablation_real.json"

step "8/10 UniAR post-hoc Adaptive BOSS"
"$PYTHON" scripts/analysis/uniar_adaboss_posthoc.py --results_root "$UNIAR" \
  --models sft rl --out "$UNIAR/adaboss_posthoc.json"

step "9/10 cross-model summary"
"$PYTHON" scripts/analysis/summarize_all.py --janus_root "$JANUS" \
  --uniar_root "$UNIAR" --models sft rl --out "$UNIAR/all_qwen_summary.json"

step "10/10 figures"
if [ "$FIGURES" = "0" ]; then
  echo "skip: FIGURES=0"
else
  "$PYTHON" scripts/analysis/figures.py --results_root results --out_dir figures
fi

echo
echo "[$(date)] ALL ANALYSES DONE -> $RB, $JANUS, $UNIAR, figures/"
