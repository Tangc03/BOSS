#!/usr/bin/env bash
# External-reward-reranked BoN-16 baseline (Appendix E), all four stages.
#
#   bash scripts/shell/run_ext_rerank.sh
#   STAGES="analyze" bash scripts/shell/run_ext_rerank.sh   # CPU only
#   GEN_GPU=0 OVIS_GPU=1 QWEN_GPU=2 bash scripts/shell/run_ext_rerank.sh
#
# Every stage is resumable; prompts are processed hard-union-first (n=244), so
# the hard-subset numbers are available before the full 800-prompt run ends.
#
# NOTE: `--stage analyze` only reads the score files (pool_results.jsonl,
# ovis_scores.jsonl, the three verdict files) and never the 16x800 candidate
# images, so it runs on CPU as soon as gen/ovis/qwen have produced them.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

PYTHON="${PYTHON:-python3}"
PYTHON_OVIS="${PYTHON_OVIS:-$PYTHON}"
PYTHON_JUDGE="${PYTHON_JUDGE:-$PYTHON}"
GEN_GPU="${GEN_GPU:-0}"
OVIS_GPU="${OVIS_GPU:-1}"
QWEN_GPU="${QWEN_GPU:-2}"
STAGES="${STAGES:-gen ovis qwen analyze}"
OUT="${OUT:-results/ext_rerank}"
BLOCK3="${BLOCK3:-results/block3_full}"
LOGDIR="${LOGDIR:-logs/ext_rerank}"
mkdir -p "$LOGDIR"

has () { case " $STAGES " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

if has gen; then
  echo "[$(date)] === stage gen (Janus, GPU$GEN_GPU) ==="
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES="$GEN_GPU" \
    "$PYTHON" scripts/ext_rerank_bon16.py --stage gen \
      --out_dir "$OUT" --block3_dir "$BLOCK3" \
      --model_path "${BOSS_JANUS_MODEL:-models/Janus-Pro-7B}" \
      2>&1 | tee -a "$LOGDIR/gen.log"
fi

if has ovis; then
  echo "[$(date)] === stage ovis (GPU$OVIS_GPU) ==="
  CUDA_VISIBLE_DEVICES="$OVIS_GPU" "$PYTHON_OVIS" scripts/ext_rerank_bon16.py \
    --stage ovis --out_dir "$OUT" --block3_dir "$BLOCK3" \
    --ovis_model "${BOSS_OVIS_MODEL:-models/Ovis-U1-3B}" \
    2>&1 | tee -a "$LOGDIR/ovis.log"
fi

if has qwen; then
  echo "[$(date)] === stage qwen (GPU$QWEN_GPU) ==="
  CUDA_VISIBLE_DEVICES="$QWEN_GPU" "$PYTHON_JUDGE" scripts/ext_rerank_bon16.py \
    --stage qwen --out_dir "$OUT" --block3_dir "$BLOCK3" \
    --qwen_model "${BOSS_QWEN_MODEL:-models/Qwen3.5-9B}" \
    2>&1 | tee -a "$LOGDIR/qwen.log"
fi

if has analyze; then
  echo "[$(date)] === stage analyze (CPU) ==="
  "$PYTHON" scripts/ext_rerank_bon16.py --stage analyze \
    --out_dir "$OUT" --block3_dir "$BLOCK3" \
    --report results/rebuttal/ext_rerank.md \
    2>&1 | tee -a "$LOGDIR/analyze.log"
fi

echo "[$(date)] PIPELINE DONE -> results/rebuttal/ext_rerank.md"
