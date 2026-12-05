#!/usr/bin/env bash
# Run the Janus-Pro test-time-scaling experiments and judge them.
#
#   bash scripts/shell/run_janus_all.sh                 # all configs, GPU 0
#   GPU=3 CONFIGS=boss_10_3_2_288 bash scripts/shell/run_janus_all.sh
#   JUDGE=0 bash scripts/shell/run_janus_all.sh         # skip generation
#
# Environment:
#   PYTHON       interpreter for generation   (default: python3)
#   PYTHON_JUDGE interpreter for judging      (default: $PYTHON)
#   GPU          CUDA device for generation   (default: 0)
#   JUDGE_GPU    CUDA device for judging      (default: $GPU)
#   CONFIGS      "all" or a comma-separated list of config names
#   OUT          output root                  (default: results/block3_full)
#   NUM_SAMPLES  0 = all 800 prompts          (default: 800)
#   JUDGE        1 = judge every config afterwards (default: 1)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

PYTHON="${PYTHON:-python3}"
PYTHON_JUDGE="${PYTHON_JUDGE:-$PYTHON}"
GPU="${GPU:-0}"
JUDGE_GPU="${JUDGE_GPU:-$GPU}"
CONFIGS="${CONFIGS:-all}"
OUT="${OUT:-results/block3_full}"
NUM_SAMPLES="${NUM_SAMPLES:-800}"
JUDGE="${JUDGE:-1}"
QWEN_MODEL="${BOSS_QWEN_MODEL:-models/Qwen3.5-9B}"
LOGDIR="${LOGDIR:-logs/janus}"
mkdir -p "$LOGDIR"

if [ "$JUDGE" != "0" ]; then
  CONFIGS_LIST=$("$PYTHON" - "$CONFIGS" <<'PY'
import sys
from boss.methods.configs import ADAPTIVE_CONFIGS, JANUS_CONFIGS
table = dict(JANUS_CONFIGS)
table.update(ADAPTIVE_CONFIGS)
spec = sys.argv[1].strip()
names = list(table) if spec == "all" else [s.strip() for s in spec.split(",") if s.strip()]
print(" ".join(names))
PY
)
else
  CONFIGS_LIST=""
fi

echo "[$(date)] Janus sweep: configs=$CONFIGS out=$OUT gpu=$GPU"
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" scripts/run_janus.py \
  --configs "$CONFIGS" \
  --model_path "${BOSS_JANUS_MODEL:-models/Janus-Pro-7B}" \
  --output_dir "$OUT" \
  --num_samples "$NUM_SAMPLES" \
  2>&1 | tee -a "$LOGDIR/generation.log"

if [ "$JUDGE" = "0" ]; then
  echo "[$(date)] generation done (judging skipped)"
  exit 0
fi

for cfg in $CONFIGS_LIST; do
  dir="$OUT/$cfg"
  [ -f "$dir/results.jsonl" ] || { echo "skip $cfg (no results.jsonl)"; continue; }
  echo "[$(date)] judging $cfg"
  CUDA_VISIBLE_DEVICES="$JUDGE_GPU" "$PYTHON_JUDGE" scripts/judge.py \
    --judge qwen --method_dir "$dir" --model_path "$QWEN_MODEL" \
    2>&1 | tee -a "$LOGDIR/judge_${cfg}.log"
done

echo "[$(date)] ALL DONE -> $OUT"
