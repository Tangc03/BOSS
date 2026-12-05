#!/usr/bin/env bash
# Run the UniAR (SFT / RL) test-time-scaling experiments and judge them.
#
#   bash scripts/shell/run_uniar_all.sh                     # both models, GPU 0
#   MODEL=rl GPU=2 bash scripts/shell/run_uniar_all.sh
#   CONFIGS=bon_16,boss_10_2_3_450 bash scripts/shell/run_uniar_all.sh
#
# All configurations of one model share a single 16-candidate pool per prompt
# (see boss/methods/uniar_methods.py), so the sweep costs far less than running
# each configuration from scratch.
#
# Environment:
#   PYTHON, PYTHON_JUDGE   interpreters
#   GPU, JUDGE_GPU         CUDA devices
#   MODEL                  sft | rl | "sft rl"   (default: "sft rl")
#   CONFIGS                "all" or comma-separated names
#   OUT                    output root          (default: results/uniar_full)
#   NUM_SAMPLES            0 = all 800 prompts  (default: 800)
#   JUDGE                  1 = judge afterwards (default: 1)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

PYTHON="${PYTHON:-python3}"
PYTHON_JUDGE="${PYTHON_JUDGE:-$PYTHON}"
GPU="${GPU:-0}"
JUDGE_GPU="${JUDGE_GPU:-$GPU}"
MODELS="${MODEL:-sft rl}"
CONFIGS="${CONFIGS:-all}"
OUT="${OUT:-results/uniar_full}"
NUM_SAMPLES="${NUM_SAMPLES:-800}"
JUDGE="${JUDGE:-1}"
QWEN_MODEL="${BOSS_QWEN_MODEL:-models/Qwen3.5-9B}"
LOGDIR="${LOGDIR:-logs/uniar}"
mkdir -p "$LOGDIR"

for m in $MODELS; do
  case "$m" in
    sft) MODEL_PATH="${BOSS_UNIAR_MODEL:-models/UniAR-SFT}" ;;
    rl)  MODEL_PATH="${BOSS_UNIAR_RL_MODEL:-models/UniAR-RL}" ;;
    *)   echo "unknown MODEL '$m' (expected sft or rl)"; exit 1 ;;
  esac

  echo "[$(date)] UniAR sweep: model=$m configs=$CONFIGS out=$OUT/$m gpu=$GPU"
  PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python CUDA_VISIBLE_DEVICES="$GPU" \
    "$PYTHON" scripts/run_uniar.py \
      --configs "$CONFIGS" \
      --model_path "$MODEL_PATH" \
      --output_dir "$OUT/$m" \
      --num_samples "$NUM_SAMPLES" \
      2>&1 | tee -a "$LOGDIR/${m}_generation.log"

  if [ "$JUDGE" = "0" ]; then
    continue
  fi

  for dir in "$OUT/$m"/*/; do
    dir="${dir%/}"
    [ -f "$dir/results.jsonl" ] || continue
    echo "[$(date)] judging $dir"
    CUDA_VISIBLE_DEVICES="$JUDGE_GPU" "$PYTHON_JUDGE" scripts/judge.py \
      --judge qwen --method_dir "$dir" --model_path "$QWEN_MODEL" \
      2>&1 | tee -a "$LOGDIR/$(echo "$dir" | tr '/' '_').log"
  done
done

echo "[$(date)] ALL DONE -> $OUT"
