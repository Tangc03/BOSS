#!/usr/bin/env bash
# Fresh-seed UniAR low-N baselines + independent-difficulty analysis.
#
# The original UniAR runs are NESTED (bon_2 < bon_6 < bon_10 < bon_16 share the
# same 16-candidate pool), so the low-N runs cannot define difficulty
# independently of the evaluated BoN-16 run.  This script re-runs bon_2 and
# bon_6 with a disjoint seed and then combines the ORIGINAL evaluated runs with
# the FRESH definition runs.
#
#   bash scripts/shell/run_uniar_fresh_seeds.sh            # GPU 0, seed 1234
#   GPU=2 SEED=777 MODEL=sft bash scripts/shell/run_uniar_fresh_seeds.sh
#   MIN_FREE_MB=50000 bash scripts/shell/run_uniar_fresh_seeds.sh --wait
#
# Environment:
#   PYTHON, PYTHON_JUDGE   interpreters
#   GPU                    CUDA device            (default: 0)
#   SEED                   fresh seed             (default: 1234)
#   MODEL                  sft | rl | "sft rl"    (default: "sft rl")
#   OUT                    fresh-run root         (default: results/uniar_fresh)
#   MIN_FREE_MB            required free VRAM     (default: 50000)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

PYTHON="${PYTHON:-python3}"
PYTHON_JUDGE="${PYTHON_JUDGE:-$PYTHON}"
GPU="${GPU:-0}"
MODE="${1:-}"
SEED="${SEED:-1234}"
MODELS="${MODEL:-sft rl}"
OUT="${OUT:-results/uniar_fresh}"
MIN_FREE_MB="${MIN_FREE_MB:-50000}"
QWEN_MODEL="${BOSS_QWEN_MODEL:-models/Qwen3.5-9B}"
LOGDIR="${LOGDIR:-logs/uniar_fresh}"
mkdir -p "$LOGDIR"

free_mb () { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU"; }

if [ "$MODE" = "--wait" ]; then
  while [ "$(free_mb)" -lt "$MIN_FREE_MB" ]; do
    echo "[$(date)] GPU$GPU free=$(free_mb)MiB < ${MIN_FREE_MB}MiB -- waiting"
    sleep 300
  done
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  FREE=$(free_mb)
  if [ "$FREE" -lt "$MIN_FREE_MB" ]; then
    echo "GPU$GPU has only ${FREE}MiB free (< ${MIN_FREE_MB}MiB required)."
    echo "Aborting; re-run with --wait to poll until VRAM frees up."
    exit 1
  fi
  echo "[$(date)] GPU$GPU free=${FREE}MiB -- starting fresh-seed runs (seed=$SEED)"
fi

for m in $MODELS; do
  case "$m" in
    sft) MODEL_PATH="${BOSS_UNIAR_MODEL:-models/UniAR-SFT}" ;;
    rl)  MODEL_PATH="${BOSS_UNIAR_RL_MODEL:-models/UniAR-RL}" ;;
    *)   echo "unknown MODEL '$m'"; exit 1 ;;
  esac

  for cfg in bon_2 bon_6; do
    echo "[$(date)] >>> $m/$cfg generation (seed=$SEED)"
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python CUDA_VISIBLE_DEVICES="$GPU" \
      "$PYTHON" scripts/run_uniar.py \
        --configs "$cfg" --model_path "$MODEL_PATH" \
        --output_dir "$OUT/$m" --seed "$SEED" --num_samples 800 \
        --pool_size 6 \
        >> "$LOGDIR/${m}_${cfg}.log" 2>&1
    echo "[$(date)] >>> judging $m/$cfg (Qwen)"
    CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_JUDGE" scripts/judge.py \
      --judge qwen --method_dir "$OUT/$m/$cfg" --model_path "$QWEN_MODEL" \
      >> "$LOGDIR/${m}_${cfg}_judge.log" 2>&1
    echo "[$(date)] <<< done $m/$cfg"
  done
done

echo "[$(date)] === independent-subset analysis (fresh definitions + original runs) ==="
for m in $MODELS; do
  "$PYTHON" scripts/analysis/independent_hard.py \
    --results_root "results/uniar_full/$m" \
    --fresh_def_root "$OUT/$m" \
    --boss16_cfg boss_10_2_3_450 --boss16b_cfg '' \
    --boss20_cfg boss_10_2_5_450 \
    --placebo_cfg '' \
    --suffix "_uniar_$m"
done

echo "[$(date)] ALL DONE -> results/rebuttal/independent_hard_analysis_uniar_{sft,rl}.*"
