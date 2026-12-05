#!/usr/bin/env bash
# Judge every result directory with an external VLM, sharded across GPUs.
#
#   bash scripts/shell/run_judge_all.sh                     # Qwen, GPUs 0-3
#   JUDGE=ovis GPUS="0 1" bash scripts/shell/run_judge_all.sh
#   STYLE=t2 bash scripts/shell/run_judge_all.sh            # Appendix C variant
#   ROOTS="results/block3_full results/uniar_full/sft" bash scripts/shell/run_judge_all.sh
#
# Read-only with respect to generation: consumes results.jsonl + images/ and
# writes a resumable verdict file next to them (skips finished prompt_idx).
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

PYTHON="${PYTHON:-python3}"
JUDGE="${JUDGE:-qwen}"
STYLE="${STYLE:-t0}"
GPUS="${GPUS:-0 1 2 3}"
ROOTS="${ROOTS:-results/block3_full results/uniar_full/sft results/uniar_full/rl}"
LOGDIR="${LOGDIR:-logs/judge_${JUDGE}_${STYLE}}"
mkdir -p "$LOGDIR"

case "$JUDGE" in
  qwen) MODEL_PATH="${BOSS_QWEN_MODEL:-models/Qwen3.5-9B}" ;;
  ovis) MODEL_PATH="${BOSS_OVIS_MODEL:-models/Ovis-U1-3B}" ;;
  *)    MODEL_PATH="" ;;   # uniar_self needs --model_path; pass it via EXTRA
esac
EXTRA="${EXTRA:-}"

# Collect every directory that holds a results.jsonl.
DIRS=()
for root in $ROOTS; do
  [ -d "$root" ] || continue
  while IFS= read -r f; do
    DIRS+=("$(dirname "$f")")
  done < <(find "$root" -name results.jsonl | sort)
done

if [ "${#DIRS[@]}" -eq 0 ]; then
  echo "no results.jsonl found under: $ROOTS"
  exit 1
fi
echo "[$(date)] ${#DIRS[@]} directories to judge with $JUDGE (style=$STYLE)"

# Round-robin assignment to the available GPUs.
NGPU=$(echo $GPUS | wc -w)
declare -a SHARDS
for i in "${!DIRS[@]}"; do
  g=$((i % NGPU))
  SHARDS[$g]="${SHARDS[$g]:-} ${DIRS[$i]}"
done

run_shard () {
  local gpu="$1"; shift
  local dirs="$*"
  for d in $dirs; do
    local tag
    tag=$(echo "$d" | tr '/' '_')
    echo "[$(date)] GPU$gpu >>> $d" >> "$LOGDIR/gpu${gpu}.log"
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" scripts/judge.py \
      --judge "$JUDGE" --style "$STYLE" --method_dir "$d" \
      ${MODEL_PATH:+--model_path "$MODEL_PATH"} $EXTRA \
      >> "$LOGDIR/${tag}.log" 2>&1
    echo "[$(date)] GPU$gpu <<< done $d" >> "$LOGDIR/gpu${gpu}.log"
  done
  echo "[$(date)] GPU$gpu ALL DONE" >> "$LOGDIR/gpu${gpu}.log"
}

i=0
for gpu in $GPUS; do
  # shellcheck disable=SC2086
  run_shard "$gpu" ${SHARDS[$i]:-} &
  i=$((i + 1))
done
wait
echo "[$(date)] ALL SHARDS DONE -> logs in $LOGDIR"
