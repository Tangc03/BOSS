#!/usr/bin/env bash
# Clone the two third-party code bases that cannot be installed from PyPI.
#
#   third_party/Janus  -> provides the `janus` package (BOSS_JANUS_ROOT)
#   third_party/UniAR  -> provides `uniar` and `inference.visual_inputs`
#                         (BOSS_UNIAR_ROOT)
#
# Model weights are NOT downloaded here; point --model_path / BOSS_*_MODEL at
# your own checkpoints.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

JANUS_URL="${JANUS_URL:-https://github.com/deepseek-ai/Janus.git}"
UNIAR_URL="${UNIAR_URL:-https://github.com/ShareLab-SII/UniAR.git}"

mkdir -p third_party

clone () {  # clone <url> <dir> <env-var>
  local url="$1" dir="$2" var="$3"
  if [ -d "$dir/.git" ]; then
    echo "[setup] $dir already present -- skipping"
  else
    echo "[setup] cloning $url -> $dir"
    git clone --depth 1 "$url" "$dir"
  fi
  echo "[setup] export $var=$REPO/$dir"
}

clone "$JANUS_URL" third_party/Janus BOSS_JANUS_ROOT
clone "$UNIAR_URL" third_party/UniAR BOSS_UNIAR_ROOT

cat <<'EOF'

Add the following to your shell (or pass them on the command line):

  export BOSS_JANUS_ROOT="$PWD/third_party/Janus"
  export BOSS_UNIAR_ROOT="$PWD/third_party/UniAR"
  export BOSS_JANUS_MODEL="models/Janus-Pro-7B"
  export BOSS_UNIAR_MODEL="models/UniAR-SFT"       # or models/UniAR-RL
  export BOSS_QWEN_MODEL="models/Qwen3.5-9B"
  export BOSS_OVIS_MODEL="models/Ovis-U1-3B"

Sanity checks (no GPU needed):
  python3 -c "import boss; from boss.methods import configs; print(len(configs.JANUS_CONFIGS))"
  python3 -m boss.compute
EOF
