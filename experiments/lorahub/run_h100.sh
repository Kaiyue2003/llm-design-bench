#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
# The jobs service supplies the CUDA build of torch and the pinned pip layer.
python -m venv --system-site-packages --without-pip /workspace/lorahub
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [[ "${1:-}" == build ]]; then
  shift
  exec /workspace/lorahub/bin/python -u -m experiments.lorahub.build_dataset \
    --bbh /workspace/bbh "$@"
fi
exec /workspace/lorahub/bin/python -u -m experiments.lorahub.gate \
  --bbh /workspace/bbh --out /workspace/gate0 --require-h100 "$@"
