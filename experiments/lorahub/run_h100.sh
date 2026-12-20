#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
# The jobs service supplies the CUDA build of torch and the pinned pip layer.
# Run with that interpreter directly.  A per-job venv can hide packages from the
# service's pip layer on some GPU images (notably A100), which makes imports such
# as scipy fail even though the job request includes the dependency.
PYTHON_BIN="${PYTHON_BIN:-python}"
REQUIREMENTS="experiments/lorahub/requirements.txt"

if ! "$PYTHON_BIN" -c 'import accelerate, numpy, peft, rouge_score, scipy, sentencepiece, transformers'; then
  echo "Required LoRAHub packages are missing. Installing the pinned requirements." >&2
  "$PYTHON_BIN" -m pip install --disable-pip-version-check --no-input -r "$REQUIREMENTS"
fi

"$PYTHON_BIN" -c 'import accelerate, numpy, peft, rouge_score, scipy, sentencepiece, transformers'
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
if [[ "${1:-}" == build ]]; then
  shift
  exec "$PYTHON_BIN" -u -m experiments.lorahub.build_dataset \
    --bbh /workspace/bbh "$@"
fi
gate_args=(--bbh /workspace/bbh --out /workspace/gate0)
if [[ "${REQUIRE_H100:-}" == 1 ]]; then
  gate_args+=(--require-h100)
fi
exec "$PYTHON_BIN" -u -m experiments.lorahub.gate \
  "${gate_args[@]}" "$@"
