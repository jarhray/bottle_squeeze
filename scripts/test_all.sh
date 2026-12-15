#!/usr/bin/env bash
# Run the full 12-test Sim-to-Real verification suite safely (single-process CPU + headless EGL).
set -eo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-$REPO_DIR/.venv/bin/python}"
if [[ ! -x "$PY" ]]; then
  PY="/usr/bin/python3"
fi

cd "$REPO_DIR"
export CUDA_VISIBLE_DEVICES=""
export MUJOCO_GL=egl
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "[Test] Running all 12 FR3 + RH5DG2 Sim-to-Real tests with $PY..."
exec "$PY" -m unittest discover -s bottle_squeeze_research/fr3_sim2real/tests -v "$@"
