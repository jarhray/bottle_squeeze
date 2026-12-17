#!/usr/bin/env bash
# ==============================================================================
# Unified Conda-Safe Launcher for Ubuntu 22.04 + ROS 2 Humble + FR3 + RH5DG2
#
# Automatically sanitizes Conda, sources /opt/ros/humble + ws_rh5dg2, and
# activates .venv (Python 3.10) before running preflight / dry-run / sim / live!
#
# Examples:
#   ./scripts/launch_real_workcell.sh preflight --fr3-ip 172.16.0.2 --verify-wrench-sign --check-ros --check-camera --save-overlay /tmp/detect.png
#   ./scripts/launch_real_workcell.sh dry-run
#   ./scripts/launch_real_workcell.sh sim-view
#   ./scripts/launch_real_workcell.sh stress-view P05 --return-bottle
#   ./scripts/launch_real_workcell.sh calibrate-cam --pos 1.10 -0.54 0.56 --lookat 0.51 -0.12 0.12 --write
#   ./scripts/launch_real_workcell.sh hover-dry-test --fr3-ip 172.16.0.2 --return-bottle
#   ./scripts/launch_real_workcell.sh live --fr3-ip 172.16.0.2 --step-confirm --dynamics 0.05 --return-bottle
# ==============================================================================
set -eo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="$REPO_DIR/.venv/bin/python"

# Guard against active Conda clashing with ROS 2 Humble Python 3.10 C-extensions
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
  unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PYTHON_EXE PYTHONPATH PYTHONHOME
fi

if [[ -f /opt/ros/humble/setup.bash ]]; then
  source /opt/ros/humble/setup.bash
fi

# Auto-locate sibling or home ws_rh5dg2 workspace
for ws_cand in "${WS_RH5DG2_DIR:-}" "$(cd "$REPO_DIR/.." && pwd)/ws_rh5dg2" "$HOME/ws_rh5dg2"; do
  if [[ -n "$ws_cand" && -f "$ws_cand/install/setup.bash" ]]; then
    source "$ws_cand/install/setup.bash"
    break
  fi
done

if [[ -x "$VENV_PY" ]]; then
  PY="$VENV_PY"
  # Ensure venv site-packages sits ahead of user-site while keeping ROS 2 PYTHONPATH intact
  source "$REPO_DIR/.venv/bin/activate"
else
  PY="/usr/bin/python3"
fi

cd "$REPO_DIR"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

cmd="${1:-help}"
shift || true

case "$cmd" in
  preflight)
    exec "$PY" "$REPO_DIR/scripts/preflight_real_check.py" "$@"
    ;;
  dry-run)
    export CUDA_VISIBLE_DEVICES=""
    export MUJOCO_GL=egl
    exec "$PY" -m bottle_squeeze_research.fr3_sim2real.deploy_real \
      --mode dry-run --start-mode table_upright --return-bottle --fill 0.50 \
      --save-detect-overlay /tmp/fr3_detect_check.png \
      --record /tmp/fr3_bottle_dryrun.npz "$@"
    ;;
  sim-view)
    exec "$PY" -m bottle_squeeze_research.fr3_sim2real.deploy_real \
      --mode sim --view --start-mode table_upright --return-bottle --fill 0.50 "$@"
    ;;
  stress-view)
    sc="${1:-P05}"
    shift || true
    exec "$PY" -m bottle_squeeze_research.fr3_sim2real.stress_test_sim2real \
      --scenario "$sc" --view "$@"
    ;;
  calibrate-cam)
    exec "$PY" -m bottle_squeeze_research.fr3_sim2real.calibrate_camera "$@"
    ;;
  hover-dry-test)
    mkdir -p "$REPO_DIR/recordings"
    ts="$(date +%Y%m%d_%H%M%S)"
    exec "$PY" -m bottle_squeeze_research.fr3_sim2real.deploy_real \
      --mode live \
      --start-mode table_upright \
      --fr3-control-mode joint \
      --dynamics 0.18 \
      --tare-empty \
      --auto-approach \
      --hover-dry-test \
      --step-confirm \
      --save-detect-overlay "$REPO_DIR/recordings/real_detect_hover_test.png" \
      --record "$REPO_DIR/recordings/real_hover_drytest_${ts}.npz" \
      --record-video "$REPO_DIR/recordings/real_hover_drytest_${ts}.mp4" \
      "$@"
    ;;
  live)
    mkdir -p "$REPO_DIR/recordings"
    ts="$(date +%Y%m%d_%H%M%S)"
    exec "$PY" -m bottle_squeeze_research.fr3_sim2real.deploy_real \
      --mode live \
      --start-mode table_upright \
      --fr3-control-mode joint \
      --dynamics 0.18 \
      --tare-empty \
      --auto-approach \
      --save-detect-overlay "$REPO_DIR/recordings/real_detect_check.png" \
      --record "$REPO_DIR/recordings/real_bottle_run_${ts}.npz" \
      --record-video "$REPO_DIR/recordings/real_bottle_run_${ts}.mp4" \
      "$@"
    ;;
  *)
    sed -n '2,17p' "${BASH_SOURCE[0]}"
    exit 0
    ;;
esac
