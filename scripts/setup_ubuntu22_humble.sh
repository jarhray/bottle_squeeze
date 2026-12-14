#!/usr/bin/env bash
# ==============================================================================
# One-Click Ubuntu 22.04 + ROS 2 Humble Environment Setup for `bottle_squeeze`
# (Franka Research 3 via `franky-control` + Inspiring RH5DG2 via ROS 2 Humble +
#  RealSense D455 Third-Person RGB-D + MuJoCo 3 Sim-to-Real Verification)
#
# Usage:
#   ./scripts/setup_ubuntu22_humble.sh                   # Full setup (CPU PyTorch, recommended for real-robot PC)
#   ./scripts/setup_ubuntu22_humble.sh --with-rh5dg2     # Also clone & build sibling ~/ws_rh5dg2 automatically
#   ./scripts/setup_ubuntu22_humble.sh --cuda            # Install default CUDA PyTorch wheel instead of CPU wheel
#   ./scripts/setup_ubuntu22_humble.sh --skip-apt        # Skip sudo apt-get steps
#   ./scripts/setup_ubuntu22_humble.sh --skip-test       # Skip offline self-test after installation
# ==============================================================================
set -eo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$REPO_DIR/.venv"
WS_RH5DG2_DEFAULT="$(cd "$REPO_DIR/.." && pwd)/ws_rh5dg2"

USE_CUDA=0
WITH_RH5DG2=0
SKIP_APT=0
SKIP_TEST=0

for arg in "$@"; do
  case "$arg" in
    --cuda) USE_CUDA=1 ;;
    --with-rh5dg2) WITH_RH5DG2=1 ;;
    --skip-apt) SKIP_APT=1 ;;
    --skip-test) SKIP_TEST=1 ;;
    -h|--help)
      sed -n '2,13p' "${BASH_SOURCE[0]}"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

echo "=================================================================="
echo " [bottle_squeeze] Ubuntu 22.04 + ROS 2 Humble One-Click Setup"
echo " Repo : $REPO_DIR"
echo " Venv : $VENV_DIR (Python 3.10 --system-site-packages)"
echo "=================================================================="

# 0. Guard against active Conda hijacking system Python 3.10 / ROS 2 Humble ABI
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  echo "[WARN] Active Conda environment detected ($CONDA_PREFIX); sanitizing PATH/PYTHON* for ROS 2 Humble compatibility."
  export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
  unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PYTHON_EXE PYTHONPATH PYTHONHOME
fi

if [[ ! -x /usr/bin/python3 ]]; then
  echo "[ERROR] /usr/bin/python3 not found." >&2
  exit 1
fi
PY_VER="$(/usr/bin/python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "[INFO] System Python: /usr/bin/python3 ($PY_VER)"
if [[ "$PY_VER" != "3.10" ]]; then
  echo "[WARN] Expected Python 3.10 on Ubuntu 22.04 + ROS 2 Humble, detected $PY_VER."
fi

if [[ ! -f /opt/ros/humble/setup.bash ]]; then
  echo "[WARN] /opt/ros/humble/setup.bash not found. Simulation & FR3 control still work, but RH5DG2 ROS 2 driver requires ROS 2 Humble."
fi

# 1. System libraries (venv, OpenGL/EGL for MuJoCo, ffmpeg for demo recording, optional RealSense ROS 2)
if [[ "$SKIP_APT" -eq 0 ]]; then
  echo "[1/5] Installing Ubuntu 22.04 system dependencies..."
  sudo apt-get update
  sudo apt-get install -y \
    python3-venv \
    python3-pip \
    python3-dev \
    git \
    ffmpeg \
    libegl1 \
    libgl1 \
    libglfw3 \
    libosmesa6 \
    libglib2.0-0
  if [[ -f /opt/ros/humble/setup.bash ]]; then
    echo "[1b/5] Installing ROS 2 Humble RealSense camera package (best-effort)..."
    sudo apt-get install -y ros-humble-realsense2-camera ros-humble-realsense2-description || \
      echo "[WARN] ros-humble-realsense2-camera not available in apt cache; install manually if using D455 via ROS 2."
  fi
else
  echo "[1/5] Skipping apt-get (--skip-apt)."
fi

# 2. Optional: clone & setup sibling ws_rh5dg2 workspace
if [[ "$WITH_RH5DG2" -eq 1 ]]; then
  echo "[2/5] Setting up sibling ws_rh5dg2 at $WS_RH5DG2_DEFAULT..."
  if [[ ! -d "$WS_RH5DG2_DEFAULT/.git" ]]; then
    git clone https://github.com/jarhray/ws_rh5dg2.git "$WS_RH5DG2_DEFAULT"
  else
    echo "[INFO] $WS_RH5DG2_DEFAULT already exists; skipping clone."
  fi
  if [[ -x "$WS_RH5DG2_DEFAULT/scripts/setup_ubuntu22_humble.sh" ]]; then
    if [[ "$SKIP_APT" -eq 1 ]]; then
      "$WS_RH5DG2_DEFAULT/scripts/setup_ubuntu22_humble.sh" --skip-apt
    else
      "$WS_RH5DG2_DEFAULT/scripts/setup_ubuntu22_humble.sh"
    fi
  fi
else
  echo "[2/5] Skipping ws_rh5dg2 clone (pass --with-rh5dg2 to auto-clone & build ../ws_rh5dg2)."
fi

# 3. Create Python 3.10 venv inheriting ROS 2 Humble system site-packages!
echo "[3/5] Creating Python 3.10 virtualenv (--system-site-packages) at $VENV_DIR..."
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  /usr/bin/python3 -m venv --system-site-packages "$VENV_DIR"
fi
"$VENV_DIR/bin/python" -m pip install --upgrade "pip>=23" wheel setuptools

# 4. Install PyTorch + Sim-to-Real + franky-control dependencies
echo "[4/5] Installing PyTorch, MuJoCo, franky-control, and scientific stack..."
if [[ "$USE_CUDA" -eq 1 ]]; then
  "$VENV_DIR/bin/pip" install "torch>=2.1.0"
else
  # CPU PyTorch wheel is ~180 MB (vs 3.2 GB CUDA), <0.3 ms inference, and safe on RT-kernel Franka control PCs!
  "$VENV_DIR/bin/pip" install "torch>=2.1.0" --index-url https://download.pytorch.org/whl/cpu
fi

"$VENV_DIR/bin/pip" install -r "$REPO_DIR/requirements.txt"
# Re-assert numpy<2.0 in case any transitive wheel tried to bump numpy to 2.x
"$VENV_DIR/bin/pip" install "numpy>=1.24,<2.0"
# Install this repo in editable mode (no-deps since deps are already resolved above)
"$VENV_DIR/bin/pip" install --no-build-isolation --no-deps -e "$REPO_DIR"

# 5. Offline verification (imports, franky.Affine, bundled URDF/STL, checkpoint, IK, optional ROS 2)
echo "[5/5] Running offline preflight verification..."
chmod +x "$REPO_DIR/scripts/launch_real_workcell.sh" "$REPO_DIR/scripts/test_all.sh" "$REPO_DIR/scripts/preflight_real_check.py"

(
  if [[ -f /opt/ros/humble/setup.bash ]]; then
    source /opt/ros/humble/setup.bash
  fi
  for ws_cand in "${WS_RH5DG2_DIR:-}" "$WS_RH5DG2_DEFAULT" "$HOME/ws_rh5dg2"; do
    if [[ -n "$ws_cand" && -f "$ws_cand/install/setup.bash" ]]; then
      source "$ws_cand/install/setup.bash"
      break
    fi
  done
  "$VENV_DIR/bin/python" "$REPO_DIR/scripts/preflight_real_check.py" --offline
)

if [[ "$SKIP_TEST" -eq 0 ]]; then
  echo "[5b/5] Running quick offline Sim-to-Real contract tests (IK, RH5DG2 limits, dry-run)..."
  CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    "$VENV_DIR/bin/python" -m unittest \
    bottle_squeeze_research.fr3_sim2real.tests.test_sim2real_pipeline.TestFR3RH5DG2Sim2Real.test_01_fr3_l_corner_ik_and_franky_affine \
    bottle_squeeze_research.fr3_sim2real.tests.test_sim2real_pipeline.TestFR3RH5DG2Sim2Real.test_02_rh5dg2_hardware_limits_zero_clamping \
    bottle_squeeze_research.fr3_sim2real.tests.test_sim2real_pipeline.TestFR3RH5DG2Sim2Real.test_07_dry_run_table_upright_full_hardware_contract -v
fi

echo ""
echo "=================================================================="
echo " [OK] bottle_squeeze environment is 100% ready on Ubuntu 22.04!"
echo ""
echo " Quick real-robot runbook:"
echo "   1. Terminal 1 (RH5DG2 right hand):"
echo "        source /opt/ros/humble/setup.bash && source ~/ws_rh5dg2/install/setup.bash"
echo "        ros2 launch rh5dg2_bringup hand.launch.py side:=right port:=/dev/ttyUSB0 enable_write:=true"
echo "   2. Terminal 2 (RealSense D455 aligned depth):"
echo "        source /opt/ros/humble/setup.bash"
echo "        ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true"
echo "   3. Terminal 3 (Read-only hardware preflight, ZERO motion):"
echo "        cd $REPO_DIR"
echo "        ./scripts/launch_real_workcell.sh preflight --fr3-ip 172.16.0.2"
echo "   4. Terminal 3 (Real robot deployment, low dynamics first!):"
echo "        ./scripts/launch_real_workcell.sh live --fr3-ip 172.16.0.2 --dynamics 0.05 --return-bottle"
echo "=================================================================="
