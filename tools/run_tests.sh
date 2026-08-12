#!/usr/bin/env bash
# Run the supported Battle/v9 simulation and non-armable shadow contract surface.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/clean_path.sh"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ROS_SETUP="${FULLRACING_ROS_SETUP:-/opt/ros/foxy/setup.bash}"
F110_ROOT="${FULLRACING_F110_ROOT:-$ROOT/.deps/f1tenth_gym}"
MAP_ROOT="${FULLRACING_MAP_ROOT:-$ROOT/.deps/simple_f1tenth_drl/maps}"
OVERLAY="$ROOT/runtime_generated/simulation/install"

bash "$ROOT/tools/verify_overlay.sh"
[[ -f "$ROS_SETUP" && -f "$OVERLAY/local_setup.bash" ]] || {
  echo "simulation overlay is unavailable; run ./fullracing build first" >&2
  exit 2
}
FULLRACING_F110_ROOT="$F110_ROOT" FULLRACING_MAP_ROOT="$MAP_ROOT" \
  python3 "$ROOT/tools/check_environment.py"

unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH
unset LD_LIBRARY_PATH PKG_CONFIG_PATH
set +u
# shellcheck disable=SC1090
source "$ROS_SETUP"
# shellcheck disable=SC1090
source "$OVERLAY/local_setup.bash"
set -u
export PYTHONDONTWRITEBYTECODE=1
export FULLRACING_MAP_ROOT="$MAP_ROOT"
export PYTHONPATH="$F110_ROOT/gym:${PYTHONPATH:-}"

cd "$ROOT"
python3 -m pytest -q \
  src/slash_navigation/vda_rhp_msgs/test \
  src/slash_navigation/vda_rhp_core/test \
  src/slash_navigation/vda_rhp_planner/test \
  src/slash_navigation/spaceracing_2026/test \
  src/slash_sim/f1tenth_gym_ros_bridge/test \
  src/slash_sim/vda_rhp_benchmark/test \
  src/fullracing_bringup/test \
  tests
