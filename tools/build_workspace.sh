#!/usr/bin/env bash
# Build the seven-package simulation + non-armable shadow closure. No node starts.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/clean_path.sh"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ROS_SETUP="${FULLRACING_ROS_SETUP:-/opt/ros/foxy/setup.bash}"
SOURCE_KEY="$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo uncommitted)"
GENERATED="$ROOT/runtime_generated/simulation-$SOURCE_KEY"
BUILD="$GENERATED/build"
INSTALL="$GENERATED/install"
LOG="$GENERATED/log"
ACTIVE_LINK="$ROOT/runtime_generated/simulation"

PACKAGE_ROOTS=(
  "$ROOT/src/slash_navigation/vda_rhp_msgs"
  "$ROOT/src/slash_navigation/vda_rhp_core"
  "$ROOT/src/slash_navigation/vda_rhp_planner"
  "$ROOT/src/slash_navigation/spaceracing_2026"
  "$ROOT/src/slash_sim/f1tenth_gym_ros_bridge"
  "$ROOT/src/slash_sim/vda_rhp_benchmark"
  "$ROOT/src/fullracing_bringup"
)
PACKAGE_NAMES=(
  vda_rhp_msgs
  vda_rhp_core
  vda_rhp_planner
  spaceracing_2026
  f1tenth_gym_ros_bridge
  vda_rhp_benchmark
  fullracing_bringup
)

[[ -f "$ROS_SETUP" ]] || {
  echo "missing ROS setup: $ROS_SETUP" >&2
  exit 2
}
for package_root in "${PACKAGE_ROOTS[@]}"; do
  [[ -f "$package_root/package.xml" ]] || {
    echo "missing simulation package: $package_root" >&2
    exit 2
  }
done

mkdir -p "$BUILD" "$INSTALL" "$LOG"
discovered="$(colcon list --base-paths "${PACKAGE_ROOTS[@]}" --names-only | LC_ALL=C sort)"
expected="$(printf '%s\n' "${PACKAGE_NAMES[@]}" | LC_ALL=C sort)"
[[ "$discovered" == "$expected" ]] || {
  echo "unexpected simulation package set" >&2
  diff -u <(printf '%s\n' "$expected") <(printf '%s\n' "$discovered") || true
  exit 2
}

unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH
unset LD_LIBRARY_PATH PKG_CONFIG_PATH
set +u
# shellcheck disable=SC1090
source "$ROS_SETUP"
set -u
export PYTHONDONTWRITEBYTECODE=1

colcon --log-base "$LOG" build \
  --base-paths "${PACKAGE_ROOTS[@]}" \
  --packages-select "${PACKAGE_NAMES[@]}" \
  --build-base "$BUILD" \
  --install-base "$INSTALL" \
  --symlink-install \
  --event-handlers console_direct+

mkdir -p "$ROOT/runtime_generated"
if [[ -L "$ACTIVE_LINK" ]]; then
  unlink "$ACTIVE_LINK"
elif [[ -e "$ACTIVE_LINK" ]]; then
  echo "legacy non-symlink overlay exists at $ACTIVE_LINK; refusing to replace it" >&2
  exit 3
fi
ln -s "$(basename "$GENERATED")" "$ACTIVE_LINK"

printf 'FULLRACING simulation overlay: %s\n' "$INSTALL"
printf 'Build complete. No ROS node, VESC, Livox, or actuator was started.\n'
