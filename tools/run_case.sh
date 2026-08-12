#!/usr/bin/env bash
# Run exactly one isolated Battle/v9 case and preserve its generated manifest.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/clean_path.sh"

usage() {
  echo "usage: tools/run_case.sh {mco|aut|gbr} {battle|v9} DURATION_S NEW_RESULTS_ROOT" >&2
  exit 2
}

[[ $# -eq 4 ]] || usage
TRACK="$1"
VARIANT="$2"
DURATION="$3"
REQUESTED_RESULTS="$4"
case "$TRACK" in mco|aut|gbr) ;; *) usage ;; esac
case "$VARIANT" in battle|v9) ;; *) usage ;; esac

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
ROS_SETUP="${FULLRACING_ROS_SETUP:-/opt/ros/foxy/setup.bash}"
F110_ROOT="${FULLRACING_F110_ROOT:-$ROOT/.deps/f1tenth_gym}"
MAP_ROOT="${FULLRACING_MAP_ROOT:-$ROOT/.deps/simple_f1tenth_drl/maps}"
OVERLAY="$ROOT/runtime_generated/simulation/install"
RESULTS_ROOT="$(python3 - "$REQUESTED_RESULTS" "$ROOT" <<'PY'
import sys
from pathlib import Path
requested = Path(sys.argv[1]).expanduser()
if not requested.is_absolute():
    requested = Path(sys.argv[2]) / requested
print(requested.resolve())
PY
)"

[[ ! -e "$RESULTS_ROOT" && ! -L "$RESULTS_ROOT" ]] || {
  echo "refusing to overwrite result root: $RESULTS_ROOT" >&2
  exit 4
}
for required in \
  "$ROS_SETUP" \
  "$OVERLAY/local_setup.bash" \
  "$ROOT/tools/clean_path.sh" \
  "$ROOT/tools/verify_overlay.sh" \
  "$ROOT/tools/generate_case.py" \
  "$ROOT/scripts/run_vda_rhp_benchmark.sh" \
  "$ROOT/tools/write_case_identity.py"; do
  [[ -f "$required" ]] || {
    echo "missing runtime input: $required" >&2
    exit 3
  }
done
bash "$ROOT/tools/verify_overlay.sh"

FULLRACING_F110_ROOT="$F110_ROOT" FULLRACING_MAP_ROOT="$MAP_ROOT" \
  python3 "$ROOT/tools/check_environment.py"
git -C "$ROOT" rev-parse --verify HEAD >/dev/null
[[ -z "$(git -C "$ROOT" status --porcelain=v1 --untracked-files=all)" ]] || {
  echo "formal case requires a clean committed FULLRACING worktree" >&2
  exit 3
}

TEMP_DIR="$(mktemp -d /tmp/fullracing_case.XXXXXX)"
GENERATED_MANIFEST="$TEMP_DIR/generated_case_manifest.yaml"
GENERATED_IDENTITY="$TEMP_DIR/case_source_identity.yaml"
cleanup_temp() {
  rm -f "$GENERATED_MANIFEST" "$GENERATED_IDENTITY"
  rmdir "$TEMP_DIR" 2>/dev/null || true
}
trap cleanup_temp EXIT

FULLRACING_MAP_ROOT="$MAP_ROOT" python3 "$ROOT/tools/generate_case.py" \
  --workspace "$ROOT" \
  --map-root "$MAP_ROOT" \
  --track "$TRACK" \
  --variant "$VARIANT" \
  --duration "$DURATION" \
  --output "$GENERATED_MANIFEST"

mapfile -t CASE_FIELDS < <(python3 - "$GENERATED_MANIFEST" <<'PY'
import sys
import yaml
with open(sys.argv[1], "r", encoding="utf-8") as stream:
    case = yaml.safe_load(stream)
for name in (
    "run_id", "method", "track", "seed", "ros_domain_id",
    "vehicle_ros_domain_id", "ros_localhost_only", "variant_id",
    "canonical_mco_template", "map_yaml", "map_image", "centerline_csv",
):
    value = case[name]
    if isinstance(value, bool):
        value = "1" if value else "0"
    print(value)
PY
)
[[ ${#CASE_FIELDS[@]} -eq 12 ]] || {
  echo "generated manifest identity extraction failed" >&2
  exit 3
}
RUN_ID="${CASE_FIELDS[0]}"
METHOD="${CASE_FIELDS[1]}"
MANIFEST_TRACK="${CASE_FIELDS[2]}"
SEED="${CASE_FIELDS[3]}"
DOMAIN="${CASE_FIELDS[4]}"
VEHICLE_DOMAIN="${CASE_FIELDS[5]}"
LOCALHOST_ONLY="${CASE_FIELDS[6]}"
MANIFEST_VARIANT="${CASE_FIELDS[7]}"
CANONICAL_TEMPLATE="${CASE_FIELDS[8]}"
MAP_YAML="${CASE_FIELDS[9]}"
MAP_IMAGE="${CASE_FIELDS[10]}"
CENTERLINE="${CASE_FIELDS[11]}"
[[ "$MANIFEST_TRACK" == "$TRACK" && "$MANIFEST_VARIANT" == "$VARIANT" ]] || exit 3
[[ "$LOCALHOST_ONLY" == 1 && "$DOMAIN" -ge 120 && "$DOMAIN" -le 179 ]] || exit 3

unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH
unset LD_LIBRARY_PATH PKG_CONFIG_PATH
set +u
# shellcheck disable=SC1090
source "$ROS_SETUP"
# shellcheck disable=SC1090
source "$OVERLAY/local_setup.bash"
set -u
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$F110_ROOT/gym:${PYTHONPATH:-}"

set +e
bash "$ROOT/scripts/run_vda_rhp_benchmark.sh" \
  --manifest "$GENERATED_MANIFEST" \
  --results-root "$RESULTS_ROOT" \
  --entrypoint vda_rhp_run_case \
  --run-id "$RUN_ID" \
  --method "$METHOD" \
  --track "$TRACK" \
  --seed "$SEED" \
  --domain "$DOMAIN" \
  --vehicle-domain "$VEHICLE_DOMAIN" \
  --ros-localhost-only "$LOCALHOST_ONLY"
RUN_STATUS=$?
set -e

[[ -d "$RESULTS_ROOT" ]] || {
  echo "case created no result directory" >&2
  exit 5
}
FINAL_MANIFEST="$RESULTS_ROOT/generated_case_manifest.yaml"
FINAL_IDENTITY="$RESULTS_ROOT/case_source_identity.yaml"
[[ ! -e "$FINAL_MANIFEST" && ! -L "$FINAL_MANIFEST" ]] || exit 4
[[ ! -e "$FINAL_IDENTITY" && ! -L "$FINAL_IDENTITY" ]] || exit 4
install -m 0444 "$GENERATED_MANIFEST" "$FINAL_MANIFEST"

IDENTITY_INPUTS=(
  "$FINAL_MANIFEST"
  "$CANONICAL_TEMPLATE"
  "$MAP_YAML"
  "$MAP_IMAGE"
  "$CENTERLINE"
  "$ROOT/config/dependencies.lock.yaml"
  "$ROOT/config/full_sim_matrix.yaml"
  "$ROOT/config/track_assets.sha256"
  "$ROOT/tools/generate_case.py"
  "$ROOT/tools/run_case.sh"
  "$ROOT/tools/clean_path.sh"
  "$ROOT/tools/verify_overlay.sh"
  "$ROOT/scripts/run_vda_rhp_benchmark.sh"
  "$ROOT/src/slash_navigation/vda_rhp_planner/config/vehicle.yaml"
  "$ROOT/src/slash_sim/vda_rhp_benchmark/config/bag_topics.yaml"
  "$ROOT/src/slash_sim/vda_rhp_benchmark/config/gates.yaml"
  "$ROOT/src/slash_sim/vda_rhp_benchmark/config/rosbag_qos.yaml"
)
while IFS= read -r -d '' runtime_input; do
  IDENTITY_INPUTS+=("$runtime_input")
done < <(
  find \
    "$ROOT/src/slash_sim/f1tenth_gym_ros_bridge/f1tenth_gym_ros_bridge" \
    "$ROOT/src/slash_sim/vda_rhp_benchmark/vda_rhp_benchmark" \
    -type f \( -name '*.py' -o -name '*.yaml' -o -name '*.b64' \) -print0
)
if [[ "$VARIANT" == battle ]]; then
  IDENTITY_INPUTS+=(
    "$ROOT/baselines/battle_fast2_node.py"
    "$ROOT/src/slash_sim/vda_rhp_benchmark/vda_rhp_benchmark/frozen/battle_fast2_node.py.b64"
    "$ROOT/src/slash_sim/vda_rhp_benchmark/vda_rhp_benchmark/battle_fast2_baseline_node.py"
  )
else
  IDENTITY_INPUTS+=(
    "$ROOT/src/slash_navigation/spaceracing_2026/spaceracing_2026/battle_fast2_node.py"
    "$ROOT/src/slash_navigation/spaceracing_2026/spaceracing_2026/mapless_rh_continuous_node.py"
    "$ROOT/src/slash_navigation/spaceracing_2026/spaceracing_2026/mapless_rh_local_time_gain_node.py"
    "$ROOT/src/slash_navigation/spaceracing_2026/spaceracing_2026/local_time_gain.py"
    "$ROOT/src/slash_navigation/spaceracing_2026/spaceracing_2026/continuous_safety.py"
  )
fi
python3 "$ROOT/tools/write_case_identity.py" \
  --manifest "$FINAL_MANIFEST" \
  --output "$GENERATED_IDENTITY" \
  "${IDENTITY_INPUTS[@]}"
install -m 0444 "$GENERATED_IDENTITY" "$FINAL_IDENTITY"

exit "$RUN_STATUS"
