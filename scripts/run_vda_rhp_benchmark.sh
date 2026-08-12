#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/../tools/clean_path.sh"

usage() {
  echo "Usage: $0 --manifest PATH --results-root PATH --entrypoint COMMAND --run-id ID --method NAME --track NAME --seed N --domain N --vehicle-domain N --ros-localhost-only 1" >&2
  exit 2
}

manifest=""
results_root=""
entrypoint=""
run_id=""
method=""
track=""
seed=""
domain=""
vehicle_domain=""
ros_localhost_only=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --manifest) manifest=${2-}; shift 2 ;;
    --results-root) results_root=${2-}; shift 2 ;;
    --entrypoint) entrypoint=${2-}; shift 2 ;;
    --run-id) run_id=${2-}; shift 2 ;;
    --method) method=${2-}; shift 2 ;;
    --track) track=${2-}; shift 2 ;;
    --seed) seed=${2-}; shift 2 ;;
    --domain) domain=${2-}; shift 2 ;;
    --vehicle-domain) vehicle_domain=${2-}; shift 2 ;;
    --ros-localhost-only) ros_localhost_only=${2-}; shift 2 ;;
    *) usage ;;
  esac
done

[[ -n "$manifest" && -f "$manifest" ]] || usage
[[ -n "$results_root" && -n "$entrypoint" ]] || usage
[[ "$entrypoint" == "vda_rhp_run_case" ]] || usage
[[ -n "$run_id" && -n "$method" && -n "$track" ]] || usage
[[ -n "$seed" && -n "$domain" && -n "$vehicle_domain" ]] || usage
[[ "$ros_localhost_only" == "1" ]] || usage

python3 - "$run_id" "$method" "$track" "$seed" "$domain" "$vehicle_domain" "$ros_localhost_only" <<'PY'
import sys

from vda_rhp_benchmark.manifest import validate_host_options


validate_host_options(
    run_id=sys.argv[1],
    method=sys.argv[2],
    track=sys.argv[3],
    seed=int(sys.argv[4]),
    ros_domain_id=int(sys.argv[5]),
    vehicle_ros_domain_id=int(sys.argv[6]),
    ros_localhost_only=sys.argv[7] == "1",
)
PY

workspace_hint=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
workspace_root=$(python3 - "$workspace_hint" <<'PY'
import sys
from pathlib import Path

from vda_rhp_benchmark.case_runner import discover_repository_root


print(discover_repository_root(Path(sys.argv[1])))
PY
)

export ROS_DOMAIN_ID="$domain"
export ROS_LOCALHOST_ONLY=1
export VDA_RHP_WORKSPACE_ROOT="$workspace_root"
export VDA_RHP_HOST_OS="$(python3 -c 'import platform; print(platform.platform())')"
export VDA_RHP_KERNEL="$(python3 -c 'import platform; print(platform.release())')"
export VDA_RHP_PYTHON_LOCK="$(python3 -m pip freeze | python3 -c 'import sys; from vda_rhp_benchmark.case_runner import sanitize_package_lock; print("\n".join(sanitize_package_lock(sys.stdin.read().splitlines())))')"
export VDA_RHP_F1TENTH_GYM_PATH="$(python3 -c 'from vda_rhp_benchmark.case_runner import resolve_module_origin; print(resolve_module_origin("f110_gym"))')"
if [[ "$VDA_RHP_F1TENTH_GYM_PATH" == "UNAVAILABLE" ]]; then
  export VDA_RHP_F1TENTH_GYM_COMMIT=UNAVAILABLE
else
  gym_dir=$(dirname "$VDA_RHP_F1TENTH_GYM_PATH")
  export VDA_RHP_F1TENTH_GYM_COMMIT="$(git -C "$gym_dir" rev-parse HEAD 2>/dev/null || echo UNAVAILABLE)"
fi
export VDA_RHP_TRACK_SHA256="$(python3 - "$manifest" <<'PY'
import sys
import yaml

from vda_rhp_benchmark.case_runner import collect_track_assets


with open(sys.argv[1], "r", encoding="utf-8") as stream:
    _, digest = collect_track_assets(yaml.safe_load(stream))
print(digest)
PY
)"
export VDA_RHP_CPU_GOVERNOR="$(python3 -c 'from vda_rhp_benchmark.case_runner import collect_cpu_governor; print(collect_cpu_governor())')"
export VDA_RHP_REPOSITORY_COMMIT="$(git -C "$workspace_root" rev-parse HEAD)"
export VDA_RHP_DIRTY_DIFF_SHA256="$(python3 - "$workspace_root" <<'PY'
import sys
from pathlib import Path

from vda_rhp_benchmark.case_runner import repository_dirty_sha256


print(repository_dirty_sha256(Path(sys.argv[1])))
PY
)"

runner_command=(ros2 run vda_rhp_benchmark "$entrypoint")
exec "${runner_command[@]}" \
  --manifest "$manifest" \
  --results-root "$results_root" \
  --run-id "$run_id" \
  --method "$method" \
  --track "$track" \
  --seed "$seed" \
  --domain "$domain" \
  --vehicle-domain "$vehicle_domain" \
  --ros-localhost-only "$ros_localhost_only"
