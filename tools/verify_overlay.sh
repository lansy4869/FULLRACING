#!/usr/bin/env bash
# Refuse to run evidence tooling against an overlay from another Git revision.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/clean_path.sh"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd -P)"
SOURCE_KEY="$(git -C "$ROOT" rev-parse --short=12 HEAD)"
ACTIVE="$ROOT/runtime_generated/simulation"
EXPECTED="$ROOT/runtime_generated/simulation-$SOURCE_KEY"

[[ -L "$ACTIVE" ]] || {
  echo "active simulation overlay is not a symlink; run ./fullracing build" >&2
  exit 3
}
OBSERVED="$(readlink -f "$ACTIVE")"
[[ "$OBSERVED" == "$EXPECTED" ]] || {
  echo "simulation overlay is stale: $OBSERVED (expected $EXPECTED)" >&2
  echo "run ./fullracing build for the current Git HEAD" >&2
  exit 3
}
[[ -f "$EXPECTED/install/local_setup.bash" ]] || {
  echo "current simulation overlay is incomplete; run ./fullracing build" >&2
  exit 3
}
