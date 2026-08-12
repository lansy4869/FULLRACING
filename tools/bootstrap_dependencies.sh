#!/usr/bin/env bash
# Fetch exact external simulation commits into .deps and verify their identity.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/clean_path.sh"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
DEPS="$ROOT/.deps"
F110_TARGET="$DEPS/f1tenth_gym"
MAP_TARGET="$DEPS/simple_f1tenth_drl"
F110_SOURCE="${FULLRACING_F110_SOURCE:-https://github.com/f1tenth/f1tenth_gym}"
MAP_SOURCE="${FULLRACING_MAP_SOURCE:-https://github.com/BDEvan5/simple_f1tenth_drl}"
F110_COMMIT=4fdb9c7e6fb7c701290f4dc18377d07c1681724f
MAP_COMMIT=aa56651018ca70e0d9876f65ddea0ba58184cb6a
VERIFY_ONLY=0
INSTALL_PYTHON=0

usage() {
  cat >&2 <<'EOF'
usage: tools/bootstrap_dependencies.sh [--verify-only] [--install-python]

FULLRACING_F110_SOURCE and FULLRACING_MAP_SOURCE may point at trusted local
Git mirrors. Existing dependency directories are never reset or overwritten.
EOF
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --verify-only) VERIFY_ONLY=1; shift ;;
    --install-python) INSTALL_PYTHON=1; shift ;;
    *) usage ;;
  esac
done

clone_exact() {
  local source="$1"
  local target="$2"
  local commit="$3"
  local label="$4"
  if [[ -e "$target" || -L "$target" ]]; then
    [[ -d "$target/.git" ]] || {
      echo "$label target exists but is not a Git checkout: $target" >&2
      exit 3
    }
    local observed
    observed="$(git -C "$target" rev-parse HEAD)"
    [[ "$observed" == "$commit" ]] || {
      echo "$label target is at $observed, expected $commit; refusing to change it" >&2
      exit 3
    }
    return
  fi
  [[ "$VERIFY_ONLY" -eq 0 ]] || {
    echo "missing $label dependency: $target" >&2
    exit 3
  }
  git clone --no-checkout "$source" "$target"
  git -C "$target" checkout --detach "$commit"
}

mkdir -p "$DEPS"
clone_exact "$F110_SOURCE" "$F110_TARGET" "$F110_COMMIT" f1tenth_gym
clone_exact "$MAP_SOURCE" "$MAP_TARGET" "$MAP_COMMIT" simple_f1tenth_drl

if [[ "$INSTALL_PYTHON" -eq 1 ]]; then
  python3 -m pip install -r "$ROOT/requirements-sim.txt"
fi

FULLRACING_F110_ROOT="$F110_TARGET" \
FULLRACING_MAP_ROOT="$MAP_TARGET/maps" \
  python3 "$ROOT/tools/check_environment.py"
