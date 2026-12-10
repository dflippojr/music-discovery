#!/usr/bin/env bash
# Hashed lockfiles (#253), in financial-planner's layout. pyproject.toml stays
# the hand-edited input and keeps its ranges, so the package still installs as
# a library. These are generated from it:
#
#   requirements.lock      the runtime dependencies.
#   requirements-dev.lock  the same pins plus the `dev` extra; install it with
#                          pip install --require-hashes -r requirements-dev.lock
#                          then pip install --no-deps -e .
#
# Both are wheels only and cover every platform on Python 3.12, so the Linux
# and Windows `test` legs share one file. The `audio` extra is left out: CI
# does not install it. An existing pin stays unless its input moved, so a run
# after an unrelated PyPI release changes nothing. To move a transitive pin,
# add --upgrade-package NAME to the compile arguments for one run. Needs uv,
# which the `dev` extra installs.
#
# Usage: bash scripts/lock.sh           regenerate after editing pyproject.toml
#        bash scripts/lock.sh --check   fail if a lock is out of date (CI)
set -euo pipefail

python_bin="${PYTHON:-python}"
cd "$(dirname "$0")/.."

compile_lock() {
  local output="$1"
  shift
  "$python_bin" -m uv pip compile pyproject.toml "$@" --output-file "$output" \
    --universal --python-version 3.12 --generate-hashes --only-binary :all: \
    --custom-compile-command "bash scripts/lock.sh" --quiet
}

if [ "${1:-}" != "--check" ]; then
  compile_lock requirements.lock
  compile_lock requirements-dev.lock --extra dev --constraint requirements.lock
  exit 0
fi

status=0
allowed_line='^[[:space:]]*#|^[[:space:]]+--hash=sha256:[0-9a-f]{64}( \\)?$|^[A-Za-z0-9._-]+==[^ @]+( ; [^:/@]+)? \\$'

# A package, its version and its markers. Hashes are left out: PyPI may add a
# wheel to a released version, and pip already rejects a hash that does not match.
pins() {
  grep -E '^[A-Za-z0-9]' "$1" | sed -E 's/ *\\$//'
}

scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
cp requirements.lock requirements-dev.lock "$scratch/"
compile_lock "$scratch/requirements.lock"
compile_lock "$scratch/requirements-dev.lock" --extra dev --constraint "$scratch/requirements.lock"

for lock in requirements.lock requirements-dev.lock; do
  if ! diff -u <(pins "$lock") <(pins "$scratch/$lock"); then
    echo "::error file=$lock::$lock is out of date with pyproject.toml. Run: bash scripts/lock.sh" >&2
    status=1
  fi
  # Only comments, name==version pins that go on to a hash, and hashes: so no
  # index options, includes or direct URLs.
  if grep -nvE "$allowed_line" "$lock"; then
    echo "::error file=$lock::$lock may hold only hashed name==version pins: no index options, includes or URLs." >&2
    status=1
  fi
done

exit "$status"
