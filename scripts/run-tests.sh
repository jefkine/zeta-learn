#!/usr/bin/env bash
# Run the zeta-learn test suites.
#
# Usage: scripts/run-tests.sh [suite] [pytest options]
#   all           every suite below (default)
#   unit          tests/unit and tests/test_conv_pool.py: the numpy backend
#   integration   tests/integration: needs PyTorch (pip install ztlearn[torch]); skipped without it
#   regression    tests/regression: one test per fixed bug
#
# Examples:
#   scripts/run-tests.sh
#   scripts/run-tests.sh unit -k dense
#   scripts/run-tests.sh integration -x
#
# Python: $PYTHON if set, else .venv/bin/python or venv/bin/python in the project, else python3.
# Install first, from the project folder:  pip install -e . pytest
set -u
cd "$(dirname "$0")/.." || exit 2

SUITE=all
case "${1:-}" in
  all|unit|integration|regression) SUITE="$1"; shift ;;
  -h|--help) sed -n '2,/^set -u$/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit 0 ;;
esac

if [ -z "${PYTHON:-}" ]; then
  PYTHON=python3
  for cand in .venv/bin/python venv/bin/python; do
    if [ -x "$cand" ]; then PYTHON="$cand"; break; fi
  done
fi
"$PYTHON" -c 'import pytest' 2>/dev/null \
  || { echo "pytest is not installed for $PYTHON. Run: $PYTHON -m pip install -e . pytest" >&2; exit 2; }
"$PYTHON" -c 'import ztlearn' 2>/dev/null \
  || { echo "ztlearn cannot be imported by $PYTHON. Run: $PYTHON -m pip install -e ." >&2; exit 2; }

case "$SUITE" in
  unit)        PATHS="tests/unit tests/test_conv_pool.py" ;;
  integration) PATHS="tests/integration" ;;
  regression)  PATHS="tests/regression" ;;
  all)         PATHS="tests/unit tests/test_conv_pool.py tests/integration tests/regression" ;;
esac
if [ "$SUITE" != unit ] && [ "$SUITE" != regression ] && ! "$PYTHON" -c 'import torch' 2>/dev/null; then
  echo "Note: PyTorch is not installed, so the tests in tests/integration are skipped."
fi

# The suites are written for the default configuration (numpy backend, manual differentiation).
unset ZTLEARN_BACKEND ZTLEARN_DIFF
export MPLBACKEND="${MPLBACKEND:-Agg}"
echo "== $SUITE: $PYTHON -m pytest $PATHS -q $*"
# shellcheck disable=SC2086
exec "$PYTHON" -m pytest $PATHS -q "$@"
