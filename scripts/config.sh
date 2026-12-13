# shellcheck shell=bash
# Suite commands. Override per project, or per run through environment variables.
# `{TASK}` is replaced with the task ID.
#
# Defaults assume Python + pytest (+ pytest-playwright for e2e). For a Node project, e.g.:
#   UNIT_CMD="npx vitest run tests/unit"
#   E2E_CMD="npx playwright test tests/e2e"
#   EMPTY_EXIT_CODES=""   (empty suites are still caught by TEST_FILE_REGEX)

# Python used for test suites: $PYTHON if set, else the project's virtualenv (.venv, venv,
# or an activated $VIRTUAL_ENV), else python3. Scripts run from the project root.
if [ -z "${PYTHON:-}" ]; then
  for _cand in "$PWD/.venv/bin/python" "$PWD/venv/bin/python" "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}"; do
    if [ -n "$_cand" ] && [ -x "$_cand" ]; then PYTHON="$_cand"; break; fi
  done
  PYTHON="${PYTHON:-python3}"
  unset _cand
fi

UNIT_CMD="${UNIT_CMD:-$PYTHON -m pytest tests/unit -q}"
INTEGRATION_CMD="${INTEGRATION_CMD:-$PYTHON -m pytest tests/integration -q}"
# Regression = the bug-reproduction suite PLUS the previously passing unit and integration suites, on the
# default configuration; then the unit and regression suites again in the three other configurations
# (numpy with automatic differentiation, torch, torch with automatic differentiation). The runs are
# chained with &&, so the first failing configuration fails the suite; its name is echoed before it.
_RU="$PYTHON -m pytest tests/regression tests/unit -q"
REGRESSION_CMD="${REGRESSION_CMD:-$PYTHON -m pytest tests/regression tests/unit tests/integration tests/test_conv_pool.py -q \
  && echo '== numpy, auto' && ZTLEARN_DIFF=auto $_RU \
  && echo '== torch, manual' && ZTLEARN_BACKEND=torch $_RU \
  && echo '== torch, auto' && ZTLEARN_BACKEND=torch ZTLEARN_DIFF=auto $_RU}"
unset _RU
E2E_CMD="${E2E_CMD:-$PYTHON -m pytest tests/e2e -q}"
: "${ACCEPTANCE_CMD:=$PYTHON -m pytest tests/acceptance/"{TASK}" -q}"
ACCEPTANCE_ALL_CMD="${ACCEPTANCE_ALL_CMD:-$PYTHON -m pytest tests/acceptance -q}"
: "${VERIFICATION_CMD:=$PYTHON -m pytest tests/verification/"{TASK}" -q}"
HARNESS_CMD="${HARNESS_CMD:-$PYTHON -m pytest tests/harness -q}"
# Evals for criteria with test type `eval`. The runner appends `--holdout --cases-out <file>`
# for the held-out split; a replacement runner must accept both and exit 0 (passed),
# 1 (failed) or 3 (not executed: no model, too few cases).
: "${EVAL_CMD:=$PYTHON -m evalkit run tests/acceptance/"{TASK}"/evals --spec docs/specifications/"{TASK}".md}"

# Exit codes meaning "no tests were collected" (pytest: 5). These are reported as
# NOT_EXECUTED, never as PASSED.
EMPTY_EXIT_CODES="${EMPTY_EXIT_CODES:-5}"

# Files that count as tests, used to detect empty suites before running them.
TEST_FILE_REGEX="${TEST_FILE_REGEX:-(^|/)(test_[^/]*\.py|[^/]*_test\.py|[^/]*\.(test|spec)\.(ts|tsx|js|jsx|mjs))$}"

# Base for the verifier's diff. Empty = auto (merge-base with origin/main, main or master; else HEAD).
BASE_REF="${BASE_REF:-}"
