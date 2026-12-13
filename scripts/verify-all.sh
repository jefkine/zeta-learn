#!/usr/bin/env bash
# Full verification: every acceptance lock + every suite. Use before releases and in CI.
# Usage: scripts/verify-all.sh [--e2e]
export TASK="${TASK:-all}"
source "$(dirname "$0")/lib/common.sh"
WITH_E2E=0; for a in "$@"; do [ "$a" = "--e2e" ] && WITH_E2E=1; done

echo "${C_B}== [acceptance-locks]${C_0}"
"$PYTHON" scripts/lib/acceptance_lock.py check --all; lrc=$?
case $lrc in 0) ls=PASSED;; 3) ls=NOT_EXECUTED;; *) ls=FAILED;; esac
record acceptance-locks "$ls" "$lrc" "acceptance_lock.py check --all" "docs/specifications/"

run_suite harness "$HARNESS_CMD" tests/harness
run_suite unit "$UNIT_CMD" tests/unit
run_suite integration "$INTEGRATION_CMD" tests/integration
run_suite regression "$REGRESSION_CMD" tests/regression tests/unit tests/integration
run_suite acceptance "$ACCEPTANCE_ALL_CMD" tests/acceptance
[ $WITH_E2E -eq 1 ] && run_suite e2e "$E2E_CMD" tests/e2e

print_summary
exit "$OVERALL_RC"
