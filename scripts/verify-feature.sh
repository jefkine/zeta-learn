#!/usr/bin/env bash
# Verify one task: acceptance lock, acceptance tests, held-out evals (if the task has any),
# verifier gap tests (if any), unit, integration, regression, and optionally e2e.
# Usage: scripts/verify-feature.sh <TASK> [--e2e]
# Exit: 0 all passed, 1 something failed, 3 something not executed / lock missing.
T="${1:?usage: verify-feature.sh <TASK> [--e2e]}"; shift
export TASK="${TASK:-$T}"
source "$(dirname "$0")/lib/common.sh"
validate_task_id "$T"
WITH_E2E=0; for a in "$@"; do [ "$a" = "--e2e" ] && WITH_E2E=1; done

echo "${C_B}== [acceptance-lock]${C_0}"
"$PYTHON" scripts/lib/acceptance_lock.py check "$T"; lrc=$?
case $lrc in 0) ls=PASSED;; 3) ls=NOT_EXECUTED;; *) ls=FAILED;; esac
record acceptance-lock "$ls" "$lrc" "acceptance_lock.py check $T" "docs/specifications/$T.lock"

run_suite acceptance "$(task_cmd "$ACCEPTANCE_CMD" "$T")" "tests/acceptance/$T"
# A task with an `eval` criterion is incomplete until its held-out evals have run.
has_evals "$T" && run_evals "$T" holdout
if [ -d "tests/verification/$T" ]; then
  run_suite verification "$(task_cmd "$VERIFICATION_CMD" "$T")" "tests/verification/$T"
fi
run_suite unit "$UNIT_CMD" tests/unit
run_suite integration "$INTEGRATION_CMD" tests/integration
run_suite regression "$REGRESSION_CMD" tests/regression tests/unit tests/integration
[ $WITH_E2E -eq 1 ] && run_suite e2e "$E2E_CMD" tests/e2e

print_summary
echo "Evidence: .work/$T/evidence/summary.jsonl"
exit "$OVERALL_RC"
