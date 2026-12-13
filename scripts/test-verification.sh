#!/usr/bin/env bash
# The independent verifier's own gap tests. Usage: scripts/test-verification.sh <TASK>
T="${1:?usage: test-verification.sh <TASK>}"
export TASK="${TASK:-$T}"
source "$(dirname "$0")/lib/common.sh"
validate_task_id "$T"
run_suite "verification" "$(task_cmd "$VERIFICATION_CMD" "$T")" "tests/verification/$T"; exit $?
