#!/usr/bin/env bash
# Acceptance tests for one task. Usage: scripts/test-acceptance.sh <TASK>
T="${1:?usage: test-acceptance.sh <TASK>}"
export TASK="${TASK:-$T}"
source "$(dirname "$0")/lib/common.sh"
validate_task_id "$T"
run_suite "acceptance" "$(task_cmd "$ACCEPTANCE_CMD" "$T")" "tests/acceptance/$T"; exit $?
