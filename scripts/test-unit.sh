#!/usr/bin/env bash
# Unit suite. Usage: TASK=<TASK> scripts/test-unit.sh
source "$(dirname "$0")/lib/common.sh"
run_suite unit "$UNIT_CMD" tests/unit; exit $?
