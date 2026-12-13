#!/usr/bin/env bash
# End-to-end suite (browser automation). Usage: TASK=<TASK> scripts/test-e2e.sh
# Requires the app to be running or started by the test fixtures; see docs/architecture/.
source "$(dirname "$0")/lib/common.sh"
run_suite e2e "$E2E_CMD" tests/e2e; exit $?
