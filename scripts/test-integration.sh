#!/usr/bin/env bash
# Integration suite. Usage: TASK=<TASK> scripts/test-integration.sh
source "$(dirname "$0")/lib/common.sh"
run_suite integration "$INTEGRATION_CMD" tests/integration; exit $?
