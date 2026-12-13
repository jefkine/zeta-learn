#!/usr/bin/env bash
# Regression: bug reproductions + previously passing unit/integration suites.
source "$(dirname "$0")/lib/common.sh"
run_suite regression "$REGRESSION_CMD" tests/regression tests/unit tests/integration; exit $?
