#!/usr/bin/env bash
# Evals for one task (criteria with test type `eval`).
# Usage: scripts/test-evals.sh <TASK> [--holdout]
#   default     the development cases; failing cases are listed
#   --holdout   the held-out cases; aggregates only. This is the run that decides the verdict.
# Exit: 0 passed, 1 failed, 3 not executed (no model, too few cases, nothing defined).
T="${1:?usage: test-evals.sh <TASK> [--holdout]}"; shift
export TASK="${TASK:-$T}"
source "$(dirname "$0")/lib/common.sh"
validate_task_id "$T"
SPLIT=dev; for a in "$@"; do [ "$a" = "--holdout" ] && SPLIT=holdout; done
run_evals "$T" "$SPLIT"; exit $?
