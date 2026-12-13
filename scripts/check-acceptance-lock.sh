#!/usr/bin/env bash
# Check that a task's spec and acceptance tests are unchanged since a human approved them.
# Usage: scripts/check-acceptance-lock.sh <TASK|--all>
# Exit: 0 ok, 1 tampered, 3 lock missing.
cd "$(dirname "$0")/.." || exit 2
exec "${PYTHON:-python3}" scripts/lib/acceptance_lock.py check "${1:?usage: check-acceptance-lock.sh <TASK|--all>}"
