#!/usr/bin/env bash
# HUMAN GATE A. Record that you have reviewed and approved a task's spec + acceptance tests.
# Must be run by a person in an interactive terminal; it refuses to run non-interactively
# (which is how agents run commands). Usage: scripts/lock-acceptance.sh <TASK>
set -euo pipefail
cd "$(dirname "$0")/.."
T="${1:?usage: lock-acceptance.sh <TASK>}"
if [ ! -t 0 ] || [ ! -t 1 ]; then
  echo "Refusing: lock-acceptance.sh must be run by a human in an interactive terminal." >&2
  exit 2
fi
SPEC="docs/specifications/$T.md"
[ -f "$SPEC" ] || { echo "No spec at $SPEC" >&2; exit 2; }
echo "You are approving the specification and acceptance tests for $T:"
echo "  $SPEC"
find "tests/acceptance/$T" -type f -not -path '*/__pycache__/*' 2>/dev/null | sed 's/^/  /' || true
if grep -q "TBD" "$SPEC"; then echo; echo "WARNING: the spec still contains 'TBD'."; fi
if [ -f "docs/specifications/$T.lock" ]; then echo; echo "NOTE: an existing lock will be replaced (criteria change after approval)."; fi
echo
read -r -p "Type the task ID to confirm you reviewed these files: " ans
[ "$ans" = "$T" ] || { echo "Not confirmed; nothing locked."; exit 1; }
who="$(git config user.name 2>/dev/null || whoami) <$(git config user.email 2>/dev/null || echo unknown)>"
exec "${PYTHON:-python3}" scripts/lib/acceptance_lock.py create "$T" --approver "$who"
