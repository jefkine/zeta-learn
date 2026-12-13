#!/usr/bin/env bash
# Scaffold a task. Usage: scripts/new-task.sh <TASK-ID> "<title>" [low|medium|high]
set -euo pipefail
cd "$(dirname "$0")/.."
T="${1:?usage: new-task.sh <TASK-ID> \"<title>\" [risk]}"; TITLE="${2:?title required}"; RISK="${3:-medium}"
[[ "$T" =~ ^[A-Z][A-Z0-9]*-[0-9]+$ ]] || { echo "Invalid task ID '$T' (e.g. FEAT-012)" >&2; exit 2; }
[[ "$RISK" =~ ^(low|medium|high)$ ]] || { echo "Risk must be low|medium|high" >&2; exit 2; }
SPEC="docs/specifications/$T.md"
[ -e "$SPEC" ] && { echo "$SPEC already exists" >&2; exit 1; }
mkdir -p docs/specifications docs/verification "tests/acceptance/$T" ".work/$T/evidence"
"${PYTHON:-python3}" - "$T" "$TITLE" "$RISK" "$SPEC" <<'PY'
import sys, datetime
t, title, risk, out = sys.argv[1:5]
s = open("docs/templates/specification.md", encoding="utf-8").read()
s = (s.replace("{{TASK}}", t).replace("{{TITLE}}", title).replace("{{RISK}}", risk)
      .replace("{{DATE}}", datetime.date.today().isoformat()))
open(out, "w", encoding="utf-8").write(s)
PY
echo "Created $SPEC, tests/acceptance/$T/, .work/$T/"
echo "Next: complete the spec → acceptance-test-author writes tests → human runs scripts/lock-acceptance.sh $T"
