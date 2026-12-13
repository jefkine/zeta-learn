#!/usr/bin/env bash
# Build the independent verifier's ONLY input, mechanically: no implementer narrative can leak in.
# Usage: scripts/build-verifier-brief.sh <TASK>   → .work/<TASK>/verifier-brief.md
set -uo pipefail
T="${1:?usage: build-verifier-brief.sh <TASK>}"
export TASK="$T"
source "$(dirname "$0")/lib/common.sh"
validate_task_id "$T"
SPEC="docs/specifications/$T.md"
[ -f "$SPEC" ] || { echo "No spec at $SPEC" >&2; exit 2; }
OUT=".work/$T/verifier-brief.md"; mkdir -p ".work/$T"

base="$BASE_REF"
if [ -z "$base" ] && git rev-parse --git-dir >/dev/null 2>&1; then
  for cand in origin/main main origin/master master; do
    if git rev-parse --verify -q "$cand" >/dev/null; then base="$(git merge-base HEAD "$cand" 2>/dev/null || true)"; [ -n "$base" ] && break; fi
  done
  [ -z "$base" ] && base="$(git rev-parse --verify -q HEAD || true)"
fi
EXCL=(':(exclude).work' ":(exclude)docs/verification" ':(exclude)*.lock')

lock_status="$("$PYTHON" scripts/lib/acceptance_lock.py check "$T" 2>&1)"
{
  echo "# Verifier brief: $T"
  echo
  echo "Generated mechanically by scripts/build-verifier-brief.sh at $(date -u +%Y-%m-%dT%H:%M:%SZ)."
  echo "It deliberately contains no implementer reasoning, summary or claims."
  echo
  echo "## 1. Requirements (read these in full before looking at code)"
  echo "- Specification and acceptance criteria: \`$SPEC\`"
  echo "- Acceptance tests (locked): \`tests/acceptance/$T/\`"
  [ -f "tests/acceptance/$T/MANUAL.md" ] && echo "- Manual acceptance steps: \`tests/acceptance/$T/MANUAL.md\`"
  echo "- Architecture notes: \`docs/architecture/\` (if present)"
  echo
  echo "## 2. Acceptance lock"
  echo '```'; echo "$lock_status"; echo '```'
  echo
  echo "## 3. What changed"
  if [ -n "$base" ]; then
    echo "Diff base: \`$base\` (working tree, including uncommitted changes)."
    echo
    echo "Changed tracked files:"; echo '```'
    git diff --name-status "$base" -- . "${EXCL[@]}" 2>/dev/null || echo "(diff unavailable)"
    echo '```'
    echo "Untracked files:"; echo '```'
    git ls-files --others --exclude-standard -- . "${EXCL[@]}" 2>/dev/null || true
    echo '```'
    echo "Inspect with: \`git diff $base -- . ':(exclude).work'\`"
  else
    echo "No git repository or base found: the changed files could not be determined mechanically."
    echo "This limits verification; record it as an environmental limitation."
  fi
  echo
  echo "## 4. How to run things"
  echo '```bash'
  echo "TASK=$T EVIDENCE_TAG=verifier scripts/verify-feature.sh $T          # add --e2e for UI/workflow tasks"
  echo "TASK=$T EVIDENCE_TAG=verifier scripts/test-verification.sh $T        # your gap tests in tests/verification/$T/"
  echo '```'
  echo "Suite commands: \`scripts/config.sh\`. App start-up instructions: README.md / docs/architecture/."
  echo
  echo "## 5. Your outputs"
  echo "- Gap tests: \`tests/verification/$T/\`"
  echo "- Report: \`docs/verification/$T-verification.md\` (template: \`docs/templates/verification-report.md\`)"
} >"$OUT"
echo "Wrote $OUT"
