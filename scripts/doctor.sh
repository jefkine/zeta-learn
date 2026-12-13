#!/usr/bin/env bash
# Diagnose the verified-delivery setup in this project. Safe to run at any time; changes nothing.
# Usage: scripts/doctor.sh           Exit: 0 = no errors (warnings allowed), 1 = errors found.
cd "$(dirname "$0")/.." || exit 1
ROOT="$PWD"
source scripts/config.sh

if [ -t 1 ]; then R=$'\e[31m'; G=$'\e[32m'; Y=$'\e[33m'; B=$'\e[1m'; N=$'\e[0m'; else R=""; G=""; Y=""; B=""; N=""; fi
ERR=0; WARN=0
ok()   { echo "  ${G}✔${N} $*"; }
warn() { echo "  ${Y}!${N} $*"; WARN=$((WARN+1)); }
bad()  { echo "  ${R}✘${N} $*"; ERR=$((ERR+1)); }
fix()  { echo "      fix: $*"; }

echo "${B}Files${N}"
for f in CLAUDE.md .claude/settings.json .claude/verified-delivery-protocol.md \
         .claude/hooks/role_guard.py .claude/hooks/approval_gate.py .claude/hooks/high-risk-patterns.txt \
         scripts/lib/common.sh scripts/lib/acceptance_lock.py docs/templates/specification.md; do
  [ -f "$f" ] || { bad "missing $f"; fix "re-run the installer: <package>/install.sh $ROOT"; }
done
n_agents=$(ls .claude/agents/*.md 2>/dev/null | wc -l)
[ "$n_agents" -ge 5 ] && ok "$n_agents agents in .claude/agents/" || { bad "expected 5 agents in .claude/agents/, found $n_agents"; fix "re-run the installer (hidden .claude/ folder was probably not copied)"; }
grep -q "@.claude/verified-delivery-protocol.md" CLAUDE.md 2>/dev/null && ok "CLAUDE.md imports the protocol" \
  || { bad "CLAUDE.md does not import .claude/verified-delivery-protocol.md"; fix "add the line: @.claude/verified-delivery-protocol.md"; }

echo "${B}Permissions${N}"
nonexec=""
for f in .claude/hooks/*.py scripts/*.sh scripts/lib/*.py; do [ -f "$f" ] && [ ! -x "$f" ] && nonexec="$nonexec $f"; done
[ -z "$nonexec" ] && ok "hooks and scripts are executable" || { bad "not executable:$nonexec"; fix "chmod +x .claude/hooks/*.py scripts/*.sh scripts/lib/*.py"; }

echo "${B}Python${N}"
if command -v python3 >/dev/null; then
  v=$(python3 -c 'import sys;print("%d.%d"%sys.version_info[:2])')
  python3 -c 'import sys;sys.exit(0 if sys.version_info>=(3,8) else 1)' && ok "python3 $v on PATH (used by hooks)" || bad "python3 $v is too old for the hooks (need ≥3.8)"
else bad "python3 not on PATH: hooks cannot run"; fix "sudo apt install python3"; fi
if "$PYTHON" -c 'import pytest' 2>/dev/null; then ok "test Python: $PYTHON (pytest $("$PYTHON" -c 'import pytest;print(pytest.__version__)'))"
else bad "pytest not available to test Python ($PYTHON)"
  fix "python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt   (Ubuntu: sudo apt install python3-venv first)"; fi

if "$PYTHON" -c 'import proofgen' 2>/dev/null; then
  if "$PYTHON" - 2>/dev/null <<'PY'
import ast
from proofgen.engine import Spec, verify
fn = ast.parse("def clamp(x: int, hi: int) -> int:\n    if x > hi:\n        return hi\n    return x").body[0]
ok = verify("clamp", {"clamp": fn}, {"clamp": Spec(["hi >= 0"], {"a": "result <= hi"})}) == {"a": None}
bad = verify("clamp", {"clamp": fn}, {"clamp": Spec([], {"a": "result < hi"})})["a"] is not None
raise SystemExit(0 if ok and bad else 1)
PY
  then ok "formal-contract prover works (proofgen $("$PYTHON" -c 'import proofgen;print(proofgen.__version__)'): proved a true clause, refuted a false one)"
  else bad "proofgen is installed but its self-check failed"; fix "$PYTHON -m pip install --force-reinstall ./scripts/lib/proofgen-pkg"; fi
  [ -x .venv-nagini/bin/nagini ] && ok "Nagini available (.venv-nagini): loops and source-level proofs" \
    || echo "    Nagini not installed: fine for decision logic; needed for loops (re-run the installer with --with-nagini)"
else warn "proofgen not installed for $PYTHON: criteria with test type 'formal' cannot be proved"
  fix "$PYTHON -m pip install -r requirements-dev.txt"; fi

if PYTHONPATH="scripts/lib/evalkit-pkg${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" - 2>/dev/null <<'PY'
from evalkit import Eval, exact, wilson
from evalkit.core import run_eval
import sys, types
m = types.ModuleType("_vd_doctor"); m.echo = lambda x: x; sys.modules["_vd_doctor"] = m
cases = [{"id": str(i), "input": i, "expected": i if i else 99} for i in range(10)]
r = run_eval("AC-0 self-check", Eval(task="_vd_doctor:echo", grader=exact(), cases="x", threshold=0.9, min_cases=5), cases, "holdout")
raise SystemExit(0 if (r["status"], r["passes"]) == ("PASSED", 9) and round(wilson(36, 40)[0], 2) == 0.77 else 1)
PY
then ok "eval runner works (scored a stub task 9/10 and applied the threshold)"
  [ -x scripts/test-evals.sh ] || { bad "scripts/test-evals.sh is not executable"; fix "chmod +x scripts/test-evals.sh"; }
else bad "eval runner self-check failed"; fix "re-run the installer with --upgrade"; fi

echo "${B}Claude Code wiring${N}"
if python3 - <<'PY'
import json, sys
s = json.load(open(".claude/settings.json"))
cmds = [h.get("command", "") for g in s.get("hooks", {}).get("PreToolUse", []) for h in g.get("hooks", [])]
missing = [n for n in ("role_guard.py", "approval_gate.py") if not any(n in c for c in cmds)]
if missing:
    print("missing hooks: " + ", ".join(missing)); sys.exit(1)
PY
then ok ".claude/settings.json registers role_guard and approval_gate"
else bad ".claude/settings.json is invalid or does not register both hooks"; fix "re-run the installer; it merges settings.json"; fi
[ -f .claude/settings.local.json ] && grep -q '"disableAllHooks"[[:space:]]*:[[:space:]]*true' .claude/settings.local.json \
  && bad ".claude/settings.local.json disables all hooks"
command -v claude >/dev/null && ok "claude CLI found ($(claude --version 2>/dev/null | head -1))" || warn "claude CLI not on PATH (needed to use the agents)"

echo "${B}Hook behaviour (smoke tests)${N}"
smoke() {  # smoke <hook> <expected decision|none> <json>
  local out dec
  out=$(printf '%s' "$3" | CLAUDE_PROJECT_DIR="$ROOT" ".claude/hooks/$1" 2>&1); local rc=$?
  dec=$(printf '%s' "$out" | python3 -c 'import sys,json
try: print(json.load(sys.stdin)["hookSpecificOutput"]["permissionDecision"])
except Exception: print("none")' 2>/dev/null)
  [ $rc -eq 0 ] && [ "$dec" = "$2" ]
}
J() { printf '{"hook_event_name":"PreToolUse","cwd":"%s","agent_type":"%s","tool_name":"%s","tool_input":%s}' "$ROOT" "$1" "$2" "$3"; }
smoke role_guard.py deny "$(J implementer Write '{"file_path":"tests/acceptance/X-1/t.py","content":""}')" \
  && ok "implementer blocked from acceptance tests" || bad "role_guard did not block implementer → tests/acceptance"
smoke role_guard.py none "$(J implementer Write '{"file_path":"src/app.py","content":""}')" \
  && ok "implementer allowed in src/" || bad "role_guard wrongly blocked implementer → src/"
smoke role_guard.py deny "$(J independent-verifier Read '{"file_path":".work/X-1/implementation-report.md"}')" \
  && ok "verifier blocked from implementer report" || bad "role_guard did not isolate the verifier"
smoke approval_gate.py ask "$(J "" Bash '{"command":"kubectl apply -f k8s/"}')" \
  && ok "approval gate asks before kubectl apply" || bad "approval_gate did not trigger"

echo "${B}Repository${N}"
if git rev-parse --git-dir >/dev/null 2>&1; then ok "git repository"
  git rev-parse --verify -q HEAD >/dev/null || warn "no commits yet; the verifier diff needs a base commit"
  [ -n "$(git status --porcelain -- .claude 2>/dev/null)" ] && warn ".claude/ has uncommitted changes; commit it so CI and teammates get the guardrails"
else warn "not a git repository; the verifier's diff and CI need git"; fix "git init && git add -A && git commit -m 'Add verified-delivery'"; fi
grep -q "@your-handle" .github/CODEOWNERS 2>/dev/null && warn ".github/CODEOWNERS still has @your-handle"
[ -n "$(find tests/unit tests/integration -type f 2>/dev/null | grep -E "$TEST_FILE_REGEX" | head -1)" ] \
  || warn "no unit/integration tests yet; verify-all reports INCOMPLETE until you add some (expected)"

echo
if [ $ERR -gt 0 ]; then echo "${R}${B}$ERR error(s), $WARN warning(s).${N}"; exit 1; fi
echo "${G}${B}Ready.${N} $WARN warning(s). Start with: claude --agent orchestrator"
