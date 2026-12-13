"""Self-tests for the verification harness: hooks, acceptance lock, runners.

Run with: python3 -m pytest tests/harness -q
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import re

import pytest

ROOT = Path(__file__).resolve().parents[2]

# The runner scripts pick their Python from $PYTHON, else <project>/.venv, else python3. The
# sandboxes below are throwaway folders with no .venv, so without this they would fall back
# to the system python3, which on Ubuntu and Debian has no pytest. Use the interpreter that
# is running these tests.
os.environ.setdefault("PYTHON", sys.executable)
ROLE_GUARD = ROOT / ".claude" / "hooks" / "role_guard.py"
GATE = ROOT / ".claude" / "hooks" / "approval_gate.py"


def hook(script: Path, tool: str, tool_input: dict, agent: str | None = None, env: dict | None = None):
    payload = {"hook_event_name": "PreToolUse", "cwd": str(ROOT), "tool_name": tool, "tool_input": tool_input}
    if agent:
        payload["agent_type"] = agent
    e = {**os.environ, "CLAUDE_PROJECT_DIR": str(ROOT), **(env or {})}
    r = subprocess.run([sys.executable, str(script)], input=json.dumps(payload), capture_output=True,
                       text=True, env=e)
    decision = None
    if r.stdout.strip():
        decision = json.loads(r.stdout)["hookSpecificOutput"]["permissionDecision"]
    return r.returncode, decision


def guard(tool, ti, agent=None):
    return hook(ROLE_GUARD, tool, ti, agent)


# ---------------------------------------------------------------- role_guard: file tools
@pytest.mark.parametrize("agent,path,allowed", [
    ("implementer", "src/app/auth.py", True),
    ("implementer", "tests/unit/test_auth.py", True),
    ("implementer", "tests/acceptance/FEAT-1/test_ac.py", False),
    ("implementer", "docs/specifications/FEAT-1.md", False),
    ("implementer", "tests/verification/FEAT-1/test_gap.py", False),
    ("implementer", ".claude/hooks/role_guard.py", False),
    ("implementer", "scripts/config.sh", False),
    ("implementer", "CLAUDE.md", False),
    ("orchestrator", ".claude/verified-delivery-protocol.md", False),
    ("orchestrator", ".claude/skills/verify/SKILL.md", False),
    (None, "CLAUDE.md", True),                            # the human's own session may edit it
    ("acceptance-test-author", "tests/acceptance/FEAT-1/test_ac.py", True),
    ("acceptance-test-author", "src/app/auth.py", False),
    ("independent-verifier", "tests/verification/FEAT-1/test_gap.py", True),
    ("independent-verifier", "docs/verification/FEAT-1-verification.md", True),
    ("independent-verifier", "src/app/auth.py", False),
    ("independent-verifier", "tests/acceptance/FEAT-1/test_ac.py", False),
    ("security-reviewer", "docs/verification/FEAT-1-security.md", True),
    ("security-reviewer", "src/app/auth.py", False),
    ("orchestrator", "docs/specifications/FEAT-1.md", True),
    ("orchestrator", "src/app/auth.py", False),
    # formal contracts: the test author owns contracts and wrong implementations; nobody
    # else may touch them, and no agent may touch the prover itself
    ("acceptance-test-author", "tests/acceptance/FEAT-1/test_proofs.py", True),
    ("acceptance-test-author", "tests/acceptance/FEAT-1/mutants/clamp__ignores_max.py", True),
    ("implementer", "tests/acceptance/FEAT-1/test_proofs.py", False),
    ("implementer", "tests/acceptance/FEAT-1/mutants/clamp__ignores_max.py", False),
    ("implementer", "scripts/lib/proofgen-pkg/proofgen/engine.py", False),
    ("orchestrator", "scripts/lib/proofgen-pkg/proofgen/engine.py", False),
    ("acceptance-test-author", "scripts/lib/proofgen-pkg/proofgen/api.py", False),
    ("independent-verifier", "scripts/lib/proofgen-pkg/proofgen/api.py", False),
    # evals: the test author owns the definitions and both case files; nobody else may touch
    # them, and no agent may touch the eval runner
    ("acceptance-test-author", "tests/acceptance/FEAT-1/evals/evals.py", True),
    ("acceptance-test-author", "tests/acceptance/FEAT-1/evals/q.holdout.jsonl", True),
    ("implementer", "tests/acceptance/FEAT-1/evals/evals.py", False),
    ("implementer", "tests/acceptance/FEAT-1/evals/q.dev.jsonl", False),
    ("implementer", "scripts/lib/evalkit-pkg/evalkit/core.py", False),
    ("orchestrator", "scripts/lib/evalkit-pkg/evalkit/graders.py", False),
    ("acceptance-test-author", "scripts/lib/evalkit-pkg/evalkit/core.py", False),
    ("orchestrator", "tests/unit/test_x.py", False),
    (None, "src/app/auth.py", True),                      # plain human-driven session
    (None, "docs/specifications/FEAT-1.lock", False),     # nobody writes locks via Claude
    ("orchestrator", "docs/specifications/FEAT-1.lock", False),
])
def test_write_policy(agent, path, allowed):
    rc, decision = guard("Write", {"file_path": str(ROOT / path), "content": "x"}, agent)
    assert rc == 0
    assert (decision is None) == allowed, (agent, path, decision)


def test_relative_and_traversal_paths_are_normalised():
    _, d = guard("Edit", {"file_path": "src/../tests/acceptance/FEAT-1/t.py"}, "implementer")
    assert d == "deny"


@pytest.mark.parametrize("agent,tool,ti,allowed", [
    ("independent-verifier", "Read", {"file_path": ".work/FEAT-1/implementation-report.md"}, False),
    ("independent-verifier", "Grep", {"pattern": "x", "path": ".work/FEAT-1/implementation-report.md"}, False),
    ("independent-verifier", "Read", {"file_path": "/home/u/.claude/projects/p/s.jsonl"}, False),
    ("independent-verifier", "Read", {"file_path": "docs/specifications/FEAT-1.md"}, True),
    ("independent-verifier", "Read", {"file_path": ".work/FEAT-1/verifier-brief.md"}, True),
    ("security-reviewer", "Read", {"file_path": ".work/FEAT-1/implementation-report.md"}, False),
    ("orchestrator", "Read", {"file_path": ".work/FEAT-1/implementation-report.md"}, True),
    ("independent-verifier", "Grep", {"pattern": "confident", "path": ".work"}, False),
    ("independent-verifier", "Grep", {"pattern": "x", "path": ".work/FEAT-1"}, False),
    ("independent-verifier", "Glob", {"pattern": "**/*.md", "path": ".work/FEAT-1"}, False),
    ("independent-verifier", "Read", {"file_path": ".work/FEAT-1/evidence/summary.jsonl"}, True),
    # held-out eval cases: hidden from the implementer, visible to the verifier and test author
    ("implementer", "Read", {"file_path": "tests/acceptance/FEAT-1/evals/q.holdout.jsonl"}, False),
    ("implementer", "Grep", {"pattern": "x", "path": "tests/acceptance/FEAT-1/evals/q.holdout.jsonl"}, False),
    ("implementer", "Read", {"file_path": ".work/FEAT-1/evidence/20260101T000000Z-run-evals-holdout-cases.jsonl"}, False),
    ("implementer", "Read", {"file_path": "tests/acceptance/FEAT-1/evals/q.dev.jsonl"}, True),
    ("implementer", "Read", {"file_path": "tests/acceptance/FEAT-1/evals/evals.py"}, True),
    ("implementer", "Read", {"file_path": ".work/FEAT-1/evidence/20260101T000000Z-run-evals.log"}, True),
    ("independent-verifier", "Read", {"file_path": "tests/acceptance/FEAT-1/evals/q.holdout.jsonl"}, True),
    ("independent-verifier", "Read", {"file_path": ".work/FEAT-1/evidence/20260101T000000Z-run-evals-holdout-cases.jsonl"}, True),
    ("acceptance-test-author", "Read", {"file_path": "tests/acceptance/FEAT-1/evals/q.holdout.jsonl"}, True),
])
def test_read_isolation(agent, tool, ti, allowed):
    _, d = guard(tool, ti, agent)
    assert (d is None) == allowed


# ---------------------------------------------------------------- role_guard: Bash heuristics
@pytest.mark.parametrize("agent,cmd,allowed", [
    ("implementer", "TASK=FEAT-1 scripts/test-unit.sh 2>&1 | tail -20", True),
    ("implementer", "python3 -m pytest tests/acceptance/FEAT-1 -q", True),
    ("implementer", "cat tests/acceptance/FEAT-1/test_ac.py", True),
    ("implementer", "sed -i 's/== 401/in (200, 401)/' tests/acceptance/FEAT-1/test_ac.py", False),
    ("implementer", "echo 'assert True' > tests/acceptance/FEAT-1/test_ac.py", False),
    ("implementer", "rm tests/acceptance/FEAT-1/test_ac.py", False),
    ("implementer", "git checkout -- tests/acceptance/FEAT-1/test_ac.py", False),
    ("implementer", "git stash", False),
    ("implementer", "git commit -m 'done, all verified'", False),
    ("implementer", "cp /tmp/x.py scripts/config.sh", False),
    ("implementer", "python3 -c \"open('tests/acceptance/FEAT-1/t.py','w').write('')\"", False),
    ("implementer", "echo hi > /tmp/scratch.txt", True),
    ("independent-verifier", "cat .work/FEAT-1/implementation-report.md", False),
    ("independent-verifier", "git diff abc123 -- . ':(exclude).work'", True),
    ("independent-verifier", "echo x >> src/app/auth.py", False),
    ("independent-verifier", "cat > tests/verification/FEAT-1/test_gap.py <<'EOF'\nx\nEOF", True),
    ("independent-verifier", "TASK=FEAT-1 EVIDENCE_TAG=verifier scripts/verify-feature.sh FEAT-1", True),
    (None, "echo deadbeef > docs/specifications/FEAT-1.lock", False),
    (None, "scripts/check-acceptance-lock.sh FEAT-1", True),
])
def test_bash_policy(agent, cmd, allowed):
    rc, d = guard("Bash", {"command": cmd}, agent)
    assert rc == 0
    assert (d is None) == allowed, (agent, cmd, d)


def test_role_guard_fails_closed_on_garbage():
    r = subprocess.run([sys.executable, str(ROLE_GUARD)], input="not json", capture_output=True, text=True)
    assert r.returncode == 2


# ---------------------------------------------------------------- approval_gate
@pytest.mark.parametrize("cmd,gated", [
    ("kubectl apply -f k8s/", True),
    ("kubectl get pods", False),
    ("argocd app sync inteliaug", True),
    ("terraform plan", False),
    ("terraform apply -auto-approve", True),
    ("alembic downgrade -1", True),
    ("alembic upgrade head", False),
    ("psql -c 'DROP TABLE users'", True),
    ("psql -c \"DELETE FROM sessions\"", True),
    ("psql -c \"DELETE FROM sessions WHERE expired\"", False),
    ("git push --force origin feat", True),
    ("git push origin main", True),
    ("git push origin feat/x", False),
    ("rm -rf build", True),
    ("scripts/lock-acceptance.sh FEAT-1", True),
    ("git commit --no-verify -m x", True),
    ("python3 -m pytest tests/unit", False),
    ("./deploy.sh production", True),
])
def test_approval_gate(cmd, gated):
    rc, d = hook(GATE, "Bash", {"command": cmd})
    assert rc == 0
    assert (d == "ask") == gated, (cmd, d)


def test_approval_gate_deny_mode():
    _, d = hook(GATE, "Bash", {"command": "kubectl delete ns prod"}, env={"CLAUDE_GATE_MODE": "deny"})
    assert d == "deny"


# ---------------------------------------------------------------- acceptance lock + runners
@pytest.fixture
def sandbox(tmp_path):
    """A throwaway copy of the harness with one task, so tests never touch the real repo."""
    for d in ("scripts", "docs/templates"):
        shutil.copytree(ROOT / d, tmp_path / d)
    (tmp_path / "pytest.ini").write_text((ROOT / "pytest.ini").read_text())
    for d in ("tests/unit", "tests/integration", "tests/regression", "docs/specifications"):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["scripts/new-task.sh", "FEAT-1", "Demo"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    (tmp_path / "tests/acceptance/FEAT-1/test_ac.py").write_text("def test_ac01():\n    assert 1 + 1 == 2\n")
    return tmp_path


def lock(sandbox, *args):
    return subprocess.run([sys.executable, "scripts/lib/acceptance_lock.py", *args], cwd=sandbox,
                          capture_output=True, text=True)


def test_lock_missing_then_ok_then_tampered(sandbox):
    assert lock(sandbox, "check", "FEAT-1").returncode == 3
    assert lock(sandbox, "create", "FEAT-1", "--approver", "Test <t@x>").returncode == 0
    assert lock(sandbox, "check", "FEAT-1").returncode == 0
    t = sandbox / "tests/acceptance/FEAT-1/test_ac.py"
    t.write_text(t.read_text().replace("== 2", "== 2 or True"))
    r = lock(sandbox, "check", "FEAT-1")
    assert r.returncode == 1 and "modified" in r.stdout


def test_lock_detects_added_and_removed_files(sandbox):
    lock(sandbox, "create", "FEAT-1", "--approver", "T")
    (sandbox / "tests/acceptance/FEAT-1/conftest.py").write_text("")
    assert "added" in lock(sandbox, "check", "FEAT-1").stdout
    (sandbox / "tests/acceptance/FEAT-1/conftest.py").unlink()
    (sandbox / "tests/acceptance/FEAT-1/test_ac.py").unlink()
    assert "removed" in lock(sandbox, "check", "FEAT-1").stdout


def test_lock_covers_formal_contracts_and_wrong_implementations(sandbox):
    """Weakening a contract clause, or deleting a wrong implementation, breaks the lock."""
    acc = sandbox / "tests/acceptance/FEAT-1"
    (acc / "mutants").mkdir()
    (acc / "test_proofs.py").write_text('CONTRACTS = {"clamp": {"ensures": {"AC-01": "result <= hi"}}}\n')
    (acc / "mutants/clamp__ignores_max.py").write_text("# witness: (9, 5)\ndef clamp(x, hi):\n    return x\n")
    out = lock(sandbox, "create", "FEAT-1", "--approver", "T").stdout
    assert "tests/acceptance/FEAT-1/test_proofs.py" in out
    assert "tests/acceptance/FEAT-1/mutants/clamp__ignores_max.py" in out
    (acc / "test_proofs.py").write_text('CONTRACTS = {"clamp": {"ensures": {}}}\n')
    r = lock(sandbox, "check", "FEAT-1")
    assert r.returncode == 1 and "modified: tests/acceptance/FEAT-1/test_proofs.py" in r.stdout
    lock(sandbox, "create", "FEAT-1", "--approver", "T")
    (acc / "mutants/clamp__ignores_max.py").unlink()
    r = lock(sandbox, "check", "FEAT-1")
    assert r.returncode == 1 and "removed: tests/acceptance/FEAT-1/mutants/clamp__ignores_max.py" in r.stdout


def test_first_task_in_a_project_without_docs_specifications(tmp_path):
    """Regression: new-task.sh and `check --all` crashed when docs/specifications/ did not exist."""
    for d in ("scripts", "docs/templates"):
        shutil.copytree(ROOT / d, tmp_path / d)
    r = lock(tmp_path, "check", "--all")
    assert r.returncode == 0 and "No task specifications" in r.stdout, r.stderr
    r = subprocess.run(["scripts/new-task.sh", "FEAT-1", "Demo"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "docs/specifications/FEAT-1.md").exists()


# ---------------------------------------------------------------- evals
@pytest.mark.parametrize("agent,cmd,allowed", [
    ("implementer", "scripts/test-evals.sh FEAT-1", True),
    ("implementer", "scripts/test-evals.sh FEAT-1 --holdout", False),
    ("implementer", "cat tests/acceptance/FEAT-1/evals/q.holdout.jsonl", False),
    ("implementer", "scripts/verify-feature.sh FEAT-1", True),
    ("independent-verifier", "scripts/test-evals.sh FEAT-1 --holdout", True),
])
def test_only_the_implementer_is_kept_from_the_held_out_split(agent, cmd, allowed):
    _, d = guard("Bash", {"command": cmd}, agent)
    assert (d is None) == allowed


@pytest.fixture
def evalbox(sandbox):
    """The sandbox plus one eval: a stub "model" that is right except on multiples of 5."""
    (sandbox / "src").mkdir()
    (sandbox / "src/__init__.py").write_text("")
    (sandbox / "src/model.py").write_text(
        "import os\n"
        "def answer(x):\n"
        "    if os.environ.get('STUB_DOWN'):\n"
        "        raise ConnectionError('connection refused')\n"
        "    return {'n': x * 2 if x % 5 else -1}\n")
    ev = sandbox / "tests/acceptance/FEAT-1/evals"
    ev.mkdir()
    (ev / "evals.py").write_text(
        "from evalkit import Eval, fields_equal\n"
        "EVALS = {'AC-02 doubles the number': Eval(task='src.model:answer', grader=fields_equal('n'),\n"
        "         cases='q', threshold=0.75, min_cases=20)}\n")
    def cases(lo, hi):
        return "".join(json.dumps({"id": f"SECRET-CASE-{i}", "input": i, "expected": {"n": i * 2}}) + "\n"
                       for i in range(lo, hi))
    (ev / "q.dev.jsonl").write_text(cases(1, 7))
    (ev / "q.holdout.jsonl").write_text(cases(101, 121))          # 20 cases, 4 multiples of 5
    spec = sandbox / "docs/specifications/FEAT-1.md"
    spec.write_text(spec.read_text() + "\n| AC-02 | doubles | MANDATORY | eval | evals/ |\n")
    return sandbox


def evals(box, *args, **env):
    return subprocess.run(["scripts/test-evals.sh", "FEAT-1", *args], cwd=box, capture_output=True, text=True,
                          env={**os.environ, "TASK": "FEAT-1", **env})


def last_row(box):
    return json.loads((box / ".work/FEAT-1/evidence/summary.jsonl").read_text().splitlines()[-1])


def test_eval_passes_on_the_held_out_split_and_records_evidence(evalbox):
    r = evals(evalbox, "--holdout")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "score 0.800 (16/20)" in r.stdout and "PASSED" in r.stdout
    row = last_row(evalbox)
    assert (row["suite"], row["status"]) == ("evals", "PASSED")
    cases = sorted((evalbox / ".work/FEAT-1/evidence").glob("*-evals-holdout-cases.jsonl"))
    lines = [json.loads(l) for l in cases[-1].read_text().splitlines()]
    assert sum("id" in l for l in lines) == 20 and lines[-1]["summary"]["passes"] == 16


def test_held_out_run_prints_aggregates_only(evalbox):
    """The implementer may see the held-out score, never the held-out cases."""
    out = evals(evalbox, "--holdout").stdout
    assert "SECRET-CASE" not in out
    log = sorted((evalbox / ".work/FEAT-1/evidence").glob("*-evals.log"))[-1].read_text()
    assert "SECRET-CASE" not in log and "holdout-cases.jsonl" in log
    assert "FAIL SECRET-CASE-5" in evals(evalbox).stdout            # development failures are listed


def test_eval_below_threshold_fails(evalbox):
    f = evalbox / "tests/acceptance/FEAT-1/evals/evals.py"
    f.write_text(f.read_text().replace("threshold=0.75", "threshold=0.90"))
    r = evals(evalbox, "--holdout")
    assert r.returncode == 1 and last_row(evalbox)["status"] == "FAILED"


def test_lower_bound_rule_needs_more_than_a_good_point_score(evalbox):
    f = evalbox / "tests/acceptance/FEAT-1/evals/evals.py"
    f.write_text(f.read_text().replace("threshold=0.75", "threshold=0.75, rule='lower_bound'"))
    r = evals(evalbox, "--holdout")                                  # 16/20: interval 0.58-0.92
    assert r.returncode == 1 and "rule=lower_bound" in r.stdout


def test_unreachable_model_is_not_executed_never_passed_or_failed(evalbox):
    r = evals(evalbox, "--holdout", STUB_DOWN="1")
    assert r.returncode == 3 and "NOT_EXECUTED" in r.stdout
    assert last_row(evalbox)["status"] == "NOT_EXECUTED"


def test_too_few_held_out_cases_is_not_executed(evalbox):
    f = evalbox / "tests/acceptance/FEAT-1/evals/evals.py"
    f.write_text(f.read_text().replace("min_cases=20", "min_cases=40"))
    r = evals(evalbox, "--holdout")
    assert r.returncode == 3 and "requires at least 40" in r.stdout


def test_task_not_written_yet_is_not_executed(evalbox):
    (evalbox / "src/model.py").unlink()                              # the state at Gate A
    r = evals(evalbox, "--holdout")
    assert r.returncode == 3 and "cannot import task" in r.stdout


def test_eval_criterion_without_an_eval_fails(evalbox):
    spec = evalbox / "docs/specifications/FEAT-1.md"
    spec.write_text(spec.read_text() + "| AC-03 | another | MANDATORY | eval | evals/ |\n")
    r = evals(evalbox, "--holdout")
    assert r.returncode == 1 and "AC-03 has test type `eval`" in r.stdout


def test_verify_feature_runs_held_out_evals_and_is_incomplete_without_a_model(evalbox):
    env = {**os.environ, "TASK": "FEAT-1", "ALLOW_EMPTY": "0"}
    (evalbox / "tests/unit/test_u.py").write_text("def test_u():\n    assert True\n")
    (evalbox / "tests/integration/test_i.py").write_text("def test_i():\n    assert True\n")
    lock(evalbox, "create", "FEAT-1", "--approver", "T")
    r = subprocess.run(["scripts/verify-feature.sh", "FEAT-1"], cwd=evalbox, capture_output=True, text=True, env=env)
    assert r.returncode == 0 and re.search(r"^evals\s+PASSED", r.stdout, re.M), r.stdout
    r = subprocess.run(["scripts/verify-feature.sh", "FEAT-1"], cwd=evalbox, capture_output=True, text=True,
                       env={**env, "STUB_DOWN": "1"})
    assert r.returncode == 3 and re.search(r"^evals\s+NOT_EXECUTED", r.stdout, re.M), r.stdout
    assert "RESULT: INCOMPLETE" in r.stdout


def test_eval_declared_in_spec_but_never_written_is_incomplete(evalbox):
    import shutil as _sh
    _sh.rmtree(evalbox / "tests/acceptance/FEAT-1/evals")
    r = subprocess.run(["scripts/verify-feature.sh", "FEAT-1"], cwd=evalbox, capture_output=True, text=True,
                       env={**os.environ, "TASK": "FEAT-1"})
    assert re.search(r"^evals\s+NOT_EXECUTED", r.stdout, re.M), r.stdout


def test_task_without_evals_has_no_evals_row(sandbox):
    r = subprocess.run(["scripts/verify-feature.sh", "FEAT-1"], cwd=sandbox, capture_output=True, text=True,
                       env={**os.environ, "TASK": "FEAT-1"})
    assert not re.search(r"^evals\s", r.stdout, re.M)


def test_lock_covers_eval_cases_threshold_and_grader(evalbox):
    ev = evalbox / "tests/acceptance/FEAT-1/evals"
    out = lock(evalbox, "create", "FEAT-1", "--approver", "T").stdout
    for name in ("evals.py", "q.dev.jsonl", "q.holdout.jsonl"):
        assert f"tests/acceptance/FEAT-1/evals/{name}" in out
    (ev / "evals.py").write_text((ev / "evals.py").read_text().replace("threshold=0.75", "threshold=0.50"))
    r = lock(evalbox, "check", "FEAT-1")
    assert r.returncode == 1 and "modified: tests/acceptance/FEAT-1/evals/evals.py" in r.stdout
    lock(evalbox, "create", "FEAT-1", "--approver", "T")
    kept = (ev / "q.holdout.jsonl").read_text().splitlines()[:16]     # drop the four hard cases
    (ev / "q.holdout.jsonl").write_text("\n".join(kept) + "\n")
    r = lock(evalbox, "check", "FEAT-1")
    assert r.returncode == 1 and "modified: tests/acceptance/FEAT-1/evals/q.holdout.jsonl" in r.stdout


def test_acceptance_suite_does_not_collect_or_run_evals(evalbox):
    """Evals call a model, so pytest must never pick them up as acceptance tests."""
    r = subprocess.run(["scripts/test-acceptance.sh", "FEAT-1"], cwd=evalbox, capture_output=True, text=True,
                       env={**os.environ, "TASK": "FEAT-1", "STUB_DOWN": "1"})
    assert r.returncode == 0 and "1 passed" in r.stdout, r.stdout


def test_lock_script_refuses_non_interactive(sandbox):
    r = subprocess.run(["scripts/lock-acceptance.sh", "FEAT-1"], cwd=sandbox, capture_output=True, text=True,
                       stdin=subprocess.DEVNULL)
    assert r.returncode == 2 and "human" in r.stderr


def test_empty_suite_is_not_executed_not_passed(sandbox):
    r = subprocess.run(["scripts/test-unit.sh"], cwd=sandbox, capture_output=True, text=True,
                       env={**os.environ, "TASK": "FEAT-1"})
    assert r.returncode == 3 and "NOT_EXECUTED" in r.stdout
    rows = [json.loads(line) for line in (sandbox / ".work/FEAT-1/evidence/summary.jsonl").read_text().splitlines()]
    assert rows[-1]["status"] == "NOT_EXECUTED"


def test_verify_feature_end_to_end(sandbox):
    env = {**os.environ, "TASK": "FEAT-1"}
    (sandbox / "tests/unit/test_u.py").write_text("def test_u():\n    assert True\n")
    # No lock yet → incomplete, not passed.
    r = subprocess.run(["scripts/verify-feature.sh", "FEAT-1"], cwd=sandbox, capture_output=True, text=True, env=env)
    assert r.returncode == 3, r.stdout
    lock(sandbox, "create", "FEAT-1", "--approver", "T")
    r = subprocess.run(["scripts/verify-feature.sh", "FEAT-1"], cwd=sandbox, capture_output=True, text=True,
                       env={**env, "ALLOW_EMPTY": "1"})
    assert r.returncode == 0, r.stdout
    assert "RESULT: PASSED" in r.stdout
    # A failing acceptance test makes the whole run fail and is logged as evidence.
    (sandbox / "tests/acceptance/FEAT-1/test_ac.py").write_text("def test_ac01():\n    assert 1 + 1 == 3\n")
    r = subprocess.run(["scripts/verify-feature.sh", "FEAT-1"], cwd=sandbox, capture_output=True, text=True,
                       env={**env, "ALLOW_EMPTY": "1"})
    assert r.returncode == 1 and "RESULT: FAILED" in r.stdout
    assert "LOCK VIOLATION" in r.stdout


def test_verifier_brief_contains_no_implementer_report(sandbox):
    (sandbox / ".work/FEAT-1/implementation-report.md").write_text("SECRET-REASONING: I am confident it works")
    subprocess.run(["git", "init", "-q"], cwd=sandbox, check=True)
    subprocess.run(["git", "-c", "user.email=t@x", "-c", "user.name=t", "add", "-A"], cwd=sandbox, check=True)
    subprocess.run(["git", "-c", "user.email=t@x", "-c", "user.name=t", "commit", "-qm", "base"], cwd=sandbox, check=True)
    (sandbox / "tests/unit/test_new.py").write_text("def test_n():\n    pass\n")
    r = subprocess.run(["scripts/build-verifier-brief.sh", "FEAT-1"], cwd=sandbox, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    brief = (sandbox / ".work/FEAT-1/verifier-brief.md").read_text()
    assert "SECRET-REASONING" not in brief and "implementation-report" not in brief
    assert "tests/unit/test_new.py" in brief
    assert "docs/specifications/FEAT-1.md" in brief
