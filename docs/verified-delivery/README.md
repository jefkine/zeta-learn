# Verified Delivery: a Claude Code project template

A Claude Code setup that separates **implementation** from **independent verification**, so
"Claude says it's done" stops being the definition of done. It packages an orchestrator,
role-scoped subagents, hooks that *enforce* role boundaries, evidence-capturing test runners,
a human-approved acceptance lock, and a CI workflow.

It is based on the "outsourced your brain to AI" tutorial (separate verifier with hidden
reasoning, three test types, semi-automated test scripts) and the protocol derived from it.
Where the tutorial was imprecise, this template corrects it (see *Design notes*).

## Quick start

```bash
unzip verified-delivery.zip
verified-delivery/install.sh ~/path/to/your-project     # safe on existing projects; re-runnable
cd ~/path/to/your-project
claude --agent orchestrator
```

The installer copies hidden folders too, merges `CLAUDE.md`, `.claude/settings.json` and
`.gitignore` instead of overwriting them, creates `.venv` with pytest and the formal-contract
prover, makes the scripts
executable, runs `git init` if needed, then runs `scripts/doctor.sh` and the harness self-tests.
Run `scripts/doctor.sh` any time something seems off.

Then describe what you want built. Inside an ordinary `claude` session you can use the
slash commands instead:

| Command | What it does |
|---|---|
| `/deliver <request>` | Full lifecycle in the current session (orchestrator boundaries self-enforced only) |
| `/new-task FEAT-012 "title" medium` | Scaffold the spec, draft it with you, delegate the acceptance tests |
| `/verify FEAT-012` | Build the brief mechanically, then spawn a fresh, isolated verifier (plus a security reviewer for high risk) |
| `/completion-report FEAT-012` | Re-run everything and write the evidence-backed report with an honest final status |

Requirements: Claude Code with subagent and hook support, Python 3.8+, bash, git. The installer
provides pytest in `.venv`; for another runner, edit `scripts/config.sh`. Formal criteria
(see below) need Python 3.10+; on older versions the installer warns and everything else works.

## How a task flows

```text
 human ──request──► ORCHESTRATOR (main thread; cannot edit src/ or tests/)
                     │ 1. analyse code, write docs/specifications/FEAT-012.md (AC-01…)
                     ▼
              ACCEPTANCE-TEST-AUTHOR (writes only tests/acceptance/FEAT-012/, from the spec;
                     │                  criteria marked `formal` become contracts in test_proofs.py;
                     │                  criteria marked `eval` become cases and a grader in evals/)
                     │
        ┌────────────┴──── GATE A: human reviews and runs scripts/lock-acceptance.sh ───┐
        │                 (sha256 of spec + acceptance tests; TTY-only, agents can't)    │
        ▼                                                                                │
   IMPLEMENTER(s) (disjoint file ownership; can't touch acceptance tests, spec, locks;   │
        │          can't commit; writes .work/FEAT-012/implementation-report.md)         │
        ▼                                                                                │
   scripts/build-verifier-brief.sh ──► .work/FEAT-012/verifier-brief.md                  │
        │   (built mechanically: spec path, lock status, changed files, run commands)    │
        ▼                                                                                │
   INDEPENDENT-VERIFIER (fresh context; hook blocks the implementer report and           │
        │                 transcripts; writes only its own gap tests and report)         │
        ├── FAIL ──► remediation (≤3 cycles, then escalate to the human)                 │
        ▼                                                                                │
   GATE B (high risk): human runs scripts/verify-feature.sh FEAT-012 --e2e and checks     │
        ▼                                                                                │
   completion report → COMPLETE AND VERIFIED only if the Definition of Done holds ◄───────┘
```

## What is enforced, and what is only instructed

| Control | Mechanism | Strength |
|---|---|---|
| Verifier can't read the implementer's report or transcripts | `role_guard.py` on Read/Grep/Glob/Bash, keyed on `agent_type` | Strong for file tools; heuristic for Bash |
| Verifier only receives requirements, not narrative | `build-verifier-brief.sh` builds the brief; orchestrator prompt is a fixed one-liner | Mechanical brief; the one-liner prompt is instructed |
| Implementer can't edit acceptance tests, spec, verification artefacts | `role_guard.py` (file tools + parsed shell write targets) | Strong for file tools; heuristic for Bash |
| Agents can't edit guardrails (`.claude/`, `scripts/`, `.github/`) | `role_guard.py` | Same as above |
| Acceptance criteria can't be silently changed | sha256 lock created by a human at a TTY; checked by verifier, scripts and CI | **Strong**: detects tampering however it happened |
| Empty suites never count as passing | Runners report `NOT_EXECUTED` (exit 3) | Strong |
| Results can't be fabricated | Runners write logs and `summary.jsonl`; reports must cite them | Detectable, not preventable |
| High-risk commands need a human | `approval_gate.py` returns "ask" (or "deny" with `CLAUDE_GATE_MODE=deny`) | Tripwire: regex over command text |
| Unverified code can't merge | `.github/workflows/verify.yml` + branch protection + CODEOWNERS | **Strong**, once you enable branch protection |
| Specs written before code, root-cause remediation, honest status | Agent prompts | Instruction only |

The hooks are **fail-closed** (an internal error blocks the call) and are covered by
`tests/harness/`. They are guardrails against an agent drifting or cutting corners, not a
sandbox against a determined adversary. A script written to `/tmp` and executed later can get
past the Bash heuristics. The acceptance lock, CI and credentials the agent simply doesn't
hold (no production kubeconfig or DB password in the dev environment) are the controls that
hold regardless.

## Layout

```text
CLAUDE.md                         your project notes + one import line for the protocol
.claude/verified-delivery-protocol.md   the always-loaded protocol (kept short on purpose)
.claude/
  agents/                         orchestrator, acceptance-test-author, implementer,
                                  independent-verifier, security-reviewer
  rules/                          test-integrity, evidence (always); testing-doctrine (only when tests are touched)
  hooks/role_guard.py             role boundaries + verifier isolation
  hooks/approval_gate.py          human gate for risky shell commands
  hooks/high-risk-patterns.txt    tune for your stack
  skills/                         /deliver /new-task /verify /completion-report
  settings.json                   hook wiring, secret-file read denials
scripts/
  config.sh                       suite commands: edit this for your stack
  test-{unit,integration,e2e,regression,acceptance,verification}.sh
  verify-feature.sh  verify-all.sh   the semi-automated one-liners for humans
  test-evals.sh                   evals for one task (development cases; --holdout for the verdict)
  new-task.sh  lock-acceptance.sh  check-acceptance-lock.sh  build-verifier-brief.sh
  doctor.sh                       diagnoses the installation; changes nothing
  lib/proofgen-pkg/               the formal-contract prover (guarded like every script)
  lib/evalkit-pkg/                the eval runner (guarded like every script)
docs/templates/                   specification, verification report, completion report,
                                  formal-contracts-test.py
docs/verified-delivery/formal-contracts.md   how formal criteria work, by role
docs/verified-delivery/evals.md              how eval criteria work, by role
docs/specifications/              <TASK>.md + <TASK>.lock
docs/verification/                verifier, security and completion reports (committed)
tests/{unit,integration,e2e,regression}/   standing suites
tests/acceptance/<TASK>/          spec-derived, locked; test_proofs.py + mutants/ for formal criteria;
                                  evals/ (definitions, development and held-out cases) for eval criteria
tests/verification/<TASK>/        the verifier's gap tests
tests/harness/                    self-tests for all of the above
.work/<TASK>/                     implementation report, verifier brief, evidence logs (logs gitignored)
.github/workflows/verify.yml      CI re-verification; make it a required check
```

## Formal criteria

Most acceptance criteria can only be tested on examples. Some are decisions: a clamp, a
threshold, a priority order, a status derived from flags, a table mapping outcomes to a result.
For a Python project those can be proved for every input.

| Step | What happens for a `formal` criterion |
|---|---|
| Spec | The orchestrator sets *Test type* to `formal`, and section 4 names one pure module under `src/` with exact typed signatures |
| Acceptance tests | The test author writes contracts in `tests/acceptance/<TASK>/test_proofs.py`, and wrong implementations in `mutants/` that the contracts must reject |
| Gate A | You review the clauses and the proof assumptions (section 15 of the spec), then lock. The lock covers contracts and mutants |
| Implement | The implementer writes the module; a failing clause prints a counterexample input |
| Verify, CI | The proof cases run inside the acceptance suite, through the same scripts |

Each case in the suite is one of: a clause proved for all inputs; callee preconditions met;
small code changes (operator mutants) rejected; each hand-written wrong implementation
rejected; the same clauses checked on the running function with random inputs.

What a proof does not cover: anything outside the decision module. Whether the surrounding
code computes the module's inputs correctly, or calls it at all, is still a matter for
ordinary tests, and reports must list criteria as *proved* or *tested* separately. On a
typical service spec only a small share of criteria is formal (13 of 112 in the bundled
example's source spec).

The prover is `proofgen` (in `scripts/lib/proofgen-pkg/`, installed from
`requirements-dev.txt`). It uses the Z3 solver. With `install.sh --with-nagini` it also
proves each contract on the real source through Nagini, and can then handle loops.
Full guide: `docs/verified-delivery/formal-contracts.md`.

## Eval criteria

Model output varies from run to run, so a criterion about its quality can only be stated as a
rate. Such a criterion gets test type `eval` and is measured, not tested or proved.

| Step | What happens for an `eval` criterion |
|---|---|
| Spec | The orchestrator sets *Test type* to `eval` and fills in the eval table: metric, threshold, rule, minimum held-out cases, grader, model |
| Acceptance tests | The test author writes `tests/acceptance/<TASK>/evals/evals.py` and two case files, development and held-out, deciding every expected answer from the spec |
| Gate A | You read the cases and the bar, then lock. Changing a case, the grader or the threshold afterwards is a lock violation |
| Implement | The implementer iterates with `scripts/test-evals.sh <TASK>` on the development cases. The role guard refuses it the held-out cases and the held-out split |
| Verify | `scripts/verify-feature.sh <TASK>` runs the held-out cases and adds an `evals` row. The verifier audits the cases and compares the two splits |

A run ends PASSED, FAILED or NOT_EXECUTED. NOT_EXECUTED means there is no verdict: the model
was unreachable, credentials were missing, there were too few held-out cases, or the code does
not exist yet. It makes the task INCOMPLETE, exactly like an empty test suite, and is never
reported as a pass. CI has no model unless you give it one, so evals are normally
NOT_EXECUTED there.

A score is an estimate. 0.90 measured on 40 cases is consistent with a true rate between 0.77
and 0.96; the guide has a table for other sizes. Reports list criteria as *proved*, *tested*
or *evaluated*, with the score, cases, interval, rule, model and date for the last kind.

Full guide: `docs/verified-delivery/evals.md`.

## Runner exit codes

`0` all passed · `1` something failed · `3` something was **not executed** (empty suite,
missing lock). A fresh template exits `3` until you add tests, which is deliberate. Use
`ALLOW_EMPTY=1` only knowingly; the approval gate asks before an agent uses it.

## Adapting to your stack

- **Node/TypeScript**: set `UNIT_CMD="npx vitest run tests/unit"`, `E2E_CMD="npx playwright test"`,
  and so on, in `scripts/config.sh`. Empty-suite detection uses `TEST_FILE_REGEX`.
- **Services needed by integration/e2e tests** (Postgres, Redis, the app): start them from your
  test fixtures or a `docker compose` step, and document it in `docs/architecture/`, which the
  verifier brief points to.
- **Approval patterns**: `high-risk-patterns.txt` ships with kubectl, helm, ArgoCD, Terraform,
  Hetzner `hcloud`, Alembic, SQL DDL, force-push and publish patterns. Add your own deploy
  scripts.
- **Different model for the verifier**: add `model: opus` (or another) to
  `independent-verifier.md`. A different model reduces correlated blind spots between
  implementer and verifier; the same model with fresh context only reduces anchoring.

## Design notes and corrections to the source tutorial

1. **Hiding the reasoning is necessary but not sufficient.** Reasoning leaks through more than
   the delegation prompt: commit messages, code comments, report files and the orchestrator's
   own paraphrase. This template closes the channels it can (implementers don't commit, the
   brief is built mechanically, the report and transcripts are hook-blocked, and the verifier
   is told to treat comments as claims). Comments in the diff remain a residual channel.
2. **Independence is not objectivity.** A fresh-context verifier on the same model shares the
   implementer's blind spots. That is why acceptance tests come from a *third* agent, before
   the code exists, and are locked by a human. The verifier also audits those tests rather than
   trusting them.
3. **The tutorial's test definitions are off.** "Testing step two of five" in isolation is not
   what makes a test a *unit* test; scope does (one function or class, collaborators
   substituted). And regression testing is not "testing part two of the app after
   onboarding"; it is re-running previously passing tests to catch breakage, plus keeping
   reproductions of fixed bugs. `scripts/test-regression.sh` does both.
4. **"Three test types" leaves out integration tests,** which are where most AI-written code
   actually breaks (DB, queues, external APIs, LLM structured outputs). They are a first-class
   layer here.
5. **The orchestrator runs as the main thread** (`claude --agent orchestrator`) rather than as a
   subagent. Subagents *can* nest, but running it as the main thread keeps the human in the loop
   for the approval gates, lets `tools: Agent(...)` restrict which agents it spawns, and makes
   its "no code edits" boundary hook-enforceable.
6. **CLAUDE.md is kept under about 150 lines.** Claude Code's guidance is that long CLAUDE.md
   files reduce adherence. Role doctrine lives in the agent files, which load only for that
   role; testing doctrine is a path-scoped rule.
7. **Instructions are not controls.** The final arbiter is CI plus branch protection plus
   CODEOWNERS on `docs/specifications/`, `tests/acceptance/` and `.claude/`. Without those, a
   sufficiently confused agent can still get past everything above.

## Limitations

- Eval criteria: a score describes these cases, this model, this day. Held-out cases are hidden
  from the implementer by path and command patterns only, and the implementer can still see
  the aggregate held-out score. Code graders only; no model graders, repeats or replay yet.

- Formal criteria: Python only; integer and boolean decision logic. Without Nagini the proofs
  rest on Z3's model of the code (cross-checked on random inputs) and loops cannot be proved.
  Termination is never checked. Agents cannot edit the prover's source (`scripts/**`), but
  they can edit the installed copy inside `.venv`, as they can pytest itself; CI installs
  from the guarded source, so CI is the control that holds.

- The Bash checks parse common write patterns (`>`, `tee`, `sed -i`, `cp`, `mv`, `rm`,
  `git checkout/stash`, inline Python writes). They over-approximate and can still be bypassed.
- Verifier isolation from the implementer report holds for file tools and for `rg`/`git grep`
  (the report is gitignored). A plain `grep -r … .` in Bash would still reach it.
- `/deliver` in a plain session can't hook-enforce the orchestrator's own boundaries, because
  there is no `agent_type`. Use `claude --agent orchestrator` for that.
- Hook input fields and frontmatter keys follow the Claude Code docs as of December 2026. If a
  future version renames `agent_type`, the role checks silently stop applying to subagents.
  The harness tests exercise the hooks directly, not through Claude Code, so they won't catch
  that. After upgrading Claude Code, smoke-test by asking an implementer subagent to edit a file
  in `tests/acceptance/` and confirming that it is refused.
