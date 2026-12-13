# Independent verification: {{TASK}}

| Field | Value |
|---|---|
| Verifier | independent-verifier (fresh context) |
| Date | |
| Git SHA / dirty | |
| Diff base | |
| Inputs used | verifier-brief.md, spec, codebase. **Not** the implementer report. |

## 1. Independently derived expectations
Written from the spec before reading the diff: expected behaviour and planned test cases per criterion.

## 2. Acceptance-lock and test-audit results
- Lock check: (output)
- Criteria with no real assertion:
- Vacuous / skipped / xfail tests found:
- Eval criteria: do the cases and expected answers match the spec? Held-out score against
  development score; any sign that cases leaked into prompts; kinds of failures seen:
- Formal criteria: do the clauses say what the criterion says? Are the `mutants/` plausible?
  `requires` clauses not recorded in the spec:

## 3. Execution evidence
| Suite | Status | Exit | Counts as printed | Evidence log |
|---|---|---|---|---|

## 4. Acceptance criteria
| ID | Method (proved / tested / evaluated) | Expected | Observed | Evidence | Status (VERIFIED / FAILED / UNVERIFIED) |
|---|---|---|---|---|---|

## 5. Findings
| ID | Severity | AC | Expected | Observed | Reproduction (command + log) |
|---|---|---|---|---|---|

## 6. Application-level checks
What was exercised against the running application, and the resulting state that was observed.

## 7. Limitations
What could not be verified, and why (environment, missing service, ambiguous spec).

## 8. Verdict
**PASS | CONDITIONAL PASS | FAIL | UNVERIFIED**, with a one-paragraph justification.
