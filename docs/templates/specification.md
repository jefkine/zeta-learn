# {{TASK}}: {{TITLE}}

| Field | Value |
|---|---|
| Task ID | {{TASK}} |
| Risk class | {{RISK}} |
| Created | {{DATE}} |
| Status | DRAFT → APPROVED (locked) → IN PROGRESS → VERIFIED → DONE |

## 1. Problem statement
TBD: what is wrong or missing, who is affected, why now.

## 2. Functional requirements
| ID | Requirement |
|---|---|
| FR-01 | TBD |

## 3. Non-functional requirements
Performance, reliability, compatibility, observability. Write "none" if there are none.

## 4. Public interface
The exact signatures, endpoints, CLI flags, events or UI routes that tests will target.
Acceptance tests are written against this section **before** the code exists.

For criteria with test type `formal` (section 10): name one pure module under `src/` that holds
the decisions, with exact, fully typed signatures (`int`, `bool`, tuples of them; enumerations as
module-level integers; "absent" as a separate `bool`, never `None`). Other code calls it and
does not re-implement a decision.

```text
TBD
```

## 5. Inputs, outputs and state changes
| Input | Expected output / state change |
|---|---|
| TBD | TBD |

## 6. Architectural constraints
Existing modules to reuse, patterns to follow, dependencies allowed or forbidden.

## 7. Affected components and dependencies
| Component | Change | Risk of side effects |
|---|---|---|
| TBD | TBD | TBD |

## 8. Edge cases and failure paths
- Invalid input:
- Missing data:
- Permissions:
- Dependency failure / timeout:
- Duplicates / concurrency:

## 9. Error handling requirements
What the caller or user sees, what gets logged, what gets rolled back.

## 10. Acceptance criteria
Observable and testable. MANDATORY criteria block completion. Replace the example rows
(`AC-xx`, `AC-yy`) with real, numbered criteria or delete them.

Test type is `acceptance` (example-based test), `formal` (proved for every input by a
contract in `tests/acceptance/{{TASK}}/test_proofs.py`) or `eval` (measured against a
threshold over locked cases in `tests/acceptance/{{TASK}}/evals/`). Use `formal` only for a decision or
calculation over numbers, flags and enumerated states: a clamp, a threshold, a priority order,
a status derived from flags. Anything involving I/O, a database, a network call, text,
collections, a framework, timing or logging is `acceptance`. When unsure, use `acceptance`.
Use `eval` only for the quality of model output that can be stated only as a rate ("correct
on at least 90% of questions"), and fill in the eval table below for each such criterion.

| ID | Criterion (Given / When / Then) | Level | Test type | Test(s) |
|---|---|---|---|---|
| AC-01 | Given … when … then … | MANDATORY | acceptance | `tests/acceptance/{{TASK}}/…` |
| AC-xx | *(example of a formal row)* For every input: … | MANDATORY | formal | `tests/acceptance/{{TASK}}/test_proofs.py` |
| AC-yy | *(example of an eval row)* On at least …% of cases: … | MANDATORY | eval | `tests/acceptance/{{TASK}}/evals/` |

### Eval criteria

One row per criterion with test type `eval`. Delete the table if there are none. A score is an
estimate: 0.90 measured on 40 cases is consistent with a true rate anywhere from 0.77 to 0.96.

| ID | Metric | Threshold | Rule (`point` / `lower_bound`) | Min. held-out cases | Category floors | Grader | Model and settings |
|---|---|---|---|---|---|---|---|
| AC-yy | | | point | 40 | | | |

## 11. Testing strategy
Which layers (unit, integration, e2e, regression), which fixtures and environments, and what
cannot be tested automatically (and its manual check).

If any criterion is `eval`: those criteria follow `docs/verified-delivery/evals.md`. State
what the cases do not represent, and how the model is reached when the evals run.

If any criterion is `formal`: those criteria follow `docs/verified-delivery/formal-contracts.md`.
State here what the proofs do **not** cover (how the decision module's inputs are computed, and
that it is called) and which ordinary tests cover that instead.

## 12. Security and privacy
Authn/authz, data classification, PII handling, secrets, abuse cases. "N/A" needs a reason.

## 13. Risk assessment *(high risk only)*
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|

## 14. Rollback / recovery plan *(high risk only)*
How to undo the change in production, and how to recover data if needed.

## 15. Assumptions and open questions
- Assumption:
- Proof assumption (one line per `requires` clause in `test_proofs.py`; callers must guarantee
  it and nothing proves it):
- Open question (blocking?):

## 16. Approvals
| Gate | By | Date | Notes |
|---|---|---|---|
| A: spec + acceptance tests locked | | | via `scripts/lock-acceptance.sh` |
| B: human acceptance (if required) | | | |

## 17. Traceability (filled during delivery)
| Req | AC | Implementation files | Tests | Evidence log | Verdict |
|---|---|---|---|---|---|
