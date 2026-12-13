# Completion report: {{TASK}}

Every number below must come from an evidence log or from the verification report. Cite the path.

## Implementation summary
What was implemented and which requirements (FR-xx) it addresses.

## Changes made
| File / component | Change |
|---|---|

New dependencies:

## Test results
| Layer | Passed | Failed | Skipped | Not executed | Evidence |
|---|---|---|---|---|---|
| Acceptance | | | | | |
| Unit | | | | | |
| Integration | | | | | |
| End-to-end | | | | | |
| Regression | | | | | |
| Verifier gap tests | | | | | |

## Acceptance criteria
Method is `proved` (formal contract, all inputs), `tested` (examples) or `evaluated` (a score
against a threshold). A proof covers the decision module only. For an evaluated criterion,
put the score, passes/cases, 95% interval, rule and threshold in Observed.

| ID | Method | Expected | Observed | Evidence | Status |
|---|---|---|---|---|---|

## Independent verification
- Did independent verification occur? (yes, by a fresh-context agent / **no**, and why)
- Verdict:
- Findings and their remediation:
- Remediation cycles used: n / 3
- Security review (high risk):

## Manual verification for the human
```bash
scripts/verify-feature.sh {{TASK}}        # add --e2e if relevant
```
Expected output: `RESULT: PASSED`, with every suite PASSED.
Manual checks: (steps, and what you should see in the app)
If something fails: open the log path shown in the summary table.

## Outstanding risks and limitations
- Untested functionality:
- Environmental limitations:
- Known defects:
- Assumptions:
- Proof assumptions (`requires` clauses) and what guarantees each at the call site:
- Prover backend: Z3 only / Z3 + Nagini:
- Evals: model and settings, date of the held-out run, and any criterion left NOT_EXECUTED:
- Technical debt:
- Human approvals still required:

## Definition of Done (all must be true for COMPLETE AND VERIFIED)
- [ ] Agreed requirements are implemented
- [ ] Acceptance lock intact; every MANDATORY criterion VERIFIED with evidence
- [ ] Relevant suites executed and passed (none NOT_EXECUTED without justification)
- [ ] Regression suite passed
- [ ] Independent verification verdict PASS (or CONDITIONAL PASS with human sign-off)
- [ ] No open CRITICAL or HIGH findings
- [ ] Limitations disclosed above
- [ ] Docs updated where behaviour changed
- [ ] Required human approvals obtained (Gate B for high risk)

## Final status
One of: **COMPLETE AND VERIFIED** · **VERIFIED, AWAITING HUMAN ACCEPTANCE** · **PARTIALLY COMPLETE** ·
**BLOCKED** · **FAILED VERIFICATION** · **IMPLEMENTED BUT UNVERIFIED**
