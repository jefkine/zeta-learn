# Formal contracts

Some acceptance criteria are decisions: a clamp, a threshold, a priority
order, a status derived from flags, a table mapping outcomes to a result.
For those, an example-based test checks a few inputs. A formal contract
checks all of them. A contract is an ordinary acceptance test, so the normal
flow (spec, Gate A lock, build, independent verify, CI) carries it with no
extra commands. The prover is the `proofgen` library in
`scripts/lib/proofgen-pkg/`, installed from `requirements-dev.txt`.

Nothing here changes who may edit what. Contracts live in
`tests/acceptance/<TASK>/`, so they are written before the code, approved and
locked at Gate A, and off-limits to the implementer like any acceptance test.

## Orchestrator: when writing the spec

Use the existing spec template; four sections carry the formal work.

1. **Section 10, acceptance criteria.** Set *Test type* to `formal` when the criterion is a
   decision or calculation over numbers, flags and enumerated states. Leave everything
   involving I/O, a database, a network call, text, collections, a framework, timing or
   logging as `acceptance`. When unsure, use `acceptance`. A criterion that mixes both is
   split: "limit is clamped to 1..MAX" is formal, "the limit is read from the message" is not.
2. **Section 4, public interface.** Put the formal decisions in one module under `src/`
   (for example `src/decisions.py`) and give exact signatures. State that the rest of the
   code calls it and must not re-implement a decision.
3. **Section 11, testing strategy.** Add the line: "Criteria with test type `formal` follow
   `docs/verified-delivery/formal-contracts.md`." The test author, implementer and verifier
   read the spec, so this is how they learn of it.
4. **Section 15, assumptions.** After the test author reports, list every `requires`
   clause. Each is something callers must guarantee and nothing proves. The human reviews
   these at Gate A, before locking.

In the completion report, list criteria as proved or tested, never merged, and do not
describe the feature as verified on the strength of the proofs alone.

## Acceptance-test author: writing the contracts

Create `tests/acceptance/<TASK>/test_proofs.py` from the template at
`docs/templates/formal-contracts-test.py`:

```python
import pytest
from proofgen import Spec, cases

MODULE = "src/decisions.py"
SPEC = "docs/specifications/FEAT-001.md"

CONTRACTS = {
    "effective_limit": Spec(
        requires=["1 <= default_limit <= max_limit"],
        ensures={
            "AC-03 always within 1..MAX": "1 <= result <= max_limit",
            "AC-03 missing limit becomes the default": "implies(not has_limit, result == default_limit)",
            "AC-03 too large clamps to MAX": "implies(has_limit and limit > max_limit, result == max_limit)",
        }),
}

@pytest.mark.parametrize("case", cases(MODULE, CONTRACTS, here=__file__, spec=SPEC), ids=str)
def test_formal(case):
    case.check()
```

Rules:

- **Use the signatures in section 4 of the spec exactly.** If the spec gives
  none, or one cannot be expressed in the types below, report a spec gap. Parameters and
  results are `int`, `bool` or tuples of them. Enumerations are module-level
  integer constants, usable by name in clauses. "Absent" is a separate `bool`
  (`has_limit`), never `None`. Collections are reduced to the numbers the
  decision needs (a count, the top two scores). No parameter is called
  `result`.
- **Clause language:** Python expressions over the parameters and `result`
  (`result[0]` for tuples), with `implies(a, b)`, `and`/`or`/`not`, chained
  comparisons, `+ - *`, and `//` and `%` by a positive constant
  (`amount % NOTE == 0`). For a `bool` result write `result == (<condition>)`.
- **Every label starts with the criterion ID it formalises** (`AC-03 ...`).
  This is what puts the criterion ID in the test name. A `formal` criterion
  with no clause fails the suite.
- **Split by case.** Write one clause for the condition and one for its
  negation, so no input is left unconstrained.
- **`requires` is a cost.** Add one only when the spec justifies it, and copy
  it to the orchestrator for section 15 of the spec.
- **Write wrong implementations.** For each function add at least one file
  `mutants/<function>__<idea>.py`: the same signature, a body that makes a
  plausible design mistake (does nothing, ignores a limit, skips the second
  step, gets one boundary wrong), and a first line `# witness: (args)` giving
  inputs on which it differs from correct behaviour. The suite fails if the
  contract accepts it. This is what shows a contract is strong enough.
- Write the ordinary acceptance tests for the remaining criteria as usual.

Before the code exists every case fails with "does not exist yet". That is
the expected first run (rule 6 of your role), and the state the human locks.
The lock covers `test_proofs.py` and everything in `mutants/`.

## Implementer

- Write the decision module to satisfy `test_proofs.py`: pure functions, full
  type hints, no imports, the exact signatures the contracts use.
- A failing clause prints a counterexample input. Reproduce it, then fix the
  code. You cannot edit the contract; if you believe it is wrong, report it
  to the orchestrator as a spec defect.
- Everything else calls the decision module. Do not copy a decision into a
  handler or service as its own `if`.
- Add a wiring test for each decision function showing the surrounding code
  uses it (for example, patch the function and assert the behaviour changes).

## Independent verifier

- In your audit of the acceptance tests (step 3), read the clauses against the
  spec: a proof of the wrong statement is worth nothing. Check that the
  wrong implementations in `mutants/` are ones a developer could plausibly write.

- Run the acceptance suite as usual; the formal cases are in it.
- A passing clause means: for every input satisfying `requires`, the function
  returns a result satisfying the clause. It does not mean the surrounding
  code computes the inputs correctly or calls the function at all. Check the
  wiring tests and report the proved/tested split.
- A warning "Nagini is not installed" means proofs rest on Z3's model of
  the code, cross-checked on random inputs. Report that as a limitation.
  No test is ever skipped for this reason.
- Functions containing loops can only be proved with Nagini, and a loop needs
  `invariants=[[...]]` in its `Spec`. Without Nagini those cases fail.

## Reading a failure

| Message | Meaning | Who acts |
|---|---|---|
| `not proved. Counterexample: {...}` | The code violates the clause on that input | implementer |
| `the contract is too weak: ... also satisfy it` | A wrong implementation passes; a clause is missing | test author, then re-lock |
| `no mutants/<f>__<idea>.py` | No adversarial implementation was written | test author |
| `invalid mutant` | The witness does not distinguish it from the real function | test author |
| `a callee's precondition is not guaranteed here` | A function calls another outside its assumptions | implementer |
| `the running function violates ...` | Proof and real Python disagree | escalate to the human |
| `criteria marked formal ... with no contract clause` | The spec promises a proof that is not there | test author |

## Scope and limits

- Python only. For other stacks every criterion stays `acceptance`.
- A proof covers the decision module. It does not cover the code that computes
  the module's inputs or decides whether to call it.
- Without Nagini (`install.sh --with-nagini`), proofs rest on Z3's model of the
  code, cross-checked against the running function on random inputs, and
  functions containing loops cannot be proved at all.
- Termination is never checked.
- A contract can match the code and still miss the intent. That is what the
  human review at Gate A is for.
