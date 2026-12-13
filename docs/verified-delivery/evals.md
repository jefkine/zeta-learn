# Evals

Some acceptance criteria are about behaviour that varies from run to run, which is most of
what a language model does: parsing a question, writing an answer, ranking results. A test
cannot say "correct at least 90% of the time", and a proof does not apply. An eval can: it
runs the feature over a fixed set of cases, grades each output, and compares the score with a
bar agreed in advance.

An eval is weaker evidence than a test or a proof. It says how the system did on these cases,
with this model, on this day. Reports therefore list criteria as **proved**, **tested** or
**evaluated**, never merged.

Evals follow the normal flow. Cases, grader and threshold live in
`tests/acceptance/<TASK>/evals/`, so they are written before the code, approved and locked at
Gate A, and off-limits to the implementer like any acceptance test.

## The parts of an eval

| Part | Where | Notes |
|---|---|---|
| Cases | `<name>.dev.jsonl`, `<name>.holdout.jsonl` | One JSON object per line: `input`, `expected`, optional `id` and `category` |
| Task | `task="package.module:function"` in `evals.py` | Called once per case with the case's `input` |
| Grader | `grader=...` in `evals.py` | Turns one output into pass or fail |
| Bar | `threshold`, `rule`, `min_cases`, `floors` | What counts as meeting the criterion |
| Split | development and held-out | The implementer sees and runs only the development cases |

## Orchestrator: when writing the spec

1. **Section 10.** Set *Test type* to `eval` when the criterion is about the quality of model
   output and can only be stated as a rate. Keep deterministic behaviour around the model
   (fallbacks, timeouts, status codes) as `acceptance`, and pure decisions as `formal`.
2. **Section 10, "Eval criteria" table.** For each such criterion give the metric, the
   threshold, the decision rule, the minimum number of held-out cases, any category floors,
   the grader, and the model and settings. Choose the numbers knowingly:

   | Held-out cases | A measured 0.90 means the true rate is probably between |
   |---|---|
   | 20 | 0.70 and 0.97 |
   | 40 | 0.77 and 0.96 |
   | 100 | 0.83 and 0.94 |
   | 200 | 0.85 and 0.93 |

   `point` passes when the measured score reaches the threshold, so a lucky run can pass.
   `lower_bound` passes only when the low end of that range reaches it, which needs many
   more cases: at a threshold of 0.90, twenty perfect answers out of twenty still fail.
3. **Section 4.** Name the function under evaluation and its exact input and output.
4. **Section 11.** Add: "Criteria with test type `eval` follow
   `docs/verified-delivery/evals.md`." State what the eval does not cover.
5. Tell the human at Gate A to read the cases, not only the bar.

## Acceptance-test author: writing the eval

Create `tests/acceptance/<TASK>/evals/evals.py` from `docs/templates/evals-definition.py`, and
the two case files.

- **Write cases from the spec, not from what a model happens to do.** Decide the expected
  outcome for each input yourself. If the spec does not determine it, report a spec gap.
- **Cover the space.** Every intent or outcome type the criterion names, typos and odd
  phrasing, boundary values, and inputs the feature must refuse or flag. Put a `category` on
  each case so weak areas show up, and use `floors` where the spec sets one.
- **Split honestly.** Development and held-out cases cover the same categories in similar
  proportions and share no input. The held-out set has at least `min_cases` cases.
- **Prefer a code grader.** `fields_equal`, `exact`, `set_equal`, `numeric_close`, `contains`
  and `matches` are provided; a custom function in `evals.py` is fine. Grade the structure of
  the output wherever it has one. Do not write a grader that calls a model.
- **Name each eval with its criterion ID first** (`"AC-07 intent is parsed correctly"`). A
  criterion with test type `eval` and no eval citing it fails the run.
- The task does not exist yet, so a run reports `NOT_EXECUTED: cannot import task`. That is
  the expected state at Gate A. The lock covers `evals.py` and both case files.
- Report the number of cases per split and per category to the orchestrator.

## Implementer

- Build the function named in `evals.py` with the exact signature the spec gives.
- Iterate with `scripts/test-evals.sh <TASK>`. It runs the development cases and lists the
  ones that fail.
- You may not read the held-out cases or run the held-out split; the role guard refuses both.
  Do not copy development cases into a prompt as examples: the held-out cases resemble them,
  and a prompt that memorises them will score well there and badly in use.
- When the model is unreachable, the task must raise `evalkit.Unavailable` (or let the
  connection error through), never return a made-up answer.
- You cannot change a case, the grader or the threshold. If a case's expected answer is wrong
  according to the spec, report it as a spec defect.

## Independent verifier

- `scripts/verify-feature.sh <TASK>` runs the held-out split and adds an `evals` row. Its
  evidence log has the aggregates; the per-case results are in the file named on the log's
  `# per-case results:` line.
- **Audit the cases against the criterion.** Are the expected answers what the spec says? Are
  the categories the spec cares about present in the held-out set? Is anything trivially easy?
- **Compare the two splits.** Run `scripts/test-evals.sh <TASK>` as well. A development score
  far above the held-out score suggests the feature was tuned to the development cases.
- **Look for leakage.** Search the implementation and its prompts for text copied from the
  case files.
- **Read a sample of the failures** in the per-case file and say what kind of mistakes they are.
- `NOT_EXECUTED` is not a pass. If no model was reachable, the criterion is UNVERIFIED.
- In the report give, for each evaluated criterion: score, passes and cases, the 95% interval,
  the rule and threshold, the model, and the date.

## Statuses

| Status | Exit | When |
|---|---|---|
| PASSED | 0 | The rule is met on the held-out set, every category floor holds, and there are at least `min_cases` cases |
| FAILED | 1 | The score or a floor is below the bar, or a declared `eval` criterion has no eval |
| NOT_EXECUTED | 3 | The task raised `Unavailable`, the model was unreachable for every case, a required environment variable is unset, there are too few held-out cases, or the task cannot be imported yet |

CI has no model unless the project provides one, so evals report NOT_EXECUTED there and the
run is INCOMPLETE. That is deliberate: a build without a measured score must not look green.
Provide a model in CI (a local one, or a key stored as a secret), or accept the incomplete
status and rely on the held-out run recorded in the completion report.

## Limits

- **Held-out secrecy is best effort.** File-tool reads and commands that name the held-out
  files are refused for the implementer, but shell access is checked by pattern only.
- **Aggregates are visible.** The implementer can see the held-out score through
  `verify-feature.sh`. Repeating that many times while adjusting a prompt is slow tuning
  against the held-out set; the verifier's comparison of the two splits is the check.
- **Scores drift.** A hosted model can change behind the same name. A locked eval can start
  failing with no change to the code, which is information, not a false alarm.
- **Small sets say little.** See the table above before agreeing a threshold.
- Model graders, repeated runs per case and replay of recorded outputs are not supported yet.
