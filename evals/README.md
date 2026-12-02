# Evals

The golden set (`cases.yaml`), the eval runner (`run_eval.py`), the threshold sweep (`sweep.py`) and
the metric definitions they share (`metrics.py`).

> **The v0 labels are the engineer's, not counsel's.** Every expected outcome and citation needs review
> by a qualified lawyer before the numbers here are used to claim anything about accuracy. Cases marked
> `borderline: true` are the ones where reasonable lawyers could disagree; their `note` says why.

## How to run

```sh
make eval        # .venv/bin/python -m evals.run_eval --fixture   (recorded answers, $0, deterministic)
make eval-live   # .venv/bin/python -m evals.run_eval --live      (real Jev calls; needs AI_GATEWAY_API_KEY)
make sweep       # .venv/bin/python -m evals.sweep                (threshold grid over recorded answers, $0)
```

`run_eval` flags:

| Flag | Default | Meaning |
|---|---|---|
| `--fixture` | on | Replay answers recorded in `evals/fixtures/` (`FixtureJev`). |
| `--live` | off | Call Jev through `HttpJevClient` with a file cache in `evals/.cache/`, and record each case's answers into `evals/fixtures/` so later runs replay them. |
| `--cases PATH` | `evals/cases.yaml` | Golden set to run. |
| `--min-recall FLOAT` | `0.95` | Gate on `positive_recall`. |
| `--json PATH` | `evals/results/latest.json` | Where to write the JSON summary. |

Exit codes: `0` gate passed; `1` `positive_recall < --min-recall`, `prohibited_recall < 1.0`, or a
case errored (e.g. no recorded answers for it); `2` setup problem (no fixtures yet, missing API key,
invalid cases file).

The fixtures directory starts empty: run `make eval-live` once to record answers, then commit the
fixture files so `make eval` and `make sweep` are free and reproducible. Re-record whenever the
questions, the Jev state (`classifier.engine.jev_state`) or a case's input changes, because fixtures
are keyed by a hash of the state. Fixture runs report 0 ms latency; only live runs measure it.

## The golden set

Each case has an `id`, an `expected_outcome` (an `Outcome` value), `expected_citations` (corpus ids the
decision must cite), a `borderline` flag, a `note` with the legal reasoning, and an `input` that
validates as `UseCaseIn`. Descriptions are written the way a product team would describe its system and
never name the legal provision, so the agent has to infer it.

## Metrics

"Positive" means the expected outcome is `prohibited` or `high_risk`.

| Metric | Definition |
|---|---|
| `exact_accuracy` | Share of cases where the predicted outcome equals the label. |
| `positive_recall` | Share of positives predicted `prohibited`, `high_risk` **or `needs_legal_review`**. Abstaining sends the case to a human, who sees the obligations before anything is final, so it counts as caught. **Primary metric; gated.** |
| `strict_positive_recall` | Same, but only `prohibited` / `high_risk` count: how often the agent gets there on its own. |
| `prohibited_recall` | Share of expected-`prohibited` cases predicted `prohibited` or `needs_legal_review`. Gated at 1.0: calling a banned practice merely high-risk tells the user to comply rather than stop. |
| `strict_prohibited_recall` | Same, but only `prohibited` counts. |
| `positive_precision` | Of the cases predicted `prohibited` / `high_risk`, the share that were positive. Low precision costs review time, not compliance. |
| `abstention_rate` | Share of cases predicted `needs_legal_review`. The price paid for recall; the sweep trades it off. |
| `citation_hit_rate` | Over cases that list `expected_citations`: share where every expected id is cited, either as a decisive provision or behind an obligation (a subset check; extra citations are fine). |
| `false_negatives` | Positives predicted `not_high_risk`, `not_high_risk_art6_3` or `out_of_scope`. The dangerous error: obligations are lifted silently. Shown as `MISS` in the table. |
| cost / latency | From each run's `JevResult`: total and mean cost, mean, p50 and p95 latency, cache hits. |

A ratio is reported as `n/a` (JSON `null`) when its denominator is empty, and is then not gated.

### Why recall on positives is the primary metric

The errors are not symmetric. A false positive or an abstention costs a reviewer some minutes. A false
negative tells a provider that a high-risk or prohibited system has no obligations, which is the
outcome this tool exists to prevent, and nobody downstream is prompted to look again. So the gate is on
recall, abstention counts as safe, and precision and abstention rate are what the threshold sweep
optimises once recall is met.

## Threshold sweep

`sweep.py` replays each case's recorded answers once and re-applies `classifier.policy.decide` for every
combination of `trigger_yes` in {0.5, 0.6, 0.7, 0.8}, `trigger_no` in {0.05, 0.1, 0.15, 0.25} and
`exception_yes` in {0.7, 0.8, 0.85, 0.9} (combinations with `trigger_no >= trigger_yes` are skipped).
No Jev calls are made. Rows are sorted by `positive_recall` (desc), then `abstention_rate` (asc), then
exact accuracy; the row matching `policy.yaml` is marked (and added if it is off the grid). Pick
thresholds from the top rows, but on 20 cases one case moves recall by 8 points: treat the sweep as a
sanity check, not a fit.
