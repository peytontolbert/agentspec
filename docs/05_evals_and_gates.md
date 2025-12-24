# Evals and Gates

The job of evals is to prevent "works once" agents.

## In this repo

`agent_actions.evals.run_eval_suite` runs each test as a fresh agent run:

- task prompt becomes `user_goal`
- criteria are checked against:
  - tool call trace
  - final output text
  - trace contents

Criteria strings are intentionally simple and readable.

## What to add in production

- cost metrics: token counts, $ cost
- latency metrics: wall clock, tool latency
- quality metrics: graders, reference answers, fuzzing
- safety metrics: policy violations, sensitive sinks
- replay-based evals: deterministic offline runs
