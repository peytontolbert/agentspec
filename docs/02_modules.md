# Modules

## spec.py
Defines AgentSpec, ToolSpec, EvalSuite.

## registry.py
Executable Tool wrappers + discovery for the model.

## policy.py
Budget + allowlists + confirmation requirements.

## runtime.py
Deterministic loop that validates, enforces policy, executes tools, emits final.

## trace.py
Trace format (JSONL) for tool calls/results/errors/final.

## replay.py
Replay traces for deterministic debugging.

## evals.py
Eval harness that runs the spec suite and checks criteria.

## critic.py
Critic runner (LLM or fallback) that proposes prompt/tool/eval patches.
