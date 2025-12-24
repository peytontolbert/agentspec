# Trace and Replay

## Trace format (JSONL)

Every run emits `trace.jsonl` containing events:

- meta (goal, tools, config)
- tool_call
- tool_result
- error
- final

JSONL is chosen because:

- append-only
- easy to stream
- friendly to log pipelines

## Replay

Replay lets you:

- reproduce bugs deterministically
- regression test without side effects
- compare behavior across prompt/spec versions

In this reference repo, replay reads recorded tool results.
A production system can support:
- "tool result mocking" (skip tool execution)
- "partial replay" (re-run only some tools)
- "trace diffing" (behavior deltas)
