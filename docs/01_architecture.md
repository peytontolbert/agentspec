# Architecture

Agent Actions turns agents into **versioned artifacts** with **CI gates**.

```mermaid
flowchart TD
  Spec[AgentSpec] --> Exec[Runtime Executor]
  Exec --> Trace[Trace JSONL]
  Trace --> Replay[Replay / Debug]
  Trace --> Eval[Eval Harness]
  Eval --> Critic[Critic]
  Critic --> Patch[Patch Proposal]
  Patch --> Spec
```

## Design principles

1. Tools are real: every side effect is a tool call.
2. Runtime validates: JSON contract + args schemas + policy.
3. Traces are first-class: every run produces replayable artifacts.
4. Evals gate releases: agent changes are regression-tested like code.
