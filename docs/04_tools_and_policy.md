# Tools and Policy

## Tool contract

A tool is a pure Python function:

- Input: `dict` (JSON-serializable)
- Output: `dict` (JSON-serializable)
- Never prints secrets; never returns unserializable objects.

In code, tools are wrapped as `agent_actions.registry.Tool`, which includes:

- `args_schema`: a small JSON-schema-like subset for validation
- `returns_schema`: documentation and (optionally) future validation
- `safety_notes`: human-readable warning / constraints

## Sandboxing

This repo includes `fs_read_text` / `fs_write_text` that are sandboxed to `./sandbox`.

Key guard:

- Resolve the path
- Reject if it escapes the sandbox root

## PolicyEngine

Policy is the *hard guardrail* (not prompt-based). It is responsible for:

- allowlisting tools
- requiring confirmations for destructive tools (like writes)
- enforcing budgets:
  - steps
  - tool calls
  - wall time

Where to extend:

- URL allowlists (http)
- command allowlists (exec)
- rate limits
- per-tool quotas
- approval workflows (human-in-the-loop)
