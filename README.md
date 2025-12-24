# Agent Actions (GitHub Actions for Agents) — Python Reference Repo

This repository is a **minimal but real** "GitHub Actions for agents" framework:

- **AgentSpec**: versioned, portable JSON spec describing an agent
- **Tool Registry**: typed tool schemas + runtime validation
- **Policy Engine**: enforce allowlists/denylists, budgets, sandboxing, confirmations
- **Runtime Executor**: deterministic loop (plan → tool → observe → verify → final)
- **Trace + Replay**: JSONL traces you can replay for debugging and regressions
- **Eval Harness**: task suites + regression gates (success, cost, safety)
- **Critic + Patch Proposals**: generate *patch suggestions* from failures
- **CI**: GitHub Actions workflow that runs tests

```mermaid
flowchart TD
  Goal[Goal + Inputs] --> Spec[AgentSpec vN]
  Spec --> Run[Runtime Executor]
  Run --> Trace[Trace Artifacts]
  Trace --> Eval[Eval Gates]
  Eval -->|pass| Release[Release vN+1]
  Eval -->|fail| Critic[Critic]
  Critic --> Patch[Patch Proposals]
  Patch --> Spec
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

pytest

agent-actions run --spec examples/specs/echo_agent.json --goal "Write hello to sandbox/hi.txt then read it"
```

Artifacts are written to `artifacts/` by default.

## Using a real model (Transformers)

The demo default is `FakeDeterministicLLM`. To use Hugging Face Transformers with Meta Llama 3.2 3B:

- Install extras:

```bash
pip install -e ".[dev,hf]"
```

- Ensure you have access to the model and a token if required (the model is gated): see [`meta-llama/Llama-3.2-3B`](https://huggingface.co/meta-llama/Llama-3.2-3B)

- Run (this will **load + warm up** the model on startup for faster first output):

```bash
export HF_TOKEN="..."
export AGENT_ACTIONS_HF_CACHE_DIR="/data/checkpoints"
agent-actions run --llm transformers --hf-model meta-llama/Llama-3.2-3B-Instruct --spec examples/specs/echo_agent.json --goal "Write hello to sandbox/hi.txt then read it"
```

## Next steps

- Plug in a real LLM by implementing `agent_actions.llm.LLMClient`.
- Add real tools (HTTP, DB, vector store) with policies.
- Add more eval suites and run them as gates in CI.
