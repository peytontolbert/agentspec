# Integrating a Real LLM

The framework expects an `LLMClient`:

```python
class LLMClient(ABC):
    def chat(self, messages: list[dict[str,str]]) -> str:
        ...
```

The runtime expects the model to return a **single JSON object** per turn:

- tool call:
  `{"action":"tool_name","args":{...}}`
- final:
  `{"action":"final","output":"...","checks":[...],"assumptions":[...]}`

## Tips that matter in practice

- Use **strict JSON mode** if your provider supports it.
- Add retries for:
  - invalid JSON
  - schema mismatches
- Prefer a small "planner" model + larger "critic" model.
- Log all prompts + responses into trace artifacts.

## Hugging Face Transformers example (Meta Llama 3.2 3B)

This repo includes a `TransformersLLM` implementation you can enable via the CLI.

1) Install extras:

```bash
pip install -e ".[hf]"
```

2) The model is gated; you may need to accept the license and provide an HF token. See:
[`meta-llama/Llama-3.2-3B`](https://huggingface.co/meta-llama/Llama-3.2-3B)

3) Run (loads + optionally warms up the model at startup):

```bash
export HF_TOKEN="..."
export AGENT_ACTIONS_HF_CACHE_DIR="/data/checkpoints"
agent-actions run --llm transformers --hf-model meta-llama/Llama-3.2-3B-Instruct --spec examples/specs/echo_agent.json --goal "Write hello to sandbox/hi.txt then read it"
```
