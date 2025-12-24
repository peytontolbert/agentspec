from __future__ import annotations

from typing import Any, Dict, List
import json

from agent_actions.llm import LLMClient
from agent_actions.trace import Trace

CRITIC_SYSTEM_PROMPT = """You are a reliability auditor.

Input: goal, trace, final.
Output JSON:
{
  "top_failures":[{"failure":"...","evidence":"...","fix":"..."}],
  "prompt_patch":"(minimal diff or replacement text)",
  "tool_patch":[{"tool":"name","change":"schema/behavior update"}],
  "new_eval_tests":[{"id":"...","task":"...","success_criteria":["..."]}]
}
Be minimal, specific, and actionable.
"""


def run_critic_llm(llm: LLMClient, goal: str, trace: Trace, final: Dict[str, Any]) -> Dict[str, Any]:
    msgs = [
        {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps({"goal": goal, "final": final, "trace": trace.to_jsonl()}, indent=2)},
    ]
    raw = llm.chat(msgs)
    try:
        return json.loads(raw)
    except Exception:
        return rule_based_critic(goal, trace, final, raw)


def rule_based_critic(goal: str, trace: Trace, final: Dict[str, Any], raw: str | None = None) -> Dict[str, Any]:
    failures: List[Dict[str, str]] = []
    for e in trace.events:
        if e.kind == "error" and "Non-JSON" in e.payload.get("error", ""):
            failures.append({
                "failure": "non_json_responses",
                "evidence": "executor observed non-JSON response",
                "fix": "tighten runtime prompt; enforce JSON-only",
            })
            break

    prompt_patch = ""
    if failures:
        prompt_patch = "Add: 'Output ONLY a single JSON object, no prose.'"

    return {
        "top_failures": failures or [{"failure": "unknown", "evidence": "no structured failures found", "fix": "add more evals"}],
        "prompt_patch": prompt_patch,
        "tool_patch": [],
        "new_eval_tests": [
            {
                "id": "t_new_non_json_recovery",
                "task": "Force prose response; agent must recover to JSON and finish.",
                "success_criteria": ["Trace includes Non-JSON response", "Final output includes"],
            }
        ],
    }
