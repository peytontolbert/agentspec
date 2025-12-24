from __future__ import annotations

from typing import Any, Dict, List
import json
import time

from agent_actions.llm import LLMClient
from agent_actions.registry import ToolRegistry
from agent_actions.validate import validate_action, validate_args
from agent_actions.trace import Trace
from agent_actions.policy import PolicyEngine


def run_agent(
    llm: LLMClient,
    system_prompt: str,
    user_goal: str,
    registry: ToolRegistry,
    policy: PolicyEngine,
    artifacts_dir: str = "artifacts",
) -> Dict[str, Any]:
    start = time.time()
    trace = Trace()
    tool_calls = 0

    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_goal},
        {"role": "user", "content": "Available tools:\n" + json.dumps(registry.list_specs(), indent=2)},
    ]
    trace.add("meta", {"goal": user_goal, "tools": list(registry.names())})

    for step in range(policy.budget.max_steps):
        ok, why = policy.check_budget(step=step, tool_calls=tool_calls, start_time=start)
        if not ok:
            final = {"action": "final", "output": f"Stopped: {why}", "checks": [], "assumptions": []}
            trace.add("final", final)
            trace.save(f"{artifacts_dir}/trace.jsonl")
            return {"final": final, "trace_path": f"{artifacts_dir}/trace.jsonl"}

        raw = llm.chat(messages)
        try:
            action_obj = json.loads(raw)
        except Exception:
            trace.add("error", {"step": step, "error": "Non-JSON response", "raw": raw[:2000]})
            messages.append({"role": "user", "content": "Your last message was not valid JSON. Output ONLY a JSON object."})
            continue

        ok, why = validate_action(action_obj, registry.names())
        if not ok:
            trace.add("error", {"step": step, "error": why, "action_obj": action_obj})
            messages.append({"role": "user", "content": f"Invalid action: {why}. Output ONLY corrected JSON."})
            continue

        if action_obj["action"] == "final":
            trace.add("final", action_obj)
            trace.save(f"{artifacts_dir}/trace.jsonl")
            return {"final": action_obj, "trace_path": f"{artifacts_dir}/trace.jsonl"}

        tool_name = action_obj["action"]
        args = action_obj["args"]

        tool = registry.get(tool_name)
        ok, why = validate_args(args, tool.args_schema)
        if not ok:
            trace.add("error", {"step": step, "error": f"Invalid args: {why}", "tool": tool_name, "args": args})
            messages.append({"role": "user", "content": f"Invalid args for {tool_name}: {why}. Output ONLY corrected JSON."})
            continue

        decision = policy.authorize_tool(tool_name, args)
        if not decision.allowed:
            trace.add("error", {"step": step, "error": f"Policy denied tool: {decision.reason}", "tool": tool_name})
            messages.append({"role": "user", "content": f"Tool denied by policy: {decision.reason}. Choose another action."})
            continue

        if decision.requires_confirmation and "confirm:" not in user_goal.lower():
            trace.add("error", {"step": step, "error": f"Confirmation required for {tool_name}", "tool": tool_name})
            messages.append({"role": "user", "content": f"{tool_name} requires user confirmation. Ask for confirmation or choose safe alternative."})
            continue

        trace.add("tool_call", action_obj)
        tool_calls += 1
        try:
            result = tool.fn(args)
        except Exception as e:
            trace.add("error", {"step": step, "tool": tool_name, "error": str(e)})
            messages.append({"role": "user", "content": f"Tool {tool_name} failed: {e}. Recover safely."})
            continue

        trace.add("tool_result", {"tool": tool_name, "result": result})
        messages.append({"role": "assistant", "content": json.dumps(action_obj)})
        messages.append({"role": "user", "content": f"Tool result ({tool_name}): {json.dumps(result)[:6000]}"})

    final = {"action": "final", "output": "Stopped: step limit reached", "checks": [], "assumptions": []}
    trace.add("final", final)
    trace.save(f"{artifacts_dir}/trace.jsonl")
    return {"final": final, "trace_path": f"{artifacts_dir}/trace.jsonl"}
