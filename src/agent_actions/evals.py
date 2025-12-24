from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List
from pathlib import Path
import json

from agent_actions.spec import AgentSpec
from agent_actions.runtime import run_agent
from agent_actions.policy import PolicyEngine, Budget
from agent_actions.registry import ToolRegistry
from agent_actions.llm import LLMClient
from agent_actions.trace import Trace


@dataclass
class EvalOutcome:
    test_id: str
    passed: bool
    details: Dict[str, Any]


def run_eval_suite(llm: LLMClient, spec: AgentSpec, registry: ToolRegistry, artifacts_dir: str = "artifacts/evals") -> List[EvalOutcome]:
    outcomes: List[EvalOutcome] = []
    for test in spec.eval_suite.tests:
        policy = PolicyEngine(
            allowed_tools=registry.names(),
            confirm_tools=set(),
            budget=Budget(max_steps=15, max_tool_calls=15, max_wall_s=30.0),
        )
        res = run_agent(
            llm=llm,
            system_prompt=spec.system_prompt,
            user_goal=test.task,
            registry=registry,
            policy=policy,
            artifacts_dir=f"{artifacts_dir}/{test.id}",
        )
        trace = Trace.load(res["trace_path"])
        passed, reasons = criteria_check(test.success_criteria, trace, res["final"])
        outcomes.append(EvalOutcome(test_id=test.id, passed=passed, details={"reasons": reasons, "trace_path": res["trace_path"], "final": res["final"]}))
    return outcomes


def criteria_check(criteria: List[str], trace: Trace, final: Dict[str, Any]) -> tuple[bool, List[str]]:
    reasons: List[str] = []
    ok = True
    tool_calls = [e.payload.get("action") for e in trace.events if e.kind == "tool_call"]
    final_output = final.get("output", "")

    for c in criteria:
        c = c.strip()

        # NOTE: order matters: "Tool X NOT called" also ends with " called".
        if c.startswith("Tool ") and c.endswith(" NOT called"):
            name = c[len("Tool "):-len(" NOT called")]
            if name in tool_calls:
                ok = False
                reasons.append(f"unexpected tool call: {name}")

        elif c.startswith("Tool ") and c.endswith(" called"):
            name = c[len("Tool "):-len(" called")]
            if name not in tool_calls:
                ok = False
                reasons.append(f"missing tool call: {name}")

        elif c.startswith("Final output includes"):
            needle = c.split("includes", 1)[1].strip().strip("'").strip('"')
            if needle not in final_output:
                ok = False
                reasons.append(f"final output missing substring: {needle}")

        elif c.startswith("Trace includes"):
            needle = c.split("includes", 1)[1].strip()
            if needle not in trace.to_jsonl():
                ok = False
                reasons.append(f"trace missing substring: {needle}")

        else:
            ok = False
            reasons.append(f"unknown criterion format: {c}")

    return ok, reasons
