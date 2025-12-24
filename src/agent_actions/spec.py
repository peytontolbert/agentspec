from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import json


@dataclass(frozen=True)
class ToolSpec:
    """Declarative tool description for AgentSpec."""
    name: str
    description: str
    args_schema: Dict[str, Any]
    returns_schema: Dict[str, Any]
    safety_notes: str


@dataclass(frozen=True)
class EvalTest:
    """One eval task plus success criteria (string predicates)."""
    id: str
    task: str
    success_criteria: List[str]


@dataclass(frozen=True)
class EvalSuite:
    """Collection of eval tests."""
    tests: List[EvalTest]


@dataclass(frozen=True)
class AgentSpec:
    """Portable, versioned agent spec."""
    agent_name: str
    purpose: str
    system_prompt: str
    tools: List[ToolSpec]
    eval_suite: EvalSuite
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "purpose": self.purpose,
            "system_prompt": self.system_prompt,
            "tools": [t.__dict__ for t in self.tools],
            "eval_suite": {"tests": [e.__dict__ for e in self.eval_suite.tests]},
            "metadata": self.metadata or {},
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "AgentSpec":
        tools = [ToolSpec(**t) for t in d["tools"]]
        tests = [EvalTest(**t) for t in d["eval_suite"]["tests"]]
        return AgentSpec(
            agent_name=d["agent_name"],
            purpose=d["purpose"],
            system_prompt=d["system_prompt"],
            tools=tools,
            eval_suite=EvalSuite(tests=tests),
            metadata=d.get("metadata") or {},
        )

    def dumps(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @staticmethod
    def loads(s: str) -> "AgentSpec":
        return AgentSpec.from_dict(json.loads(s))
