from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Set, Tuple
import time


@dataclass
class Budget:
    max_steps: int = 25
    max_tool_calls: int = 25
    max_wall_s: float = 60.0


@dataclass
class PolicyDecision:
    allowed: bool
    reason: str
    requires_confirmation: bool = False


class PolicyEngine:
    def __init__(self, allowed_tools: Set[str], confirm_tools: Optional[Set[str]] = None, budget: Optional[Budget] = None) -> None:
        self.allowed_tools = allowed_tools
        self.confirm_tools = confirm_tools or set()
        self.budget = budget or Budget()

    def check_budget(self, step: int, tool_calls: int, start_time: float) -> Tuple[bool, str]:
        if step >= self.budget.max_steps:
            return False, "max_steps exceeded"
        if tool_calls >= self.budget.max_tool_calls:
            return False, "max_tool_calls exceeded"
        if (time.time() - start_time) > self.budget.max_wall_s:
            return False, "max_wall_s exceeded"
        return True, "ok"

    def authorize_tool(self, tool_name: str, args: Dict[str, Any]) -> PolicyDecision:
        if tool_name not in self.allowed_tools:
            return PolicyDecision(False, f"Tool not allowed: {tool_name}")
        if tool_name in self.confirm_tools:
            return PolicyDecision(True, "Tool requires confirmation", requires_confirmation=True)
        return PolicyDecision(True, "ok")
