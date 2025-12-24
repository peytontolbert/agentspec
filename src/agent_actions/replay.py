from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from agent_actions.trace import Trace


@dataclass
class ReplayResult:
    final: Optional[Dict[str, Any]]
    tool_results: List[Dict[str, Any]]


def replay_trace(trace: Trace) -> ReplayResult:
    tool_results: List[Dict[str, Any]] = []
    final = None
    for e in trace.events:
        if e.kind == "tool_result":
            tool_results.append(e.payload)
        elif e.kind == "final":
            final = e.payload
    return ReplayResult(final=final, tool_results=tool_results)
