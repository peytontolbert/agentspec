from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict


@dataclass
class Tool:
    name: str
    description: str
    args_schema: Dict[str, Any]
    returns_schema: Dict[str, Any]
    safety_notes: str
    fn: Callable[[Dict[str, Any]], Dict[str, Any]]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        return self._tools[name]

    def names(self) -> set[str]:
        return set(self._tools.keys())

    def list_specs(self) -> list[dict]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "args_schema": t.args_schema,
                "returns_schema": t.returns_schema,
                "safety_notes": t.safety_notes,
            }
            for t in self._tools.values()
        ]
