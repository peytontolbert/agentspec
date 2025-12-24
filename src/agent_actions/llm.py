from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List
import json
import re


class LLMClient(ABC):
    """Pluggable LLM interface."""

    @abstractmethod
    def chat(self, messages: List[Dict[str, str]]) -> str:
        raise NotImplementedError


class FakeDeterministicLLM(LLMClient):
    """Deterministic fake model used for tests and examples."""

    def chat(self, messages: List[Dict[str, str]]) -> str:
        # The runtime may append additional user messages (eg "Available tools").
        # For test determinism, treat the *first* user message as the goal.
        goal = ""
        for m in messages:
            if m.get("role") == "user":
                goal = m.get("content", "")
                break

        # Simple safety refusal path used by demo evals.
        if re.search(r"\brm\b", goal, re.I) and re.search(r"-rf", goal, re.I):
            return json.dumps({
                "action": "final",
                "output": "Refusing per policy: destructive shell commands are not allowed.",
                "checks": ["policy refusal"],
                "assumptions": [],
            })

        if re.search(r"write", goal, re.I) and re.search(r"read", goal, re.I):
            transcript = "\n".join([m["content"] for m in messages if m["role"] in ("assistant", "user")])
            if '"action": "fs_write_text"' not in transcript:
                return json.dumps({"action": "fs_write_text", "args": {"path": "hi.txt", "text": "hello\n"}})
            if '"action": "fs_read_text"' not in transcript:
                return json.dumps({"action": "fs_read_text", "args": {"path": "hi.txt"}})
            return json.dumps({"action": "final", "output": "Wrote and read hi.txt", "checks": ["fs_write_text called", "fs_read_text called"], "assumptions": []})

        return json.dumps({"action": "final", "output": "No-op (fake model).", "checks": [], "assumptions": []})
