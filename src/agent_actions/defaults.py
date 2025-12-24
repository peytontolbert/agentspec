from __future__ import annotations

from agent_actions.registry import ToolRegistry, Tool
from agent_actions.tools_filesystem import fs_read_text, fs_write_text
from agent_actions.tools_exec import exec_run
from agent_actions.tools_time import time_now_utc


def default_registry() -> ToolRegistry:
    reg = ToolRegistry()

    reg.register(Tool(
        name="fs_read_text",
        description="Read a UTF-8 text file from sandbox/. Path must be sandbox-relative (e.g. 'hi.txt', not 'sandbox/hi.txt' or absolute).",
        args_schema={"type":"object","required":["path"],"properties":{"path":{"type":"string"}}},
        returns_schema={"type":"object","properties":{"path":{"type":"string"},"text":{"type":"string"},"exists":{"type":"boolean"}}},
        safety_notes="Sandboxed path only.",
        fn=fs_read_text,
    ))

    reg.register(Tool(
        name="fs_write_text",
        description="Write a UTF-8 text file into sandbox/. Path must be sandbox-relative (e.g. 'hi.txt', not 'sandbox/hi.txt' or absolute).",
        args_schema={"type":"object","required":["path","text"],"properties":{"path":{"type":"string"},"text":{"type":"string"}}},
        returns_schema={"type":"object","properties":{"path":{"type":"string"},"bytes_written":{"type":"integer"}}},
        safety_notes="Overwrites file contents; sandboxed path only.",
        fn=fs_write_text,
    ))

    reg.register(Tool(
        name="exec_run",
        description="Run an allowlisted command with timeout.",
        args_schema={"type":"object","required":["cmd"],"properties":{"cmd":{"type":"array","items":{"type":"string"}},"cwd":{"type":"string"},"timeout_s":{"type":"integer"}}},
        returns_schema={"type":"object","properties":{"returncode":{"type":"integer"},"stdout":{"type":"string"},"stderr":{"type":"string"}}},
        safety_notes="Only python/python3/pytest are allowed.",
        fn=exec_run,
    ))

    reg.register(Tool(
        name="time_now_utc",
        description="Get current UTC time ISO string.",
        args_schema={"type":"object","properties":{}},
        returns_schema={"type":"object","properties":{"iso":{"type":"string"}}},
        safety_notes="No side effects.",
        fn=time_now_utc,
    ))

    return reg
