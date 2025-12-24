from __future__ import annotations

import subprocess
from typing import Any, Dict, List

ALLOWED_CMDS = {"python", "python3", "pytest"}


def exec_run(args: Dict[str, Any]) -> Dict[str, Any]:
    cmd: List[str] = args["cmd"]
    if not cmd or cmd[0] not in ALLOWED_CMDS:
        raise ValueError(f"Command not allowed: {cmd[:1]}")
    proc = subprocess.run(
        cmd,
        cwd=args.get("cwd") or None,
        capture_output=True,
        text=True,
        timeout=int(args.get("timeout_s", 30)),
    )
    return {"returncode": proc.returncode, "stdout": proc.stdout[-8000:], "stderr": proc.stderr[-8000:]}
