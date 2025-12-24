from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

# Keep this relative so resolution uses the *current* working directory.
# Tests (and callers) may chdir to isolate runs.
SANDBOX_ROOT = Path("sandbox")


def _safe_path(rel_path: str) -> Path:
    p = (SANDBOX_ROOT / rel_path).resolve()
    if not str(p).startswith(str(SANDBOX_ROOT.resolve())):
        raise ValueError("Path escapes sandbox.")
    return p


def fs_read_text(args: Dict[str, Any]) -> Dict[str, Any]:
    p = _safe_path(args["path"])
    if not p.exists():
        return {"path": str(p), "text": "", "exists": False}
    return {"path": str(p), "text": p.read_text(encoding="utf-8"), "exists": True}


def fs_write_text(args: Dict[str, Any]) -> Dict[str, Any]:
    p = _safe_path(args["path"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(args["text"], encoding="utf-8")
    return {"path": str(p), "bytes_written": len(args["text"].encode("utf-8"))}
