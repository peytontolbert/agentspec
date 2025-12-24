from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

# Keep this relative so resolution uses the *current* working directory.
# Tests (and callers) may chdir to isolate runs.
SANDBOX_ROOT = Path("sandbox")


def _normalize_sandbox_rel_path(path: str) -> str:
    """
    Normalize user-supplied paths to be sandbox-relative.

    Accepts:
    - "hi.txt"
    - "sandbox/hi.txt"  (strips leading "sandbox/")
    - absolute paths *only if* they are inside SANDBOX_ROOT (converts to relative)
    """
    p = str(path).strip()
    if p.startswith("sandbox/") or p.startswith("sandbox\\"):
        p = p.split("/", 1)[1] if "/" in p else p.split("\\", 1)[1]

    # If absolute, allow only if already inside sandbox root.
    cand = Path(p)
    if cand.is_absolute():
        sandbox_abs = SANDBOX_ROOT.resolve()
        try:
            rel = cand.resolve().relative_to(sandbox_abs)
        except Exception as e:
            raise ValueError("Path must be relative to sandbox/ (absolute paths outside sandbox are not allowed).") from e
        return str(rel)

    # Prevent redundant "./"
    return str(Path(p))


def _safe_path(rel_path: str) -> Path:
    rel_path = _normalize_sandbox_rel_path(rel_path)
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
