from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict


def time_now_utc(_: Dict[str, Any]) -> Dict[str, Any]:
    return {"iso": datetime.now(timezone.utc).isoformat()}
