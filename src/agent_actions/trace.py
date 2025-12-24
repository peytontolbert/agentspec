from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List
import json
from pathlib import Path
from datetime import datetime, timezone


@dataclass
class TraceEvent:
    kind: str
    payload: Dict[str, Any]
    ts: str


@dataclass
class Trace:
    events: List[TraceEvent] = field(default_factory=list)

    def add(self, kind: str, payload: Dict[str, Any]) -> None:
        self.events.append(
            TraceEvent(kind=kind, payload=payload, ts=datetime.now(timezone.utc).isoformat())
        )

    def to_jsonl(self) -> str:
        return "\n".join(
            json.dumps({"kind": e.kind, "payload": e.payload, "ts": e.ts})
            for e in self.events
        ) + ("\n" if self.events else "")

    @staticmethod
    def from_jsonl(text: str) -> "Trace":
        tr = Trace()
        for line in text.splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            tr.events.append(TraceEvent(kind=obj["kind"], payload=obj["payload"], ts=obj["ts"]))
        return tr

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_jsonl(), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "Trace":
        return Trace.from_jsonl(Path(path).read_text(encoding="utf-8"))
