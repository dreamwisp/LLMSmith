"""In-process SSE event broker — one channel per run."""
from __future__ import annotations

import asyncio
import json
from collections import defaultdict


class EventBroker:
    def __init__(self) -> None:
        self._subs: dict[str, list[asyncio.Queue]] = defaultdict(list)
        self.cancel_requested: set[str] = set()

    def subscribe(self, run_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self._subs[run_id].append(q)
        return q

    def unsubscribe(self, run_id: str, q: asyncio.Queue) -> None:
        try:
            self._subs[run_id].remove(q)
        except ValueError:
            pass

    def publish(self, run_id: str, event: str, data: dict) -> None:
        payload = {"event": event, "data": data}
        for q in list(self._subs.get(run_id, [])):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    def request_cancel(self, run_id: str) -> None:
        self.cancel_requested.add(run_id)

    def is_cancelled(self, run_id: str) -> bool:
        return run_id in self.cancel_requested


def sse_format(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


broker = EventBroker()
