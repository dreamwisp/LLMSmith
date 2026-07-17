"""Call-level tracing (§6). One Tracer per Trial.

Parent spans are tracked with a contextvar, not an instance stack: a stack
breaks when an agent fires tool calls concurrently (interleaved push/pop
mis-parents spans). Spans are recorded on success AND failure, buffered in
memory and persisted by the runner with the trial.
"""
from __future__ import annotations

import contextvars
from dataclasses import dataclass, field
from datetime import datetime, timezone
from time import monotonic_ns
from typing import Any, Callable
from uuid import uuid4

_current_span: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "llmsmith_span", default=None)


def _utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


@dataclass
class SpanRecord:
    id: str
    parent_span_id: str | None
    model: str                    # model id for llm spans; '' for node/tool spans
    status: str
    error: str | None
    messages_in: Any              # messages for llm spans; {'input': ...} otherwise
    message_out: Any | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cost_usd: float | None
    latency_ms: int
    ttft_ms: int | None
    purpose: str                  # trial | judge | synth | label
    started_at: Any
    finished_at: Any
    name: str = ""                # display name: model id, node name, tool name
    span_type: str = "llm"        # llm | judge | tool | node | chain


@dataclass
class Tracer:
    trial_id: str
    redact: Callable[[Any], Any] = staticmethod(lambda x: x)
    spans: list[SpanRecord] = field(default_factory=list)

    async def traced_call(self, router, messages: list[dict], model: str,
                          purpose: str = "trial", **kwargs):
        span_id = uuid4().hex
        parent = _current_span.get()
        token = _current_span.set(span_id)
        started = _utcnow()
        t0 = monotonic_ns()
        status, error, response = "ok", None, None
        try:
            response = await router.call(messages, model, purpose=purpose, **kwargs)
            return response
        except Exception as exc:
            status, error = "error", repr(exc)[:2000]
            raise
        finally:
            _current_span.reset(token)
            self.spans.append(SpanRecord(
                id=span_id,
                parent_span_id=parent,
                model=model,
                status=status,
                error=error,
                messages_in=self.redact(messages),
                message_out=self.redact(response.raw) if response else None,
                prompt_tokens=response.usage.prompt_tokens if response else None,
                completion_tokens=response.usage.completion_tokens if response else None,
                cost_usd=router.estimate_cost(model, response.usage) if response else None,
                latency_ms=int((monotonic_ns() - t0) / 1e6),
                ttft_ms=response.ttft_ms if response else None,
                purpose=purpose,
                started_at=started,
                finished_at=_utcnow(),
                name=model,
                span_type="judge" if purpose == "judge" else "llm",
            ))
