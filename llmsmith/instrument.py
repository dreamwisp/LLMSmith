"""Framework-agnostic instrumentation for code under evaluation.

When the runner executes a registered @eval function it sets the ambient
tracer; everything below then lands in the trial's trace waterfall:

    from llmsmith import eval, llm, span

    @eval(name="my-agent", ...)
    async def my_agent(question: str) -> str:
        with span("retrieve-docs", "tool", input=question):
            docs = my_retriever(question)          # timed as a tool span
        resp = await llm(f"Answer using: {docs}\\n\\nQ: {question}")
        with span("format-answer", "node"):
            return resp.text.strip()

Three integration layers, use whichever fits:
  1. llm(...)  — routed + traced LLM calls (tokens, cost, latency for free)
  2. span(...) — time ANY block: tool calls, graph nodes, retrieval, parsing
  3. llmsmith.integrations.langchain.callback_handler() — LangChain/LangGraph
     callbacks translated into spans automatically (§ integrations)

Outside a trial (no ambient tracer) everything degrades gracefully: span()
is a no-op timer, llm() still works but records nothing.
"""
from __future__ import annotations

import contextvars
import functools
import inspect
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from time import monotonic_ns
from typing import Any, Callable
from uuid import uuid4

from llmsmith.core import tracer as tracer_module
from llmsmith.core.tracer import SpanRecord, Tracer

current_tracer: contextvars.ContextVar[Tracer | None] = contextvars.ContextVar(
    "llmsmith_current_tracer", default=None)

# Per-trial log of tool invocations — feeds GraderContext.tool_log so
# TOOL_CALLS checks can grade WHICH tools were called and with what args.
current_tool_log: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "llmsmith_current_tool_log", default=None)

_router = None  # lazy ModelRouter singleton for llm()


def _utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _preview(value: Any, limit: int = 2000) -> Any:
    """Store a compact, JSON-safe preview of arbitrary span inputs/outputs."""
    if value is None:
        return None
    try:
        text = value if isinstance(value, str) else json.dumps(value, default=str)
    except Exception:
        text = repr(value)
    return text[:limit]


@contextmanager
def span(name: str, span_type: str = "node", input: Any = None):  # noqa: A002
    """Time a block of user code as a trace span. Usable in sync and async
    code (no awaits inside). Nested spans (including llm() calls made inside)
    parent correctly via the same contextvar the tracer uses."""
    tracer = current_tracer.get()
    if tracer is None:
        yield None                     # not inside a trial — free no-op
        return
    span_id = uuid4().hex
    parent = tracer_module._current_span.get()
    token = tracer_module._current_span.set(span_id)
    started = _utcnow()
    t0 = monotonic_ns()
    status, error, output = "ok", None, None

    class _Handle:
        def set_output(self, value: Any) -> None:
            nonlocal output
            output = value

    try:
        yield _Handle()
    except Exception as exc:
        status, error = "error", repr(exc)[:2000]
        raise
    finally:
        tracer_module._current_span.reset(token)
        tracer.spans.append(SpanRecord(
            id=span_id, parent_span_id=parent, model="",
            status=status, error=error,
            messages_in={"input": _preview(input)},
            message_out={"output": _preview(output)} if output is not None else None,
            prompt_tokens=None, completion_tokens=None, cost_usd=None,
            latency_ms=int((monotonic_ns() - t0) / 1e6), ttft_ms=None,
            purpose="trial", started_at=started, finished_at=_utcnow(),
            name=name, span_type=span_type,
        ))


def _bound_args(fn: Callable, args: tuple, kwargs: dict) -> dict:
    """Positional + keyword args as one name→value dict (for tool_log matching)."""
    try:
        bound = inspect.signature(fn).bind(*args, **kwargs)
        bound.apply_defaults()
        return dict(bound.arguments)
    except TypeError:
        return {"args": list(args), **kwargs}


def record_tool_call(name: str, args: dict, ok: bool,
                     result: str | None = None) -> None:
    """Append to the ambient tool log (no-op outside a trial). Also used by
    the LangChain bridge so framework tools are gradable too. `result` is a
    short preview — it becomes evidence for LLM judges (§ graders)."""
    log = current_tool_log.get()
    if log is not None:
        entry = {"name": name, "args": args, "ok": ok}
        if result is not None:
            entry["result"] = result
        log.append(entry)


def _traced_decorator(span_type: str, logs_tools: bool):
    """Factory behind @traced_tool and @traced_node — bare or with args."""
    def decorator(arg: Callable | None = None, *, name: str | None = None,
                  capture_output: bool = True):
        def wrap(fn: Callable) -> Callable:
            label = name or fn.__name__

            if inspect.iscoroutinefunction(fn):
                @functools.wraps(fn)
                async def awrapper(*a, **kw):
                    bound = _bound_args(fn, a, kw)
                    with span(label, span_type, input=bound) as h:
                        try:
                            out = await fn(*a, **kw)
                        except Exception:
                            if logs_tools:
                                record_tool_call(label, bound, ok=False)
                            raise
                        if h and capture_output:
                            h.set_output(out)   # inside the span — recorded on exit
                    if logs_tools:
                        record_tool_call(label, bound, ok=True,
                                         result=_preview(out, 300))
                    return out
                return awrapper

            @functools.wraps(fn)
            def wrapper(*a, **kw):
                bound = _bound_args(fn, a, kw)
                with span(label, span_type, input=bound) as h:
                    try:
                        out = fn(*a, **kw)
                    except Exception:
                        if logs_tools:
                            record_tool_call(label, bound, ok=False)
                        raise
                    if h and capture_output:
                        h.set_output(out)
                if logs_tools:
                    record_tool_call(label, bound, ok=True,
                                     result=_preview(out, 300))
                return out
            return wrapper

        if callable(arg):          # bare usage: @traced_tool
            return wrap(arg)
        return wrap                # with args: @traced_tool(name=...)
    return decorator


# @traced_tool — traces the call as a `tool` span AND records it in the
#     trial's tool log, so TOOL_CALLS checks can grade it.
# @traced_node — traces a pipeline/graph step as a `node` span (no log entry).
#
# Deliberately NOT named `tool`: langchain_core.tools.tool is ubiquitous in
# agent code, and two decorators named `tool` in one file is a footgun.
# LangChain users keep THEIR @tool and get spans + tool-log entries through
# the callback handler; traced_tool is for plain-Python tools.
traced_tool = _traced_decorator("tool", logs_tools=True)
traced_node = _traced_decorator("node", logs_tools=False)


async def llm(messages: str | list[dict], model: str | None = None, **kwargs):
    """Routed LLM call for code under eval. Returns a ModelResponse (.text).
    Inside a trial it is traced automatically — tokens, cost, latency, and
    nesting under any enclosing span()."""
    global _router
    from llmsmith.core.router import ModelRouter
    from llmsmith.settings import get_settings

    if _router is None:
        _router = ModelRouter()
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    model = model or get_settings().models.default

    tracer = current_tracer.get()
    if tracer is not None:
        return await tracer.traced_call(_router, messages, model,
                                        purpose="trial", **kwargs)
    return await _router.call(messages, model, purpose="trial", **kwargs)
