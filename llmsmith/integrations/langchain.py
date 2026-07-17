"""LangChain / LangGraph integration — callbacks become LLMSmith spans.

LangGraph executes nodes through Pregel, but every node, tool, and model call
already surfaces through LangChain's callback system with a run_id +
parent_run_id tree — that is the supported hook, no Pregel internals needed.

Usage inside an @eval function (any LangChain/LangGraph code):

    from llmsmith.integrations.langchain import callback_handler

    @eval(name="my-graph-agent", ...)
    async def run_graph(question: str) -> str:
        handler = callback_handler()          # binds to the ambient tracer
        result = await graph.ainvoke(
            {"messages": [("user", question)]},
            config={"callbacks": [handler]},
        )
        return result["messages"][-1].content

Every graph node shows up as a `node` span, tools as `tool` spans, and model
calls as `llm` spans with token usage — all nested by parent_run_id, all
visible in the trial's waterfall.

Requires the optional dependency:  pip install "llmsmith[langchain]"
"""
from __future__ import annotations

from datetime import datetime, timezone
from time import monotonic_ns
from typing import Any
from uuid import uuid4

from llmsmith.core.tracer import SpanRecord, Tracer
from llmsmith.core import tracer as tracer_module
from llmsmith.instrument import _preview, current_tracer

# LangGraph plumbing that would drown the waterfall in noise
_IGNORED_PREFIXES = ("ChannelWrite", "_write", "__start__", "__end__",
                     "RunnableSequence", "RunnableLambda", "Branch")


def _utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class SpanBridge:
    """Framework-free core: maps (run_id, parent_run_id) event pairs onto
    SpanRecords. The LangChain handler below is a thin shim over this, so the
    mapping logic is testable without langchain installed."""

    def __init__(self, tracer: Tracer):
        self.tracer = tracer
        self._open: dict[str, dict] = {}   # run_id -> span bookkeeping

    @staticmethod
    def _ignored(name: str) -> bool:
        return any(name.startswith(p) for p in _IGNORED_PREFIXES)

    def start(self, run_id: str, parent_run_id: str | None, name: str,
              span_type: str, payload: Any = None) -> None:
        if self._ignored(name):
            return
        parent = self._open.get(str(parent_run_id) or "", {}).get("span_id") \
            if parent_run_id else None
        if parent is None:
            # root of the framework tree nests under the current LLMSmith span
            parent = tracer_module._current_span.get()
        self._open[str(run_id)] = {
            "span_id": uuid4().hex, "parent": parent, "name": name,
            "span_type": span_type, "payload": _preview(payload),
            "started": _utcnow(), "t0": monotonic_ns(),
        }

    def end(self, run_id: str, output: Any = None, error: str | None = None,
            model: str = "", prompt_tokens: int | None = None,
            completion_tokens: int | None = None) -> None:
        info = self._open.pop(str(run_id), None)
        if info is None:
            return
        if info["span_type"] == "tool":
            # framework tools are gradable by TOOL_CALLS checks too
            from llmsmith.instrument import record_tool_call
            record_tool_call(info["name"], {"input": info["payload"]},
                             ok=error is None,
                             result=_preview(output, 300) if output is not None else None)
        self.tracer.spans.append(SpanRecord(
            id=info["span_id"], parent_span_id=info["parent"], model=model,
            status="error" if error else "ok", error=error,
            messages_in={"input": info["payload"]},
            message_out={"output": _preview(output)} if output is not None else None,
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            cost_usd=None,
            latency_ms=int((monotonic_ns() - info["t0"]) / 1e6), ttft_ms=None,
            purpose="trial", started_at=info["started"], finished_at=_utcnow(),
            name=info["name"], span_type=info["span_type"],
        ))


def _extract_usage(response: Any) -> tuple[str, int | None, int | None]:
    """Best-effort model id + token usage from a LangChain LLMResult."""
    model, p_tok, c_tok = "", None, None
    llm_output = getattr(response, "llm_output", None) or {}
    model = llm_output.get("model_name") or llm_output.get("model") or ""
    usage = llm_output.get("token_usage") or {}
    if usage:
        p_tok = usage.get("prompt_tokens")
        c_tok = usage.get("completion_tokens")
    try:  # newer path: usage_metadata on the AIMessage
        gen = response.generations[0][0]
        meta = getattr(getattr(gen, "message", None), "usage_metadata", None)
        if meta:
            p_tok = p_tok or meta.get("input_tokens")
            c_tok = c_tok or meta.get("output_tokens")
        if not model:
            rmeta = getattr(getattr(gen, "message", None), "response_metadata", {})
            model = rmeta.get("model_name", "")
    except (IndexError, AttributeError, TypeError):
        pass
    return model, p_tok, c_tok


def callback_handler(tracer: Tracer | None = None):
    """Build a LangChain BaseCallbackHandler bound to the given tracer, or to
    the ambient one when running inside an LLMSmith trial."""
    tracer = tracer or current_tracer.get()
    if tracer is None:
        raise RuntimeError(
            "no active LLMSmith tracer — callback_handler() must be called "
            "inside a running trial (an @eval function), or given a Tracer")
    try:
        from langchain_core.callbacks import BaseCallbackHandler
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "langchain-core is required for this integration: "
            "pip install 'llmsmith[langchain]'") from exc

    bridge = SpanBridge(tracer)

    class LLMSmithCallbackHandler(BaseCallbackHandler):
        run_inline = True   # keep contextvars intact

        # ── chains: LangGraph nodes arrive here, named after the node ──
        def on_chain_start(self, serialized, inputs, *, run_id,
                           parent_run_id=None, **kw):
            name = (serialized or {}).get("name") or kw.get("name") or "chain"
            bridge.start(run_id, parent_run_id, name, "node", inputs)

        def on_chain_end(self, outputs, *, run_id, **kw):
            bridge.end(run_id, output=outputs)

        def on_chain_error(self, error, *, run_id, **kw):
            bridge.end(run_id, error=repr(error)[:2000])

        # ── model calls ────────────────────────────────────────────────
        def on_chat_model_start(self, serialized, messages, *, run_id,
                                parent_run_id=None, **kw):
            name = (serialized or {}).get("name") or "chat_model"
            bridge.start(run_id, parent_run_id, name, "llm", str(messages))

        def on_llm_start(self, serialized, prompts, *, run_id,
                         parent_run_id=None, **kw):
            name = (serialized or {}).get("name") or "llm"
            bridge.start(run_id, parent_run_id, name, "llm", prompts)

        def on_llm_end(self, response, *, run_id, **kw):
            model, p_tok, c_tok = _extract_usage(response)
            bridge.end(run_id, output=str(response)[:2000], model=model,
                       prompt_tokens=p_tok, completion_tokens=c_tok)

        def on_llm_error(self, error, *, run_id, **kw):
            bridge.end(run_id, error=repr(error)[:2000])

        # ── tools ──────────────────────────────────────────────────────
        def on_tool_start(self, serialized, input_str, *, run_id,
                          parent_run_id=None, **kw):
            name = (serialized or {}).get("name") or "tool"
            bridge.start(run_id, parent_run_id, name, "tool", input_str)

        def on_tool_end(self, output, *, run_id, **kw):
            bridge.end(run_id, output=output)

        def on_tool_error(self, error, *, run_id, **kw):
            bridge.end(run_id, error=repr(error)[:2000])

    return LLMSmithCallbackHandler()
