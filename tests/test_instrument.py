"""Instrumentation: span() nesting, llm() tracing, LangChain SpanBridge."""
import pytest

from llmsmith.core.tracer import Tracer
from llmsmith.instrument import current_tracer, llm, span
from llmsmith.integrations.langchain import SpanBridge, _extract_usage


@pytest.fixture
def tracer():
    t = Tracer(trial_id="t-test")
    token = current_tracer.set(t)
    yield t
    current_tracer.reset(token)


async def test_span_records_timing_and_nesting(tracer):
    with span("outer", "node", input="q") as h:
        with span("inner-tool", "tool"):
            pass
        h.set_output("done")
    assert len(tracer.spans) == 2
    inner, outer = tracer.spans           # inner finishes first
    assert inner.name == "inner-tool" and inner.span_type == "tool"
    assert outer.name == "outer" and outer.span_type == "node"
    assert inner.parent_span_id == outer.id
    assert outer.parent_span_id is None
    assert outer.message_out == {"output": "done"}


async def test_llm_nests_inside_span(tracer):
    with span("reason", "node"):
        resp = await llm("what is 2+2?", model="mock/demo-70b")
    assert resp.text
    llm_spans = [s for s in tracer.spans if s.span_type == "llm"]
    node_spans = [s for s in tracer.spans if s.span_type == "node"]
    assert len(llm_spans) == 1 and len(node_spans) == 1
    assert llm_spans[0].parent_span_id == node_spans[0].id
    assert llm_spans[0].prompt_tokens is not None     # tokens tracked


async def test_span_records_errors(tracer):
    with pytest.raises(ValueError):
        with span("boom", "tool"):
            raise ValueError("nope")
    assert tracer.spans[0].status == "error"
    assert "nope" in tracer.spans[0].error


async def test_span_is_noop_without_tracer():
    with span("nothing", "tool") as h:
        assert h is None                  # graceful outside a trial


async def test_llm_works_without_tracer():
    resp = await llm("hello", model="mock/demo-small")
    assert resp.text                      # still routed, just untraced


def test_span_bridge_maps_callback_tree():
    """LangGraph-shaped event stream: graph → node → llm/tool, by run ids."""
    t = Tracer(trial_id="t-bridge")
    b = SpanBridge(t)
    b.start("r1", None, "LangGraph", "node", {"q": "hi"})
    b.start("r2", "r1", "agent", "node", None)
    b.start("r3", "r2", "ChatOpenAI", "llm", "messages")
    b.end("r3", output="4", model="gpt-4o-mini", prompt_tokens=12, completion_tokens=3)
    b.start("r4", "r1", "tavily_search", "tool", "query")
    b.end("r4", output="results")
    b.end("r2")
    b.end("r1", output={"answer": "4"})

    spans = {s.name: s for s in t.spans}
    assert spans["ChatOpenAI"].parent_span_id == spans["agent"].id
    assert spans["agent"].parent_span_id == spans["LangGraph"].id
    assert spans["tavily_search"].parent_span_id == spans["LangGraph"].id
    assert spans["ChatOpenAI"].prompt_tokens == 12
    assert spans["ChatOpenAI"].model == "gpt-4o-mini"


def test_span_bridge_filters_langgraph_noise():
    t = Tracer(trial_id="t-noise")
    b = SpanBridge(t)
    b.start("r1", None, "ChannelWrite<messages>", "node")
    b.end("r1")
    b.start("r2", None, "__start__", "node")
    b.end("r2")
    assert t.spans == []


def test_extract_usage_from_llm_output_dict():
    class FakeResp:
        llm_output = {"model_name": "gpt-4o-mini",
                      "token_usage": {"prompt_tokens": 7, "completion_tokens": 2}}
        generations = []
    model, p, c = _extract_usage(FakeResp())
    assert (model, p, c) == ("gpt-4o-mini", 7, 2)


# ── @traced_tool / @traced_node decorators ─────────────────────────────────────────
async def test_tool_decorator_traces_and_logs(tracer):
    from llmsmith.instrument import current_tool_log, traced_tool

    @traced_tool(name="search-docs")
    async def search(query: str, limit: int = 3) -> str:
        return f"{limit} results for {query}"

    log_token = current_tool_log.set([])
    try:
        out = await search("lamps")
        log = current_tool_log.get()
    finally:
        current_tool_log.reset(log_token)

    assert out == "3 results for lamps"
    sp = tracer.spans[0]
    assert sp.name == "search-docs" and sp.span_type == "tool"
    assert sp.message_out == {"output": "3 results for lamps"}
    assert log == [{"name": "search-docs",
                    "args": {"query": "lamps", "limit": 3}, "ok": True,
                    "result": "3 results for lamps"}]


async def test_tool_decorator_bare_and_sync(tracer):
    from llmsmith.instrument import current_tool_log, traced_node, traced_tool

    @traced_tool
    def lookup(key: str) -> str:
        return key.upper()

    @traced_node
    def format_step(text: str) -> str:
        return text + "!"

    log_token = current_tool_log.set([])
    try:
        assert format_step(lookup("hi")) == "HI!"
        log = current_tool_log.get()
    finally:
        current_tool_log.reset(log_token)

    names = {(s.name, s.span_type) for s in tracer.spans}
    assert names == {("lookup", "tool"), ("format_step", "node")}
    assert [c["name"] for c in log] == ["lookup"]     # nodes don't log as tools


async def test_tool_error_logged_not_ok(tracer):
    from llmsmith.instrument import current_tool_log, traced_tool

    @traced_tool
    def broken(x: str) -> str:
        raise RuntimeError("boom")

    log_token = current_tool_log.set([])
    try:
        with pytest.raises(RuntimeError):
            broken("a")
        log = current_tool_log.get()
    finally:
        current_tool_log.reset(log_token)
    assert log[0]["ok"] is False
    assert tracer.spans[0].status == "error"


# ── TOOL_CALLS grader ────────────────────────────────────────────────
async def test_tool_calls_grader():
    from llmsmith.core.eval_types import EvalType
    from llmsmith.core.graders.base import GraderContext, get_grader

    g = get_grader(EvalType.TOOL_CALLS)
    log = [{"name": "retrieve-docs", "args": {"question": "price?"}, "ok": True},
           {"name": "send-email", "args": {"to": "x"}, "ok": True}]

    def ctx(**params):
        return GraderContext(trial_id="t", tool_log=log, params=params)

    r = await g.grade("out", ["retrieve-docs"], ctx())
    assert r.passed and r.score == 1.0

    r = await g.grade("out", ["retrieve-docs", "escalate"], ctx())
    assert not r.passed and r.score == 0.5 and "escalate" in r.detail

    r = await g.grade("out", [{"name": "retrieve-docs",
                               "params": {"question": "price?"}}], ctx())
    assert r.passed

    r = await g.grade("out", [{"name": "retrieve-docs",
                               "params": {"question": "other"}}], ctx())
    assert not r.passed

    r = await g.grade("out", ["retrieve-docs"], ctx(strict=True))
    assert not r.passed and "send-email" in r.detail   # extra call penalised

    r = await g.grade("out", ["send-email", "retrieve-docs"], ctx(ordered=True))
    assert not r.passed and "out of order" in r.detail


# ── LangChain universal fallback adapter ─────────────────────────────
def test_unknown_provider_resolves_to_langchain_fallback():
    from llmsmith.core.router import LangChainAdapter, ModelRouter

    router = ModelRouter()
    adapter, name = router.resolve("groq/llama-3.3-70b")
    assert isinstance(adapter, LangChainAdapter)
    assert name == "groq:llama-3.3-70b"          # init_chat_model format
    # built-ins still win
    adapter2, name2 = router.resolve("mock/demo-small")
    assert adapter2.name == "mock" and name2 == "demo-small"


async def test_langchain_fallback_errors_helpfully_when_not_installed():
    import importlib.util

    from llmsmith.core.router import ModelRouter, ProviderError

    if importlib.util.find_spec("langchain") is not None:
        pytest.skip("langchain installed — helpful-error path not reachable")
    router = ModelRouter()
    with pytest.raises(ProviderError, match="llmsmith\\[langchain\\]"):
        await router.call([{"role": "user", "content": "hi"}],
                          "groq/llama-3.3-70b")


def test_langchain_adapter_classifies_auth_errors():
    from llmsmith.core.router import AuthError, LangChainAdapter, ProviderError

    a = LangChainAdapter()
    assert isinstance(a._classify(Exception("Invalid API key provided")), AuthError)
    assert isinstance(a._classify(Exception("401 Unauthorized")), AuthError)
    assert isinstance(a._classify(Exception("rate limit exceeded")), ProviderError)
