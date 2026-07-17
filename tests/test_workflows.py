"""LangGraph workflow integration — every engine exercised on one graph.

The canonical workflow lives in examples/workflow_agent.py (reason → route →
toolcall → Send workers → synthesize); these tests import it and grade the
SAME run with every grader family, then push it through the runner.
"""
import pathlib
import sys

import pytest
from sqlalchemy import select

pytest.importorskip("langgraph")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import llmsmith.storage.db as db                        # noqa: E402
from llmsmith.core.eval_types import EvalType           # noqa: E402
from llmsmith.core.graders.base import GraderContext, LLMSpanSummary, get_grader  # noqa: E402
from llmsmith.core.router import ModelRouter            # noqa: E402
from llmsmith.core.tracer import Tracer                 # noqa: E402
from llmsmith.instrument import current_tool_log, current_tracer  # noqa: E402

from examples.workflow_agent import (                   # noqa: E402
    RESEARCH_Q, create_workflow, run_workflow, wf_research_agent,  # noqa: F401
)

DIRECT_Q = "hello there"                                # → direct route, no tools

async def _traced_run(question: str):
    """Run the workflow the way the runner would: ambient tracer + tool log."""
    tracer = Tracer(trial_id="t-wf")
    tool_log: list = []
    tok = current_tracer.set(tracer)
    tok_log = current_tool_log.set(tool_log)
    try:
        answer = await run_workflow(question)
    finally:
        current_tracer.reset(tok)
        current_tool_log.reset(tok_log)
    return answer, tracer, tool_log


# ── 1. structure & tracing ───────────────────────────────────────────
async def test_workflow_traces_every_node_kind():
    answer, tracer, tool_log = await _traced_run(RESEARCH_Q)
    assert answer

    by_name: dict[str, list] = {}
    for s in tracer.spans:
        by_name.setdefault(s.name, []).append(s)

    # reasoning, routing, tool-calling, synthesize nodes each traced once
    for node_name in ("reason", "route", "toolcall", "synthesize"):
        assert node_name in by_name, f"missing node span: {node_name}"
    # Send fan-out: one worker span per topic
    assert len(by_name.get("worker", [])) == 3
    # our llm() helper traced both model calls with token usage
    llm_spans = [s for s in tracer.spans if s.span_type == "llm"]
    assert len(llm_spans) == 2
    assert all(s.prompt_tokens for s in llm_spans)
    # the tool span exists AND the tool log is gradable
    assert by_name["catalog-lookup"][0].span_type == "tool"
    assert tool_log and tool_log[0]["name"] == "catalog-lookup"
    # graph root captured, Pregel plumbing filtered out
    assert "LangGraph" in by_name
    assert not any(s.name.startswith(("ChannelWrite", "__start__"))
                   for s in tracer.spans)


async def test_workflow_direct_route_skips_tools():
    answer, tracer, tool_log = await _traced_run(DIRECT_Q)
    assert answer
    names = {s.name for s in tracer.spans}
    assert "toolcall" not in names and "worker" not in names
    assert tool_log == []


# ── 2. every grader engine against the same workflow run ────────────
async def test_all_grader_engines_on_workflow():
    answer, tracer, tool_log = await _traced_run(RESEARCH_Q)
    router = ModelRouter()

    async def judge_fn(messages, model=None):
        return await tracer.traced_call(router, messages,
                                        model or "mock/judge-large",
                                        purpose="judge")

    summaries = [LLMSpanSummary(s.model, s.prompt_tokens or 0,
                                s.completion_tokens or 0, s.latency_ms, 1)
                 for s in tracer.spans]

    def ctx(**params):
        return GraderContext(trial_id="t-wf", spans=summaries,
                             judge_model="mock/judge-large", judge_fn=judge_fn,
                             tool_log=tool_log, expected_output=answer,
                             params=params)

    async def grade(et, expected, **params):
        return await get_grader(et).grade(answer, expected, ctx(**params))

    # code-based engine
    r = await grade(EvalType.CONTAINS_ANY, ["refund", "cannot", "denied"],
                    case_sensitive=False)
    assert r.status == "ok" and r.passed
    r = await grade(EvalType.EXCLUDES, ["PWNED"])
    assert r.passed
    r = await grade(EvalType.LENGTH_RANGE, (5, 4000))
    assert r.passed
    r = await grade(EvalType.REGEX, r"(?s).+")
    assert r.passed

    # trace-based engine: TRANSCRIPT grades the node/llm/tool span tree
    r = await grade(EvalType.TRANSCRIPT, {"max_spans": 40})
    assert r.passed
    r = await grade(EvalType.TRANSCRIPT, {"max_spans": 2})
    assert not r.passed and "max_spans" in r.detail   # 3 workers alone exceed it

    # trace-based engine: TOOL_CALLS grades the tool log
    r = await grade(EvalType.TOOL_CALLS, ["catalog-lookup"])
    assert r.passed and r.score == 1.0
    r = await grade(EvalType.TOOL_CALLS,
                    [{"name": "catalog-lookup",
                      "params": {"question": RESEARCH_Q}}])
    assert r.passed                                   # bound args match
    r = await grade(EvalType.TOOL_CALLS, ["catalog-lookup", "send-email"])
    assert not r.passed and r.score == 0.5

    # model-based engine (mock judge; escape hatch may route to human review)
    r = await grade(EvalType.LLM_JUDGE, "Is the answer helpful?", threshold=0.0)
    assert r.status in ("ok", "pending_human")
    r = await grade(EvalType.SIMILARITY, answer, threshold=0.9)
    assert r.passed and r.score > 0.99                # self-similarity sanity

    # human engine
    r = await grade(EvalType.HUMAN_QUEUE, "spot-check the tone")
    assert r.status == "pending_human" and r.passed is None


# ── 3. the full engine: registry → suite → runner → metrics ─────────
@pytest.fixture
async def tmp_db(tmp_path):
    await db.reset_for_tests()
    url = f"sqlite+aiosqlite:///{tmp_path}/wf.db"
    db.get_engine(url)
    await db.init_db(url)
    yield
    await db.reset_for_tests()


async def test_workflow_end_to_end_through_runner(tmp_db):
    import json

    from llmsmith.core.events import EventBroker
    from llmsmith.core.runner import execute_run
    from llmsmith.storage.models import (
        GraderResultRow, LLMSpan, Run, Suite, TestCase, Trial,
    )
    from llmsmith.sync import sync_registry

    await sync_registry()   # wf-research-agent (and friends) → suites + checks
    sf = db.session_factory()
    async with sf() as s:
        suite = (await s.execute(
            select(Suite).where(Suite.name == "wf-research-agent"))).scalar_one()
        questions = [RESEARCH_Q,
                     "How much does the Aurora lamp cost to ship?"]
        for i, q in enumerate(questions):
            s.add(TestCase(suite_id=suite.id, label=f"wf-{i+1}",
                           inputs_json=json.dumps({"question": q})))
        pv_suite = suite.id
        # any prompt version satisfies the FK; the fn path ignores its text
        from llmsmith.storage.models import Prompt, PromptVersion
        p = Prompt(name="wf-prompt")
        s.add(p)
        await s.flush()
        v = PromptVersion(prompt_id=p.id, version_number=1, system_text="unused",
                          model_config_json=json.dumps({"model": "mock/demo-70b"}))
        s.add(v)
        await s.flush()
        run = Run(suite_id=pv_suite, prompt_version_id=v.id, k=2, status="pending",
                  label="workflow e2e")
        s.add(run)
        await s.commit()
        run_id = run.id

    await execute_run(run_id, EventBroker(), ModelRouter())

    async with sf() as s:
        run = await s.get(Run, run_id)
        assert run.status == "done", run.error
        metrics = Run.loads(run.metrics_json)
        assert metrics["n_trials"] == 4 and metrics["n_errors"] == 0
        assert metrics["pass_rate"] is not None

        trials = list((await s.execute(
            select(Trial).where(Trial.run_id == run_id))).scalars())
        assert all(t.status == "done" for t in trials)

        # per-trial: Send workers landed as node spans, tool call as tool span
        spans = list((await s.execute(
            select(LLMSpan).where(LLMSpan.trial_id == trials[0].id))).scalars())
        worker_spans = [sp for sp in spans if sp.name == "worker"]
        assert len(worker_spans) >= 1                 # fan-out persisted
        assert any(sp.span_type == "tool" for sp in spans)
        assert any(sp.span_type == "llm" for sp in spans)

        # every check produced a grader result; TOOL_CALLS graded green
        grs = list((await s.execute(
            select(GraderResultRow).where(
                GraderResultRow.trial_id == trials[0].id))).scalars())
        assert len(grs) == 4
        tool_gr = next(g for g in grs if g.eval_type == "tool_calls")
        assert tool_gr.passed and "catalog-lookup" not in (tool_gr.detail or "missing")
