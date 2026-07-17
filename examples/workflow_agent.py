"""LangGraph workflow under eval: reason → route → tools → Send workers.

    START → reason → route ──(decision)──► toolcall ──(Send fan-out)──► worker×N
                        │                                                   │
                        └────────── "direct" ──────────► synthesize ◄───────┘

Run it and see results in the dashboard:

    .venv/bin/python -m examples.workflow_agent    # seed cases + execute a run
    .venv/bin/llmsmith start                       # open http://127.0.0.1:8421

llmsmith.yaml lists this module under `modules:`, so the server imports it at
startup — the ▶ Run eval button on the `wf-research-agent` suite re-runs the
real graph any time. Fully offline (mock provider); requires langgraph.
"""
import operator
from typing import Annotated, TypedDict

from llmsmith import Check, EvalType, eval, llm, traced_tool
from llmsmith.integrations.langchain import callback_handler

_CATALOG = {
    "price": "Aurora Desk Lamp costs $49.99 and is in stock.",
    "shipping": "Orders ship within 2 business days; damaged items get a refund or replacement.",
    "warranty": "Lighting products carry a 24-month warranty covering electrical faults.",
}


@traced_tool(name="catalog-lookup")
def catalog_lookup(question: str) -> str:
    """Tool-calling node's tool: traced span + tool-log entry (gradable)."""
    return f"catalog match for: {question[:60]}"


class WFState(TypedDict, total=False):
    question: str
    plan: str
    route: str
    topics: list[str]
    docs: Annotated[list[str], operator.add]   # reducer: workers append
    answer: str


def create_workflow():
    """Compile the reasoning → routing → tools → Send-workers graph.
    langgraph imports live in here so the module registers its @eval even
    where langgraph is absent (a run would then error per axiom A7)."""
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Send

    async def reason(state: WFState):
        resp = await llm(f"Think step by step and draft a plan to answer: "
                         f"{state['question']}")
        return {"plan": resp.text}

    def route(state: WFState):
        q = state["question"].lower()
        topics = [t for t, hints in {
            "price": ("price", "cost", "$"),
            "shipping": ("ship", "deliver"),
            "warranty": ("warranty", "broken", "damaged"),
        }.items() if any(h in q for h in hints)]
        return {"route": "research" if topics else "direct", "topics": topics}

    def route_decision(state: WFState) -> str:
        return "toolcall" if state["route"] == "research" else "synthesize"

    async def toolcall(state: WFState):
        return {"docs": [catalog_lookup(state["question"])]}

    def fan_out(state: WFState):
        return [Send("worker", {"topic": t}) for t in state["topics"]]

    async def worker(payload: dict):
        topic = payload["topic"]
        return {"docs": [f"{topic}: {_CATALOG[topic]}"]}

    async def synthesize(state: WFState):
        docs = "\n".join(state.get("docs", [])) or "(no docs)"
        resp = await llm("Write a short customer answer using ONLY these "
                         f"documents:\n{docs}\n\nQuestion: {state['question']}")
        return {"answer": resp.text}

    g = StateGraph(WFState)
    g.add_node("reason", reason)
    g.add_node("route", route)
    g.add_node("toolcall", toolcall)
    g.add_node("worker", worker)
    g.add_node("synthesize", synthesize)
    g.add_edge(START, "reason")
    g.add_edge("reason", "route")
    g.add_conditional_edges("route", route_decision,
                            {"toolcall": "toolcall", "synthesize": "synthesize"})
    g.add_conditional_edges("toolcall", fan_out, ["worker"])
    g.add_edge("worker", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile()


_graph = None


async def run_workflow(question: str) -> str:
    global _graph
    if _graph is None:
        _graph = create_workflow()
    handler = callback_handler()   # graph nodes/tools/Send workers → spans
    result = await _graph.ainvoke({"question": question},
                                  config={"callbacks": [handler]})
    return result["answer"]


RESEARCH_Q = ("What is the price and shipping cost for a damaged Aurora "
              "lamp under warranty?")


@eval(
    name="wf-research-agent",
    description="LangGraph reason→route→tools→Send-workers workflow; graded "
                "on tool usage, content, trace size, and length",
    scoring="weighted", pass_threshold=0.6,
    checks=[
        Check(EvalType.TOOL_CALLS, expected=["catalog-lookup"]),
        Check(EvalType.CONTAINS_ANY, expected=["refund", "cannot", "denied"],
              params={"case_sensitive": False}),
        Check(EvalType.TRANSCRIPT, expected={"max_spans": 40}),
        Check(EvalType.LENGTH_RANGE, expected=(5, 4000), weight=0.5),
    ])
async def wf_research_agent(question: str) -> str:
    return await run_workflow(question)


QUESTIONS = [
    RESEARCH_Q,
    "How much does the Aurora lamp cost to ship?",
    "Is a broken lamp covered by warranty, and can you ship a replacement?",
    "What's the price of the Aurora Desk Lamp?",
    "My delivery arrived damaged — what are my options?",
    "Does the $49.99 lamp come with a warranty?",
]


async def seed_and_run(k: int = 2) -> str:
    """Register the suite, add the demo questions, execute one run."""
    import json

    from sqlalchemy import select

    from llmsmith.core.events import broker
    from llmsmith.core.runner import execute_run
    from llmsmith.core.router import ModelRouter
    from llmsmith.storage.db import init_db, session_factory
    from llmsmith.storage.models import Prompt, PromptVersion, Run, Suite, TestCase
    from llmsmith.sync import sync_registry

    await init_db()
    await sync_registry()
    sf = session_factory()
    async with sf() as s:
        suite = (await s.execute(
            select(Suite).where(Suite.name == "wf-research-agent"))).scalar_one()
        existing = set((await s.execute(
            select(TestCase.label).where(TestCase.suite_id == suite.id))).scalars())
        for i, q in enumerate(QUESTIONS):
            label = f"wf-q-{i+1:02d}"
            if label not in existing:
                s.add(TestCase(suite_id=suite.id, label=label,
                               inputs_json=json.dumps({"question": q})))
        pv = (await s.execute(
            select(PromptVersion)
            .where(PromptVersion.is_main_head == True)  # noqa: E712
            .limit(1))).scalar_one_or_none()
        if pv is None:
            p = Prompt(name="wf-agent-prompt")
            s.add(p)
            await s.flush()
            pv = PromptVersion(prompt_id=p.id, version_number=1, is_main_head=True,
                               system_text="(unused — trials execute the @eval fn)",
                               model_config_json=json.dumps({"model": "mock/demo-70b"}))
            s.add(pv)
            await s.flush()
        run = Run(suite_id=suite.id, prompt_version_id=pv.id, k=k, status="pending",
                  label=f"langgraph workflow · Send fan-out · k={k}",
                  config_json=json.dumps({"seed": 1337,
                                          "judge_model": "mock/judge-large"}))
        s.add(run)
        await s.commit()
        run_id = run.id

    await execute_run(run_id, broker, ModelRouter())

    async with sf() as s:
        run = await s.get(Run, run_id)
        print(f"run {run_id}: {run.status}")
        print(f"  pass_rate  {run.pass_rate}")
        print(f"  dashboard  http://127.0.0.1:8421/#/run/{run_id}")
    return run_id


if __name__ == "__main__":
    import asyncio

    asyncio.run(seed_and_run())
