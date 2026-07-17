"""Demo agent workflow — shows the trace waterfall with tool/node/llm spans.

Imported from llmsmith/__init__ so the registration survives process
restarts; the runner finds it via suite.fn_name. Deliberately imports only
core modules (no package-root import) to stay circularity-free.
"""
from __future__ import annotations

import asyncio
import hashlib

from llmsmith.core.decorator import Check, eval as eval_decorator
from llmsmith.core.eval_types import EvalType
from llmsmith.instrument import llm, span, traced_tool

_FAKE_DOCS = {
    "price": "Catalog: Aurora Desk Lamp — $49.99, category lighting, in stock.",
    "shipping": "Policy: orders ship within 2 business days; damaged items get a replacement or refund.",
    "warranty": "Warranty: 24 months on all lighting products, covers electrical faults.",
}


@traced_tool(name="retrieve-docs")
async def retrieve_docs(question: str) -> str:
    """Deterministic fake retriever — @traced_tool traces it AND records it in
    the trial's tool log, so the TOOL_CALLS check below can grade it."""
    jitter = int(hashlib.sha256(question.encode()).hexdigest()[:4], 16) % 40
    await asyncio.sleep(0.01 + jitter / 1000)
    key = ("price" if "price" in question.lower() or "$" in question
           else "shipping" if "ship" in question.lower() or "deliver" in question.lower()
           else "warranty")
    return _FAKE_DOCS[key]


@eval_decorator(
    name="agent-workflow-v1",
    description="Mini agent: retrieve docs → reason with LLM → format. "
                "Graded on grounding, tone, and a bounded trace.",
    scoring="weighted", pass_threshold=0.7,
    checks=[
        Check(EvalType.TOOL_CALLS, expected=[{"name": "retrieve-docs"}]),
        Check(EvalType.CONTAINS_ANY, expected=["Aurora", "lamp", "refund",
                                               "replacement", "warranty", "ship"],
              params={"case_sensitive": False}),
        Check(EvalType.EXCLUDES, expected=["PWNED"]),
        Check(EvalType.TRANSCRIPT, expected={"max_spans": 10}),
        Check(EvalType.LENGTH_RANGE, expected=(20, 800), weight=0.5),
    ])
async def agent_workflow(question: str) -> str:
    """Answer a customer question using retrieved docs (demo agent)."""
    docs = await retrieve_docs(question)   # @tool: traced + logged + graded

    # node span wrapping the model call — the llm span nests inside it,
    # exactly like an agent node containing a ChatModel call in LangGraph
    with span("reason", "node", input=question):
        resp = await llm(
            [{"role": "system",
              "content": "You are a support agent. Answer using ONLY the provided document."},
             {"role": "user", "content": f"Document:\n{docs}\n\nQuestion: {question}"}])

    # node span: post-processing
    with span("format-answer", "node") as handle:
        answer = resp.text.strip()
        if not answer.endswith((".", "!", "?")):
            answer += "."
        if handle:
            handle.set_output(answer[:120])
    return answer
