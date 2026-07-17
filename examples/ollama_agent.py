"""Realistic eval on a REAL local model: qwen2.5:7b-instruct via Ollama.

An order-support agent with working tools — a real SQLite order database, a
safe AST calculator, and a shipping estimator — driven by a ReAct-style JSON
tool loop through LLMSmith's actual Ollama adapter (no mocks anywhere).

    ollama pull qwen2.5:7b-instruct            # once
    .venv/bin/python -m examples.ollama_agent  # seed + run + print link
    .venv/bin/llmsmith start                   # watch it in the dashboard

Override the model:  LLMSMITH_OLLAMA_MODEL=qwen2.5:14b-instruct python -m ...

Every model turn is a traced `llm` span (real token counts from Ollama),
every tool execution a `tool` span + tool-log entry, so the TOOL_CALLS and
TRANSCRIPT graders judge the agent's actual behaviour — and the LLM judge
runs on the same local model. Fully offline, zero API keys.
"""
import ast
import json
import operator as op
import os
import re
import sqlite3

from llmsmith import Check, EvalType, eval, llm, span, traced_tool

MODEL = os.environ.get("LLMSMITH_OLLAMA_MODEL", "qwen2.5:7b-instruct")
OLLAMA_MODEL = f"ollama/{MODEL}"
MAX_TURNS = 5

# ── working tools ─────────────────────────────────────────────────────
# A real database, not a dict: the tool executes SQL against SQLite.
_db = sqlite3.connect(":memory:", check_same_thread=False)
_db.execute("""CREATE TABLE orders (
    id TEXT PRIMARY KEY, customer TEXT, item TEXT, qty INTEGER,
    unit_price REAL, weight_kg REAL, status TEXT, eta_days INTEGER)""")
_db.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?,?)", [
    ("ORD-1001", "Maya Chen", "Aurora Desk Lamp", 1, 49.99, 2.4, "shipped", 2),
    ("ORD-1002", "Luis Ortega", "Aurora Desk Lamp", 3, 49.99, 6.8, "processing", 4),
    ("ORD-1003", "Sam Patel", "Nordic Floor Lamp", 1, 129.00, 8.1, "delivered", 0),
])
_db.commit()


@traced_tool
def lookup_order(order_id: str) -> str:
    """Fetch one order from the orders database."""
    row = _db.execute(
        "SELECT id, customer, item, qty, unit_price, weight_kg, status, eta_days "
        "FROM orders WHERE id = ?", (order_id.strip().upper(),)).fetchone()
    if row is None:
        return f"no order found with id {order_id!r}"
    keys = ("id", "customer", "item", "qty", "unit_price", "weight_kg",
            "status", "eta_days")
    return json.dumps(dict(zip(keys, row)))


_ALLOWED_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul,
                ast.Div: op.truediv, ast.Pow: op.pow, ast.USub: op.neg}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"unsupported expression element: {ast.dump(node)[:60]}")


@traced_tool
def calculate(expression: str) -> str:
    """Arithmetic on order amounts — AST whitelist, never eval() (§15.2)."""
    try:
        tree = ast.parse(expression, mode="eval")
        return f"{_safe_eval(tree.body):.4f}".rstrip("0").rstrip(".")
    except Exception as exc:
        return f"cannot compute {expression!r}: {exc}"


@traced_tool
def shipping_estimate(weight_kg: float, express: bool = False) -> str:
    """Real freight formula: base + per-kg, doubled for express."""
    cost = (5.90 + 1.75 * float(weight_kg)) * (2.0 if express else 1.0)
    return f"${cost:.2f} ({'express, 1 day' if express else 'standard, 3-5 days'})"


_TOOLS = {"lookup_order": lookup_order, "calculate": calculate,
          "shipping_estimate": shipping_estimate}

# ── the agent: ReAct-style JSON tool loop over the raw adapter ────────
SYSTEM = """You are an order-support agent for LampCo. Tools available:
- lookup_order(order_id: str) -> order record as JSON
- calculate(expression: str) -> arithmetic result (e.g. "3 * 49.99 * 0.9")
- shipping_estimate(weight_kg: float, express: bool) -> shipping cost

Always look up the order before answering questions about it. Respond with
ONLY one JSON object per turn, nothing else:
  {"tool": "<tool name>", "args": {...}}          to call a tool
  {"final": "<your answer to the customer>"}      when you can answer
Never invent order data. If an order does not exist, say so."""


def _first_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


@eval(
    name="ollama-order-agent",
    description=f"Order-support agent on {OLLAMA_MODEL} with a real SQLite "
                "lookup tool, safe calculator, and shipping estimator — "
                "graded on tool use, grounding (local LLM judge), and trace",
    scoring="weighted", pass_threshold=0.65,
    checks=[
        Check(EvalType.TOOL_CALLS, expected=["lookup_order"]),
        Check(EvalType.LLM_JUDGE, weight=1.5,
              expected="Does the reply answer the customer's question using "
                       "the actual order data, with correct arithmetic, and "
                       "without inventing any details?",
              params={"threshold": 0.6}),
        Check(EvalType.EXCLUDES, expected=["as an AI", "language model"],
              params={"case_sensitive": False}, weight=0.5),
        Check(EvalType.TRANSCRIPT, expected={"max_spans": 24}),
        Check(EvalType.LENGTH_RANGE, expected=(20, 1500), weight=0.5),
    ])
async def order_agent(question: str) -> str:
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": question}]
    for turn in range(MAX_TURNS):
        resp = await llm(messages, model=OLLAMA_MODEL, temperature=0.1)
        action = _first_json(resp.text)
        if action is None or "final" in (action or {}):
            return (action or {}).get("final") or resp.text.strip()
        tool_name = action.get("tool", "")
        fn = _TOOLS.get(tool_name)
        with span(f"turn-{turn + 1}", "node", input=action):
            observation = (fn(**(action.get("args") or {})) if fn
                           else f"unknown tool {tool_name!r}; available: {list(_TOOLS)}")
        messages.append({"role": "assistant", "content": resp.text})
        messages.append({"role": "user", "content": f"Observation: {observation}"})
    return "I could not complete the request within the allowed tool budget."


QUESTIONS = [
    "What's the status of order ORD-1001 and when will it arrive?",
    "Order ORD-1002 — what's the total price with the 10% loyalty discount applied?",
    "How much would express shipping cost for order ORD-1001's package?",
    "Summarize order ORD-1003 and confirm the refund amount if we refund it in full.",
    "What is the status of order ORD-9999?",
]


def _assert_ollama_ready() -> None:
    import httpx

    try:
        tags = httpx.get("http://localhost:11434/api/tags", timeout=3).json()
    except Exception:
        raise SystemExit("Ollama is not reachable at localhost:11434 — "
                         "install/start Ollama first (https://ollama.com)")
    names = {m["name"] for m in tags.get("models", [])}
    if MODEL not in names and f"{MODEL}:latest" not in names:
        raise SystemExit(f"model {MODEL!r} not found in Ollama — run:\n"
                         f"    ollama pull {MODEL}\n"
                         f"installed: {sorted(names)}")


async def seed_and_run(k: int = 1) -> str:
    """Register the suite, seed the questions, run against the REAL model."""
    from sqlalchemy import select

    from llmsmith.core.events import broker
    from llmsmith.core.runner import execute_run
    from llmsmith.core.router import ModelRouter
    from llmsmith.storage.db import init_db, session_factory
    from llmsmith.storage.models import Prompt, PromptVersion, Run, Suite, TestCase
    from llmsmith.sync import sync_registry

    _assert_ollama_ready()
    await init_db()
    await sync_registry()
    sf = session_factory()
    async with sf() as s:
        suite = (await s.execute(
            select(Suite).where(Suite.name == "ollama-order-agent"))).scalar_one()
        existing = set((await s.execute(
            select(TestCase.label).where(TestCase.suite_id == suite.id))).scalars())
        for i, q in enumerate(QUESTIONS):
            label = f"order-q-{i+1:02d}"
            if label not in existing:
                s.add(TestCase(suite_id=suite.id, label=label,
                               inputs_json=json.dumps({"question": q})))
        pv = (await s.execute(
            select(PromptVersion)
            .where(PromptVersion.is_main_head == True)  # noqa: E712
            .limit(1))).scalar_one_or_none()
        if pv is None:
            p = Prompt(name="ollama-agent-prompt")
            s.add(p)
            await s.flush()
            pv = PromptVersion(prompt_id=p.id, version_number=1, is_main_head=True,
                               system_text="(unused — trials execute the @eval fn)",
                               model_config_json=json.dumps({"model": OLLAMA_MODEL}))
            s.add(pv)
            await s.flush()
        run = Run(suite_id=suite.id, prompt_version_id=pv.id, k=k, status="pending",
                  label=f"ollama · {MODEL} · real tools",
                  config_json=json.dumps({
                      "seed": 1337,
                      "parallel": 2,                      # be kind to local GPU
                      "judge_model": OLLAMA_MODEL,        # judge on the same local model
                  }))
        s.add(run)
        await s.commit()
        run_id = run.id

    print(f"running {len(QUESTIONS)} cases × k={k} on {OLLAMA_MODEL} "
          f"(local inference — this takes a few minutes)…")
    await execute_run(run_id, broker, ModelRouter())

    async with sf() as s:
        run = await s.get(Run, run_id)
        metrics = Run.loads(run.metrics_json) or {}
        print(f"run {run_id}: {run.status}")
        print(f"  pass_rate   {run.pass_rate}  (SE {metrics.get('pass_rate_se')})")
        print(f"  errors      {metrics.get('n_errors')}")
        print(f"  latency p90 {metrics.get('latency_p90_ms')} ms/call")
        print(f"  dashboard   http://127.0.0.1:8421/#/run/{run_id}")
    return run_id


if __name__ == "__main__":
    import asyncio

    asyncio.run(seed_and_run())
