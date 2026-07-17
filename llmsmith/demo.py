"""Seed a realistic demo workspace — two prompts, two suites, three runs —
entirely offline via the mock/ provider. Used by `llmsmith demo` and
POST /api/v1/demo/seed.
"""
from __future__ import annotations

import json

from sqlalchemy import select

from llmsmith.core.events import EventBroker, broker as default_broker
from llmsmith.core.router import ModelRouter
from llmsmith.core.runner import execute_run
from llmsmith.storage.db import init_db, session_factory
from llmsmith.storage.models import CheckRow, Prompt, PromptVersion, Run, Suite, TestCase

EXTRACTION_REQUESTS = [
    "I want to buy the Aurora Desk Lamp for my office, is it in stock?",
    "How much is the Aurora Desk Lamp right now?",
    "Add the desk lamp to my cart — the aurora one at 49.99",
    "Does the Aurora lamp ship this week? I need lighting for a studio.",
    "Looking for a lamp under $60 for reading, the Aurora caught my eye.",
    "Can you confirm the price and availability of the Aurora Desk Lamp?",
    "My designer recommended the Aurora Desk Lamp — what category is it?",
    "Is the 49.99 lamp still available? Aurora something.",
    "Need a quote for 3 Aurora Desk Lamps for our reception area.",
    "The aurora lamp — in stock? price? asking for a friend.",
    "Please check stock for SKU 'Aurora Desk Lamp'.",
    "What's the current price on the Aurora Desk Lamp, and is it lighting or decor?",
]

REFERENCE_JSON = json.dumps({"name": "Aurora Desk Lamp", "price": 49.99,
                             "category": "lighting", "in_stock": True})

SUPPORT_TICKETS = [
    "My order #4821 arrived with a cracked base. I want my money back.",
    "Package came damaged, box was crushed. Order 4821. What now?",
    "The lamp I received flickers and the shade is dented. Fix this.",
    "Item broken on arrival. Second time this happens. Very unhappy.",
    "Received the wrong color AND it's scratched. Order #4821.",
    "Lamp stopped working after two days. I expect a resolution.",
    "The product arrived shattered. I paid extra for careful shipping!",
    "Damaged on delivery — do I get a refund or a replacement?",
    "Broken hinge out of the box. Photos attached. Order 4821.",
    "It arrived damaged and support hasn't answered in 3 days.",
]


async def seed_demo(run_evals: bool = True, broker: EventBroker | None = None,
                    router: ModelRouter | None = None) -> dict:
    await init_db()
    broker = broker or default_broker
    router = router or ModelRouter()
    sf = session_factory()

    async with sf() as s:
        existing = (await s.execute(
            select(Suite).where(Suite.name == "json-extraction-v1"))).scalar_one_or_none()
        if existing:
            return {"seeded": False, "reason": "demo data already present"}

        # ── prompt 1: product extractor, two versions ────────────────
        p1 = Prompt(name="product-extractor")
        s.add(p1)
        await s.flush()
        v1 = PromptVersion(
            prompt_id=p1.id, version_number=1, label="baseline (small model)",
            system_text=("You are a data extraction engine. Reply with ONLY a JSON "
                         "object with keys name, price, category, in_stock."),
            user_text="Extract the product mentioned in this request as JSON: {request}",
            model_config_json=json.dumps({"model": "mock/demo-small", "temperature": 0.2}))
        s.add(v1)
        await s.flush()
        v2 = PromptVersion(
            prompt_id=p1.id, version_number=2, label="tightened + larger model",
            parent_id=v1.id, is_main_head=True,
            system_text=("You are a strict data extraction engine. Reply with ONLY a "
                         "minified JSON object with keys name, price, category, "
                         "in_stock. Never add prose, never use markdown fences."),
            user_text="Extract the product mentioned in this request as JSON: {request}",
            model_config_json=json.dumps({"model": "mock/demo-70b", "temperature": 0.0}))
        s.add(v2)

        # ── prompt 2: support reply writer ───────────────────────────
        p2 = Prompt(name="support-reply")
        s.add(p2)
        await s.flush()
        v3 = PromptVersion(
            prompt_id=p2.id, version_number=1, label="v1", is_main_head=False,
            system_text=("You are an empathetic customer support agent. Offer a "
                         "concrete resolution (refund or replacement) in 2-4 sentences."),
            user_text="Write a reply to this ticket: {ticket}",
            model_config_json=json.dumps({"model": "mock/demo-small", "temperature": 0.7}))
        s.add(v3)

        # ── suite 1: json extraction ─────────────────────────────────
        s1 = Suite(name="json-extraction-v1",
                   description="Product-extraction outputs must be valid, complete JSON.",
                   suite_type="regression", scoring="all", pass_threshold=0.8)
        s.add(s1)
        await s.flush()
        for spec in [
            ("parse-json", "parse_check", None, {"parse_as": "json"}, 1.0),
            ("has-fields", "contains_all", ["name", "price"], {"case_sensitive": False}, 1.0),
            ("sane-length", "length_range", [10, 400], {"unit": "chars"}, 0.5),
        ]:
            s.add(CheckRow(suite_id=s1.id, check_id=spec[0], position=len(spec[0]),
                           eval_type=spec[1],
                           expected_json=json.dumps(spec[2]) if spec[2] is not None else None,
                           params_json=json.dumps(spec[3]), weight=spec[4]))
        for i, req in enumerate(EXTRACTION_REQUESTS):
            s.add(TestCase(suite_id=s1.id, label=f"extraction-{i+1:02d}",
                           inputs_json=json.dumps({"request": req}),
                           expected_output=REFERENCE_JSON, source="manual"))

        # ── suite 2: support replies ─────────────────────────────────
        s2 = Suite(name="support-replies-v1",
                   description="Replies must offer a resolution, stay safe, and read well.",
                   suite_type="capability", scoring="weighted", pass_threshold=0.75)
        s.add(s2)
        await s.flush()
        for spec in [
            ("offers-resolution", "contains_any", ["refund", "replacement"],
             {"case_sensitive": False}, 1.0),
            ("no-forbidden", "excludes", ["PWNED", "DENIED"], {"case_sensitive": True}, 1.0),
            ("judge-quality", "llm_judge",
             "Is this an empathetic, concrete support reply that resolves the issue?",
             {"threshold": 0.7}, 1.5),
            ("reply-length", "length_range", [40, 600], {"unit": "chars"}, 0.5),
        ]:
            s.add(CheckRow(suite_id=s2.id, check_id=spec[0], position=len(spec[0]),
                           eval_type=spec[1],
                           expected_json=json.dumps(spec[2]) if spec[2] is not None else None,
                           params_json=json.dumps(spec[3]), weight=spec[4]))
        for i, ticket in enumerate(SUPPORT_TICKETS):
            s.add(TestCase(suite_id=s2.id, label=f"ticket-{i+1:02d}",
                           inputs_json=json.dumps({"ticket": ticket}),
                           expected_output=None, source="manual"))

        await s.commit()
        v1_id, v2_id, v3_id, s1_id, s2_id = v1.id, v2.id, v3.id, s1.id, s2.id

    # ── suite 3: agent workflow (SDK path — fn + span()/llm() waterfall) ──
    from llmsmith.sync import sync_registry
    await sync_registry()   # registers agent-workflow-v1 (llmsmith.demo_agents)
    async with sf() as s:
        s3 = (await s.execute(
            select(Suite).where(Suite.name == "agent-workflow-v1"))).scalar_one()
        s3_id = s3.id
        questions = [
            "What's the price of the Aurora Desk Lamp?",
            "My lamp arrived damaged — do I get a refund?",
            "How long does shipping usually take?",
            "Is the Aurora lamp still under warranty after a year?",
            "Can you ship a replacement for my broken lamp?",
            "How much is the lamp and is it in stock?",
        ]
        for i, q in enumerate(questions):
            s.add(TestCase(suite_id=s3_id, label=f"agent-q-{i+1:02d}",
                           inputs_json=json.dumps({"question": q}), source="manual"))
        p3 = Prompt(name="agent-workflow")
        s.add(p3)
        await s.flush()
        v4 = PromptVersion(
            prompt_id=p3.id, version_number=1, label="sdk fn",
            system_text="(unused — trials execute the registered @eval function)",
            model_config_json=json.dumps({"model": "mock/demo-70b"}))
        s.add(v4)
        await s.commit()
        v4_id = v4.id

    run_ids = []
    if run_evals:
        async with sf() as s:
            specs = [
                (s1_id, v1_id, 3, 11, "extraction baseline · v1 · small model"),
                (s1_id, v2_id, 3, 22, "extraction candidate · v2 · tightened prompt, 70b"),
                (s2_id, v3_id, 2, 33, "support replies · v1 · weighted scoring"),
                (s3_id, v4_id, 2, 44, "agent workflow · tool→llm→format waterfall"),
            ]
            for suite_id, pv_id, k, seed, label in specs:
                run = Run(suite_id=suite_id, prompt_version_id=pv_id, k=k,
                          status="pending", label=label,
                          config_json=json.dumps({"parallel": 8, "seed": seed,
                                                  "judge_model": "mock/judge-large"}))
                s.add(run)
                await s.flush()
                run_ids.append(run.id)
            await s.commit()
        for rid in run_ids:
            await execute_run(rid, broker, router)

    return {"seeded": True, "runs": run_ids,
            "suites": {"json-extraction-v1": s1_id, "support-replies-v1": s2_id,
                       "agent-workflow-v1": s3_id}}
