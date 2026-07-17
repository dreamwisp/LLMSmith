"""End-to-end engine test: seed demo data on a temp DB and check aggregates."""
import os

import pytest
from sqlalchemy import select

import llmsmith.storage.db as db
from llmsmith.core.decorator import Check, EvalEntry, eval as eval_decorator, registry
from llmsmith.core.eval_types import EvalType
from llmsmith.core.graders.base import GraderResult


@pytest.fixture
async def tmp_db(tmp_path):
    await db.reset_for_tests()
    url = f"sqlite+aiosqlite:///{tmp_path}/test.db"
    db.get_engine(url)
    await db.init_db(url)
    yield
    await db.reset_for_tests()


def _res(passed, score, status="ok"):
    if status != "ok":
        return GraderResult(passed=None, score=None, eval_type="regex",
                            detail="", status=status,
                            error="x" if status == "error" else None)
    return GraderResult(passed=passed, score=score, eval_type="regex", detail="")


def test_scoring_policy_all_vs_weighted():
    checks = (Check(EvalType.REGEX, ".*").with_id(0),
              Check(EvalType.REGEX, ".*", weight=3.0).with_id(1))
    entry_all = EvalEntry(fn=None, name="x", checks=checks, scoring="all")
    entry_w = EvalEntry(fn=None, name="x", checks=checks, scoring="weighted",
                        pass_threshold=0.7)
    results = [_res(False, 0.0), _res(True, 1.0)]
    assert entry_all.trial_passed(results) is False
    assert entry_w.trial_score(results) == 0.75
    assert entry_w.trial_passed(results) is True


def test_errored_checks_excluded_from_score():
    checks = (Check(EvalType.REGEX, ".*").with_id(0),
              Check(EvalType.REGEX, ".*").with_id(1))
    entry = EvalEntry(fn=None, name="x", checks=checks, scoring="weighted",
                      pass_threshold=0.5)
    results = [_res(True, 1.0), _res(None, None, status="error")]
    assert entry.trial_score(results) == 1.0


def test_decorator_registers():
    @eval_decorator(name="my-test-fn", eval_type=EvalType.CONTAINS_ALL,
                    expected=["a"], tags=("t1",))
    def fn(x):
        return x

    entry = registry()["my-test-fn"]
    assert entry.checks[0].check_id == "contains_all-0"
    assert entry.tags == ("t1",)

 
async def test_demo_seed_and_run(tmp_db):
    from llmsmith.core.events import EventBroker
    from llmsmith.demo import seed_demo
    from llmsmith.storage.models import Run, Trial

    result = await seed_demo(run_evals=True, broker=EventBroker())
    assert result["seeded"] and len(result["runs"]) == 4

    sf = db.session_factory()
    async with sf() as s:
        runs = list((await s.execute(select(Run))).scalars())
        assert all(r.status == "done" for r in runs)
        for r in runs:
            metrics = Run.loads(r.metrics_json)
            assert metrics["n_trials"] > 0
            assert 0.0 <= (metrics["pass_rate"] or 0) <= 1.0
            assert metrics["pass_rate_se"] is not None
        trials = list((await s.execute(select(Trial))).scalars())
        assert all(t.status in ("done", "error") for t in trials)
        # the v2 prompt (larger mock model) should beat v1 on extraction
        ext = sorted([r for r in runs if r.k == 3], key=lambda r: r.started_at)
        assert ext[1].pass_rate >= ext[0].pass_rate

        # the agent-workflow run executes the registered @eval fn — its trace
        # must contain tool/node spans nested around the llm call (waterfall)
        from llmsmith.storage.models import LLMSpan, Suite
        agent_suite = (await s.execute(
            select(Suite).where(Suite.name == "agent-workflow-v1"))).scalar_one()
        agent_run = next(r for r in runs if r.suite_id == agent_suite.id)
        agent_trials = [t for t in trials if t.run_id == agent_run.id]
        assert agent_trials and all(t.status == "done" for t in agent_trials)
        spans = list((await s.execute(
            select(LLMSpan).where(LLMSpan.trial_id == agent_trials[0].id))).scalars())
        types = {s2.span_type for s2 in spans}
        assert {"tool", "node", "llm"} <= types
        reason = next(s2 for s2 in spans if s2.name == "reason")
        llm_span = next(s2 for s2 in spans if s2.span_type == "llm")
        assert llm_span.parent_span_id == reason.id     # nesting preserved


async def test_synth_generation(tmp_db):
    from llmsmith.core.router import ModelRouter
    from llmsmith.core import synth

    seeds = [{"inputs": {"request": "How much is the Aurora Desk Lamp?"},
              "expected_output": '{"name": "Aurora Desk Lamp", "price": 49.99}'}]
    result = await synth.generate(ModelRouter(), seeds, target_n=8)
    assert result.plan
    live = [c for c in result.candidates if c.status in ("auto_accepted", "review_queue")]
    assert live, "should produce at least one viable candidate"
    with pytest.raises(synth.LeakageError):
        await synth.generate(ModelRouter(), seeds, 4,
                             executor_model="mock/a", target_model="mock/a")


def test_config_check_validation():
    with pytest.raises(TypeError):
        Check(EvalType.CONTAINS_ALL, expected="not-a-list")
    with pytest.raises(ValueError):
        Check(EvalType.REGEX, expected=".*", weight=0)


def test_decorator_description_and_docstring_fallback():
    @eval_decorator(name="described-eval", description="checks formatting",
                    eval_type=EvalType.REGEX, expected=".*")
    def f1(x):
        return x

    @eval_decorator(name="docstring-eval", eval_type=EvalType.REGEX, expected=".*")
    def f2(x):
        """Verifies the reply stays polite."""
        return x

    reg = registry()
    assert reg["described-eval"].description == "checks formatting"
    assert reg["docstring-eval"].description == "Verifies the reply stays polite."


def test_auto_run_label():
    import json as _json

    from llmsmith.labels import auto_run_label
    from llmsmith.storage.models import PromptVersion, Suite

    suite = Suite(name="my-suite")
    pv = PromptVersion(prompt_id="p", version_number=2, system_text="x",
                       label="tightened",
                       model_config_json=_json.dumps({"model": "mock/demo-70b"}))
    assert auto_run_label(suite, pv) == "my-suite · v2 · tightened · mock/demo-70b"


async def test_register_syncs_decorators_to_suites(tmp_db):
    from llmsmith.core.decorator import Check
    from llmsmith.storage.models import CheckRow, Suite
    from llmsmith.sync import sync_registry

    @eval_decorator(name="sync-test-eval",
                    description="Output must parse and mention the price",
                    scoring="weighted", pass_threshold=0.8, checks=[
                        Check(EvalType.PARSE_CHECK, params={"parse_as": "json"}),
                        Check(EvalType.CONTAINS_ALL, expected=["price"]),
                    ])
    def target(x):
        return x

    result = await sync_registry()
    assert "sync-test-eval" in result["created"]

    sf = db.session_factory()
    async with sf() as s:
        suite = (await s.execute(
            select(Suite).where(Suite.name == "sync-test-eval"))).scalar_one()
        assert suite.description == "Output must parse and mention the price"
        assert suite.scoring == "weighted" and suite.pass_threshold == 0.8
        checks = list((await s.execute(
            select(CheckRow).where(CheckRow.suite_id == suite.id))).scalars())
        assert {c.eval_type for c in checks} == {"parse_check", "contains_all"}

    # re-sync updates instead of duplicating
    result2 = await sync_registry()
    assert "sync-test-eval" in result2["updated"]
