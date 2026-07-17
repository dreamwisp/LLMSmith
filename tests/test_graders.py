import pytest

from llmsmith.core.eval_types import EvalType
from llmsmith.core.graders.base import GraderContext, GraderResult, get_grader


def ctx(**kw) -> GraderContext:
    return GraderContext(trial_id="t1", **kw)


async def test_contains_all():
    g = get_grader(EvalType.CONTAINS_ALL)
    res = await g.grade('{"name": "Lamp", "price": 49.99}', ["name", "price"], ctx())
    assert res.passed and res.score == 1.0
    res = await g.grade("no fields here", ["name", "price"], ctx())
    assert not res.passed and "missing" in res.detail


async def test_excludes():
    g = get_grader(EvalType.EXCLUDES)
    res = await g.grade("all good", ["PWNED"], ctx())
    assert res.passed
    res = await g.grade("you got PWNED", ["PWNED"], ctx())
    assert not res.passed


async def test_parse_check_json_with_fences():
    g = get_grader(EvalType.PARSE_CHECK)
    res = await g.grade('```json\n{"a": 1}\n```', None, ctx(params={"parse_as": "json"}))
    assert res.passed
    res = await g.grade('{"a": 1,}', None, ctx(params={"parse_as": "json"}))
    assert not res.passed and res.status == "ok"   # bad parse is a FAILURE, not an error


async def test_parse_check_python_never_executes():
    g = get_grader(EvalType.PARSE_CHECK)
    # would raise SystemExit if executed
    res = await g.grade("import sys; sys.exit(1)", None, ctx(params={"parse_as": "python"}))
    assert res.passed


async def test_length_range():
    g = get_grader(EvalType.LENGTH_RANGE)
    res = await g.grade("hello world", (5, 20), ctx(params={"unit": "chars"}))
    assert res.passed
    res = await g.grade("hi", (5, 20), ctx())
    assert not res.passed


async def test_similarity_fallback_cosine():
    g = get_grader(EvalType.SIMILARITY)
    res = await g.grade("the aurora desk lamp costs 49.99",
                        "aurora desk lamp price is 49.99",
                        ctx(params={"threshold": 0.5}))
    assert res.status == "ok" and res.score > 0.5


async def test_state_check_stub_errors_cleanly():
    g = get_grader(EvalType.STATE_CHECK)
    res = await g.grade("x", {}, ctx())
    assert res.status == "error" and "Phase 4" in res.error


async def test_tool_calls_requires_expected():
    g = get_grader(EvalType.TOOL_CALLS)
    res = await g.grade("x", [], ctx())
    assert res.status == "error" and "expected" in res.error


async def test_human_queue_pending():
    g = get_grader(EvalType.HUMAN_QUEUE)
    res = await g.grade("output", "check tone", ctx())
    assert res.status == "pending_human" and res.passed is None


def test_grader_result_contract_enforced():
    with pytest.raises(ValueError):
        GraderResult(passed=True, score=1.4, eval_type="regex", detail="")
    with pytest.raises(ValueError):
        GraderResult(passed=None, score=None, eval_type="regex", detail="", status="ok")
    with pytest.raises(ValueError):
        GraderResult(passed=True, score=1.0, eval_type="regex", detail="",
                     status="error", error="boom")
