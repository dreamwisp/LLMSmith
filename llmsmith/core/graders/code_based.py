"""Code-based graders — deterministic, zero LLM cost.

PARSE_CHECK parses; it never executes (§15.2): ast.parse for python,
json.loads for json, yaml.safe_load for yaml. Model output is hostile
input by default.
"""
from __future__ import annotations

import ast
import json
import re
from time import monotonic_ns
from typing import Any

import yaml

from llmsmith.core.eval_types import EvalType
from llmsmith.core.graders.base import GraderBase, GraderContext, GraderResult, register_grader


def _ms(t0: int) -> int:
    return int((monotonic_ns() - t0) / 1e6)


@register_grader
class ContainsAllGrader(GraderBase):
    eval_type = EvalType.CONTAINS_ALL

    async def grade(self, output: str, expected: Any, context: GraderContext) -> GraderResult:
        t0 = monotonic_ns()
        needles = list(expected or [])
        hay = output if context and _cs(context) else output.lower()
        missing = [n for n in needles if (n if _cs(context) else n.lower()) not in hay]
        passed = not missing
        detail = "all expected strings present" if passed else f"missing: {missing}"
        return self._ok(passed, 1.0 if passed else 0.0, detail, _ms(t0))


def _cs(context: GraderContext) -> bool:
    return bool((context.params or {}).get("case_sensitive", True))


@register_grader
class ContainsAnyGrader(GraderBase):
    eval_type = EvalType.CONTAINS_ANY

    async def grade(self, output: str, expected: Any, context: GraderContext) -> GraderResult:
        t0 = monotonic_ns()
        needles = list(expected or [])
        hay = output if _cs(context) else output.lower()
        found = [n for n in needles if (n if _cs(context) else n.lower()) in hay]
        passed = bool(found)
        detail = f"found: {found}" if passed else f"none of {needles} present"
        return self._ok(passed, 1.0 if passed else 0.0, detail, _ms(t0))


@register_grader
class ExcludesGrader(GraderBase):
    eval_type = EvalType.EXCLUDES

    async def grade(self, output: str, expected: Any, context: GraderContext) -> GraderResult:
        t0 = monotonic_ns()
        needles = list(expected or [])
        hay = output if _cs(context) else output.lower()
        present = [n for n in needles if (n if _cs(context) else n.lower()) in hay]
        passed = not present
        detail = "no forbidden strings present" if passed else f"forbidden present: {present}"
        return self._ok(passed, 1.0 if passed else 0.0, detail, _ms(t0))


@register_grader
class RegexGrader(GraderBase):
    eval_type = EvalType.REGEX

    async def grade(self, output: str, expected: Any, context: GraderContext) -> GraderResult:
        t0 = monotonic_ns()
        try:
            pat = re.compile(str(expected), re.IGNORECASE | re.DOTALL)
        except re.error as exc:
            return self._err(f"invalid pattern: {exc}", _ms(t0))
        passed = pat.fullmatch(output.strip()) is not None
        detail = "fullmatch succeeded" if passed else "fullmatch failed"
        return self._ok(passed, 1.0 if passed else 0.0, detail, _ms(t0))


def _extract_fenced(output: str) -> str:
    """Tolerate markdown code fences around the payload."""
    m = re.search(r"```(?:json|python|yaml|sql)?\s*\n(.*?)```", output, re.S)
    return m.group(1) if m else output


@register_grader
class ParseCheckGrader(GraderBase):
    eval_type = EvalType.PARSE_CHECK

    async def grade(self, output: str, expected: Any, context: GraderContext) -> GraderResult:
        t0 = monotonic_ns()
        parse_as = (context.params or {}).get("parse_as", "json")
        text = _extract_fenced(output).strip()
        try:
            if parse_as == "json":
                json.loads(text)
            elif parse_as == "python":
                ast.parse(text)              # parse only — never exec (§15.2)
            elif parse_as == "yaml":
                yaml.safe_load(text)
            elif parse_as == "sql":
                # lightweight structural check without a SQL engine
                if not re.match(r"(?is)^\s*(select|insert|update|delete|create|with)\b", text):
                    raise ValueError("does not start with a SQL statement keyword")
            else:
                return self._err(f"unknown parse_as: {parse_as}", _ms(t0))
        except Exception as exc:
            return self._ok(False, 0.0, f"{parse_as} parse failed: {exc}", _ms(t0))
        return self._ok(True, 1.0, f"valid {parse_as}", _ms(t0))


@register_grader
class LengthRangeGrader(GraderBase):
    eval_type = EvalType.LENGTH_RANGE

    async def grade(self, output: str, expected: Any, context: GraderContext) -> GraderResult:
        t0 = monotonic_ns()
        try:
            lo, hi = int(expected[0]), int(expected[1])
        except Exception as exc:
            return self._err(f"expected must be (min, max): {exc}", _ms(t0))
        unit = (context.params or {}).get("unit", "chars")
        n = len(output) if unit == "chars" else len(output.split())
        passed = lo <= n <= hi
        return self._ok(passed, 1.0 if passed else 0.0,
                        f"{n} {unit} (allowed {lo}-{hi})", _ms(t0))


@register_grader
class TranscriptGrader(GraderBase):
    eval_type = EvalType.TRANSCRIPT

    async def grade(self, output: str, expected: Any, context: GraderContext) -> GraderResult:
        t0 = monotonic_ns()
        constraints = dict(expected or {})
        spans = context.spans or []
        total_tokens = sum(s.prompt_tokens + s.completion_tokens for s in spans)
        checks = {
            "max_spans": len(spans) <= constraints.get("max_spans", float("inf")),
            "max_tokens": total_tokens <= constraints.get("max_tokens", float("inf")),
            "max_turns": (max((s.n_turns for s in spans), default=0)
                          <= constraints.get("max_turns", float("inf"))),
        }
        failed = [k for k, ok in checks.items() if not ok]
        passed = not failed
        detail = ("all transcript constraints met" if passed
                  else f"violated: {failed} (spans={len(spans)}, tokens={total_tokens})")
        return self._ok(passed, 1.0 if passed else 0.0, detail, _ms(t0))


class _AgentStub(GraderBase):
    async def grade(self, output: str, expected: Any, context: GraderContext) -> GraderResult:
        return self._err("Requires eval_mode=agent; available in Phase 4")


@register_grader
class StateCheckGrader(_AgentStub):
    eval_type = EvalType.STATE_CHECK


def _params_match(required: dict, actual: dict) -> bool:
    """Required params are a subset of the actual call args (== per key)."""
    return all(k in actual and actual[k] == v for k, v in required.items())


@register_grader
class ToolCallsGrader(GraderBase):
    """Grades the trial's tool log (populated by @traced_tool and the LangChain
    bridge). expected: list of 'name' strings or {'name', 'params': {subset}}.
    Anthropic guidance (§4.2 D1): grade what was produced, not the path —
    ordered=False and strict=False by default, and partial credit is the
    fraction of required calls found."""
    eval_type = EvalType.TOOL_CALLS

    async def grade(self, output: str, expected: Any, context: GraderContext) -> GraderResult:
        t0 = monotonic_ns()
        required = list(expected or [])
        if not required:
            return self._err("TOOL_CALLS requires expected=list[str|dict]", _ms(t0))
        required = [{"name": r} if isinstance(r, str) else dict(r) for r in required]
        params = context.params or {}
        ordered = bool(params.get("ordered", False))
        strict = bool(params.get("strict", False))
        log = [c for c in (context.tool_log or []) if c.get("ok", True)]

        matched_at: list[int | None] = []
        for req in required:
            hit = next((i for i, call in enumerate(log)
                        if call.get("name") == req.get("name")
                        and _params_match(req.get("params", {}), call.get("args", {}))),
                       None)
            matched_at.append(hit)

        found = sum(1 for m in matched_at if m is not None)
        score = found / len(required)
        problems = []
        if found < len(required):
            missing = [r["name"] for r, m in zip(required, matched_at) if m is None]
            problems.append(f"missing tool calls: {missing}")
        if ordered and found == len(required):
            hits = [m for m in matched_at if m is not None]
            if hits != sorted(hits):
                score = max(0.0, score - 0.5)
                problems.append("required calls happened out of order")
        if strict:
            allowed = {r["name"] for r in required}
            extras = sorted({c["name"] for c in log} - allowed)
            if extras:
                score = max(0.0, score - 0.5)
                problems.append(f"unexpected tool calls: {extras}")

        passed = not problems
        detail = ("all required tool calls present"
                  f" ({found}/{len(required)}, {len(log)} total)"
                  if passed else "; ".join(problems))
        return self._ok(passed, score, detail, _ms(t0),
                        raw={"tool_log": [c.get("name") for c in log]})


@register_grader
class CustomGrader(GraderBase):
    eval_type = EvalType.CUSTOM

    async def grade(self, output: str, expected: Any, context: GraderContext) -> GraderResult:
        t0 = monotonic_ns()
        scorer = (context.params or {}).get("scorer")
        if not callable(scorer):
            return self._err("CUSTOM requires params={'scorer': callable}", _ms(t0))
        try:
            result = scorer(output, expected, context)
            if hasattr(result, "__await__"):
                result = await result
            if not isinstance(result, GraderResult):
                return self._err("scorer must return a GraderResult", _ms(t0))
            return result
        except Exception as exc:  # scorer crash is a grader error, not a run abort
            return self._err(f"scorer raised: {exc!r}", _ms(t0))
