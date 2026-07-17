"""@eval decorator, Check, EvalEntry — §3.4 of the spec.

Trial scoring policy: scoring='all' (strict AND, default) or
scoring='weighted' (weighted mean vs pass_threshold). The trial stores BOTH
a boolean and a continuous score.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from llmsmith.core.eval_types import EvalType
from llmsmith.core.graders.base import GraderResult


class GraderError(Exception):
    pass


def _validate_expected(eval_type: EvalType, expected: Any, params: dict) -> None:
    """Type contract per §3.5 — enforced at definition time."""
    et = EvalType(eval_type)
    if et in (EvalType.CONTAINS_ALL, EvalType.CONTAINS_ANY, EvalType.EXCLUDES):
        if not isinstance(expected, (list, tuple)) or not all(isinstance(x, str) for x in expected):
            raise TypeError(f"{et.value} expects list[str], got {expected!r}")
    elif et is EvalType.REGEX:
        if not isinstance(expected, str):
            raise TypeError(f"regex expects str pattern, got {expected!r}")
    elif et is EvalType.LENGTH_RANGE:
        if (not isinstance(expected, (list, tuple)) or len(expected) != 2):
            raise TypeError(f"length_range expects (min, max), got {expected!r}")
    elif et is EvalType.RUBRIC:
        if not isinstance(expected, (list, tuple)):
            raise TypeError("rubric expects list[dict] criteria")
    elif et is EvalType.STATE_CHECK:
        if not isinstance(expected, dict):
            raise TypeError("state_check expects dict expected state")
    elif et is EvalType.TOOL_CALLS:
        if (not isinstance(expected, (list, tuple)) or not expected
                or not all(isinstance(x, (str, dict)) for x in expected)):
            raise TypeError("tool_calls expects a non-empty list of tool names "
                            "or {'name', 'params'} dicts")
    # PARSE_CHECK/None, LLM_JUDGE/str, SIMILARITY/str|None, TRANSCRIPT/dict,
    # PAIRWISE/str, HUMAN_QUEUE/str, CUSTOM/Any — permissive by design.


@dataclass(frozen=True)
class Check:
    eval_type: EvalType
    expected: Any = None
    weight: float = 1.0
    params: dict = field(default_factory=dict)
    check_id: str = ""    # stable slug; defaults to '<eval_type>-<index>'

    def __post_init__(self) -> None:
        _validate_expected(self.eval_type, self.expected, self.params)
        if self.weight <= 0:
            raise ValueError("weight must be > 0")

    def with_id(self, index: int) -> "Check":
        if self.check_id:
            return self
        object.__setattr__(self, "check_id", f"{EvalType(self.eval_type).value}-{index}")
        return self


@dataclass(frozen=True)
class EvalEntry:
    fn: Callable | None
    name: str
    checks: tuple[Check, ...]
    description: str = ""         # what this eval verifies — shown in the UI
    tags: tuple[str, ...] = ()
    scoring: str = "all"          # 'all' | 'weighted'
    pass_threshold: float = 1.0   # used when scoring == 'weighted'
    model: str | None = None

    def trial_score(self, results: list[GraderResult]) -> float:
        scored = [(res, chk) for res, chk in zip(results, self.checks)
                  if res.status == "ok"]
        if not scored:
            raise GraderError("no scorable results")
        total_w = sum(chk.weight for _, chk in scored)
        return sum(res.score * chk.weight for res, chk in scored) / total_w

    def trial_passed(self, results: list[GraderResult]) -> bool:
        if self.scoring == "all":
            oks = [res for res in results if res.status == "ok"]
            if not oks:
                raise GraderError("no scorable results")
            return all(res.passed for res in oks)
        return self.trial_score(results) >= self.pass_threshold


_registry: dict[str, EvalEntry] = {}


def eval(  # noqa: A001 — public API name per the spec
    name: str,
    *,
    description: str = "",
    eval_type: EvalType | None = None,
    expected: Any = None,
    checks: list[Check] | None = None,
    tags: tuple[str, ...] = (),
    scoring: str = "all",
    pass_threshold: float = 1.0,
    model: str | None = None,
):
    """Register a function as an eval target.

    `name` identifies the eval; `description` says what it verifies — both
    surface in the dashboard after `llmsmith register <module>`.

    Single check:
        @eval(name='extract-product',
              description='Extraction output must be valid, complete JSON',
              eval_type=EvalType.CONTAINS_ALL, expected=['order', 'refund'])

    Stacked, partial credit:
        @eval(name='my-fn', scoring='weighted', pass_threshold=0.75, checks=[
            Check(EvalType.PARSE_CHECK),
            Check(EvalType.CONTAINS_ALL, expected=['name', 'price']),
        ])
    """
    if scoring not in ("all", "weighted"):
        raise ValueError("scoring must be 'all' or 'weighted'")

    def decorator(fn: Callable) -> Callable:
        resolved = tuple(checks) if checks else (Check(eval_type=eval_type, expected=expected),)
        resolved = tuple(c.with_id(i) for i, c in enumerate(resolved))
        _registry[name] = EvalEntry(fn=fn, name=name, checks=resolved,
                                    description=description or (fn.__doc__ or "").strip(),
                                    tags=tuple(tags), scoring=scoring,
                                    pass_threshold=pass_threshold, model=model)
        return fn
    return decorator


def registry() -> dict[str, EvalEntry]:
    return dict(_registry)
