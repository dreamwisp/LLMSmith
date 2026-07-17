"""Grader contracts (§3 of the spec).

Every grader returns a GraderResult; grading problems are reported through
`status`, never by raising for expected conditions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from llmsmith.core.eval_types import EvalType

GraderStatus = Literal["ok", "error", "pending_human"]


@dataclass(frozen=True)
class GraderResult:
    passed: bool | None          # None while pending_human or on error
    score: float | None          # 0.0-1.0; None while pending_human or error
    eval_type: str               # EvalType value, stored as string (axiom A4)
    detail: str                  # human-readable explanation
    latency_ms: int = 0          # grader execution time (not LLM call time)
    status: GraderStatus = "ok"
    error: str | None = None     # populated iff status == 'error'
    raw: Any = None              # raw judge output, similarity value, etc.
    grader_version: str = "1.0"

    def __post_init__(self) -> None:
        if self.status == "ok":
            if self.passed is None or self.score is None:
                raise ValueError("status='ok' requires passed and score")
            if not (0.0 <= self.score <= 1.0):
                raise ValueError(f"score must be in [0,1], got {self.score}")
        elif self.score is not None or self.passed is not None:
            raise ValueError(f"status='{self.status}' must not carry a verdict")


@dataclass(frozen=True)
class LLMSpanSummary:
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    n_turns: int


@dataclass
class GraderContext:
    """Everything a grader may need, without coupling to the DB or router."""
    trial_id: str
    test_case: Any = None                          # TestCase-like (has .expected_output)
    spans: list[LLMSpanSummary] = field(default_factory=list)
    model_config: dict = field(default_factory=dict)
    judge_model: str = ""
    judge_fn: Callable | None = None               # judge_fn(messages) -> ModelResponse
    embed_fn: Callable | None = None
    tool_log: list[dict] = field(default_factory=list)
    env_state: dict = field(default_factory=dict)
    seed: int | None = None
    expected_output: str | None = None             # reference answer (y)
    params: dict = field(default_factory=dict)     # grader-specific kwargs from Check
    inputs: dict = field(default_factory=dict)     # the case inputs (x) — judge evidence


class GraderBase:
    """Abstract base. All graders must subclass this."""
    eval_type: EvalType
    version: str = "1.0"

    async def grade(self, output: str, expected: Any, context: GraderContext) -> GraderResult:
        raise NotImplementedError

    def _ok(self, passed: bool, score: float, detail: str, latency_ms: int = 0,
            raw: Any = None) -> GraderResult:
        return GraderResult(passed=passed, score=score, eval_type=self.eval_type.value,
                            detail=detail, latency_ms=latency_ms, raw=raw,
                            grader_version=self.version)

    def _err(self, error: str, latency_ms: int = 0) -> GraderResult:
        return GraderResult(passed=None, score=None, eval_type=self.eval_type.value,
                            detail="grader error", latency_ms=latency_ms,
                            status="error", error=error, grader_version=self.version)

    def _pending(self, detail: str) -> GraderResult:
        return GraderResult(passed=None, score=None, eval_type=self.eval_type.value,
                            detail=detail, status="pending_human",
                            grader_version=self.version)


_GRADERS: dict[EvalType, GraderBase] = {}


def register_grader(cls: type[GraderBase]) -> type[GraderBase]:
    _GRADERS[cls.eval_type] = cls()
    return cls


def get_grader(eval_type: EvalType | str) -> GraderBase:
    # Import side-effect registers all built-in graders.
    from llmsmith.core.graders import code_based, human, model_based  # noqa: F401
    et = EvalType(eval_type)
    if et not in _GRADERS:
        raise KeyError(f"no grader registered for {et.value}")
    return _GRADERS[et]
