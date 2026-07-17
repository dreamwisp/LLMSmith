"""HUMAN_QUEUE grader — result stays pending_human until a review is submitted
via POST /api/v1/review-queue/{grader_result_id} (§12.9): the one permitted
mutation of a grader result.
"""
from __future__ import annotations

from typing import Any

from llmsmith.core.eval_types import EvalType
from llmsmith.core.graders.base import GraderBase, GraderContext, GraderResult, register_grader


@register_grader
class HumanQueueGrader(GraderBase):
    eval_type = EvalType.HUMAN_QUEUE

    async def grade(self, output: str, expected: Any, context: GraderContext) -> GraderResult:
        instructions = str(expected or "Review this output.")
        return self._pending(f"awaiting human review — {instructions}")
