"""LLMSmith — local-first LLM evaluation with statistical honesty.

Public API:
    from llmsmith import eval, Check, EvalType   # define evals
    from llmsmith import llm, span               # instrument code under eval
"""
from llmsmith.core.eval_types import EvalType
from llmsmith.core.decorator import Check, eval  # noqa: A004 (shadows builtin by design)
from llmsmith.instrument import llm, span, traced_node, traced_tool

__version__ = "0.1.0"
__all__ = ["EvalType", "Check", "eval", "llm", "span",
           "traced_tool", "traced_node", "__version__"]

# Demo agent registers itself so demo suites stay runnable in any process.
from llmsmith import demo_agents as _demo_agents  # noqa: E402,F401
