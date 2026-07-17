"""EvalType enum — AUTHORITATIVE (axiom A4).

Do not add, rename, or remove values without an ADR. String values are the
contract between the SDK and the storage layer.
"""
from enum import Enum


class EvalType(str, Enum):
    # ── Code-based (deterministic, zero LLM cost) ──────────────────
    CONTAINS_ALL = "contains_all"    # output contains all expected strings
    CONTAINS_ANY = "contains_any"    # output contains at least one expected string
    EXCLUDES = "excludes"            # output contains none of the forbidden strings
    REGEX = "regex"                  # output matches the given regex pattern
    PARSE_CHECK = "parse_check"      # output parses as json/python/sql/yaml
    LENGTH_RANGE = "length_range"    # char or token count within (min, max)
    STATE_CHECK = "state_check"      # env state matches expected (agent evals)
    TOOL_CALLS = "tool_calls"        # specific tools called with matching params
    TRANSCRIPT = "transcript"        # constraints on trace (turns, tokens, ...)

    # ── Model-based (uses an LLM, has cost) ────────────────────────
    LLM_JUDGE = "llm_judge"          # single LLM grades output via rubric
    LLM_PANEL = "llm_panel"          # N LLMs grade; returns mean + variance
    PAIRWISE = "pairwise"            # LLM picks better of two outputs (A/B)
    SIMILARITY = "similarity"        # similarity to reference answer
    RUBRIC = "rubric"                # structured multi-criterion LLM rubric

    # ── Human ──────────────────────────────────────────────────────
    HUMAN_QUEUE = "human_queue"      # routes to human review; result pending

    # ── Escape hatch ───────────────────────────────────────────────
    CUSTOM = "custom"                # user-supplied scorer callable


CODE_BASED = {
    EvalType.CONTAINS_ALL, EvalType.CONTAINS_ANY, EvalType.EXCLUDES,
    EvalType.REGEX, EvalType.PARSE_CHECK, EvalType.LENGTH_RANGE,
    EvalType.STATE_CHECK, EvalType.TOOL_CALLS, EvalType.TRANSCRIPT,
}
MODEL_BASED = {
    EvalType.LLM_JUDGE, EvalType.LLM_PANEL, EvalType.PAIRWISE,
    EvalType.SIMILARITY, EvalType.RUBRIC,
}
