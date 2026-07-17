"""SQLAlchemy models — schema §12 of the spec.

TEXT is used where Postgres would use JSONB (SQLite has no native JSONB).
Append-only invariants: trials, spans, and grader results are never updated
after insert except (1) pending_human resolution and (2) retention pruning.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def uid() -> str:
    return uuid.uuid4().hex


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class JsonMixin:
    @staticmethod
    def dumps(obj) -> str:
        return json.dumps(obj, default=str)

    @staticmethod
    def loads(text: str | None):
        return json.loads(text) if text else None


class Prompt(Base, JsonMixin):
    __tablename__ = "prompts"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    name: Mapped[str] = mapped_column(String(200), unique=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)


class PromptVersion(Base, JsonMixin):
    __tablename__ = "prompt_versions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    prompt_id: Mapped[str] = mapped_column(ForeignKey("prompts.id"), nullable=False, index=True)
    parent_id: Mapped[str | None] = mapped_column(ForeignKey("prompt_versions.id"), nullable=True)
    branch_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    version_number: Mapped[int] = mapped_column(Integer, nullable=False)
    system_text: Mapped[str] = mapped_column(Text, nullable=False)
    user_text: Mapped[str | None] = mapped_column(Text, nullable=True)   # {var} template
    model_config_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    label: Mapped[str | None] = mapped_column(String(200), nullable=True)
    is_main_head: Mapped[bool] = mapped_column(Boolean, default=False)
    last_pass_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_pass_rate_se: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_run_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class Suite(Base, JsonMixin):
    __tablename__ = "suites"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    name: Mapped[str] = mapped_column(String(200), unique=True, nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    fn_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    eval_mode: Mapped[str] = mapped_column(String(20), default="single_turn")
    suite_type: Mapped[str] = mapped_column(String(20), default="capability")
    scoring: Mapped[str] = mapped_column(String(20), default="all")
    pass_threshold: Mapped[float | None] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(20), default="manual")
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)


class CheckRow(Base, JsonMixin):
    __tablename__ = "checks"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    suite_id: Mapped[str] = mapped_column(ForeignKey("suites.id"), nullable=False, index=True)
    check_id: Mapped[str] = mapped_column(String(100), nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    eval_type: Mapped[str] = mapped_column(String(40), nullable=False)
    expected_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    params_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    weight: Mapped[float] = mapped_column(Float, default=1.0)


class TestCase(Base, JsonMixin):
    __tablename__ = "test_cases"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    suite_id: Mapped[str] = mapped_column(ForeignKey("suites.id"), nullable=False, index=True)
    label: Mapped[str] = mapped_column(String(300), nullable=False)
    inputs_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    expected_output: Mapped[str | None] = mapped_column(Text, nullable=True)
    source: Mapped[str] = mapped_column(String(20), default="manual")  # manual|synth|from_trace
    synth_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class Run(Base, JsonMixin):
    __tablename__ = "runs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    label: Mapped[str | None] = mapped_column(String(300), nullable=True)
    # human-readable "what was tested"; auto-generated when not provided
    prompt_version_id: Mapped[str] = mapped_column(ForeignKey("prompt_versions.id"), nullable=False)
    suite_id: Mapped[str] = mapped_column(ForeignKey("suites.id"), nullable=False, index=True)
    k: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(20), default="pending")
    # pending | running | done | failed | cancelled
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    config_json: Mapped[str] = mapped_column(Text, default="{}")   # snapshot (axiom A8)
    code_version: Mapped[str | None] = mapped_column(String(60), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(nullable=True)
    pass_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    pass_rate_se: Mapped[float | None] = mapped_column(Float, nullable=True)
    pass_at_k: Mapped[float | None] = mapped_column(Float, nullable=True)
    pass_hat_k: Mapped[float | None] = mapped_column(Float, nullable=True)
    metrics_json: Mapped[str | None] = mapped_column(Text, nullable=True)


class Trial(Base, JsonMixin):
    __tablename__ = "trials"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id"), nullable=False, index=True)
    test_case_id: Mapped[str] = mapped_column(ForeignKey("test_cases.id"), nullable=False, index=True)
    trial_index: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="pending")
    # pending | running | done | error
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    seed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    passed: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(nullable=True)


class GraderResultRow(Base, JsonMixin):
    __tablename__ = "grader_results"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    trial_id: Mapped[str] = mapped_column(ForeignKey("trials.id"), nullable=False, index=True)
    check_id: Mapped[str] = mapped_column(String(100), nullable=False)
    eval_type: Mapped[str] = mapped_column(String(40), nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="ok")  # ok|error|pending_human
    passed: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    score: Mapped[float | None] = mapped_column(Float, nullable=True)
    detail: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    grader_version: Mapped[str] = mapped_column(String(20), default="1.0")
    judge_prompt_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)


class HumanReview(Base, JsonMixin):
    __tablename__ = "human_reviews"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    grader_result_id: Mapped[str] = mapped_column(ForeignKey("grader_results.id"), nullable=False)
    assignee: Mapped[str | None] = mapped_column(String(100), nullable=True)
    passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class LLMSpan(Base, JsonMixin):
    __tablename__ = "llm_spans"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    trial_id: Mapped[str] = mapped_column(ForeignKey("trials.id"), nullable=False, index=True)
    parent_span_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    name: Mapped[str] = mapped_column(String(200), default="")
    span_type: Mapped[str] = mapped_column(String(20), default="llm")
    # llm | judge | tool | node | chain
    model: Mapped[str] = mapped_column(String(120), nullable=False, default="")
    status: Mapped[str] = mapped_column(String(10), default="ok")   # ok | error
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    messages_in_json: Mapped[str] = mapped_column(Text, nullable=False)
    message_out_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ttft_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    purpose: Mapped[str] = mapped_column(String(20), default="trial")
    started_at: Mapped[datetime] = mapped_column(default=utcnow)
    finished_at: Mapped[datetime] = mapped_column(default=utcnow)


class FailureCluster(Base, JsonMixin):
    __tablename__ = "failure_clusters"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    size: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class TrialCluster(Base):
    __tablename__ = "trial_clusters"
    cluster_id: Mapped[str] = mapped_column(ForeignKey("failure_clusters.id"), primary_key=True)
    trial_id: Mapped[str] = mapped_column(ForeignKey("trials.id"), primary_key=True)


class SynthBatch(Base, JsonMixin):
    __tablename__ = "synth_batches"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    suite_id: Mapped[str] = mapped_column(ForeignKey("suites.id"), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(20), default="pending")
    target_n: Mapped[int] = mapped_column(Integer, nullable=False)
    planner_model: Mapped[str] = mapped_column(String(120), nullable=False)
    executor_model: Mapped[str] = mapped_column(String(120), nullable=False)
    judge_model: Mapped[str] = mapped_column(String(120), nullable=False)
    target_model: Mapped[str | None] = mapped_column(String(120), nullable=True)
    seed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    plan_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class SynthCandidate(Base, JsonMixin):
    __tablename__ = "synth_candidates"
    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=uid)
    batch_id: Mapped[str] = mapped_column(ForeignKey("synth_batches.id"), nullable=False, index=True)
    variant_type: Mapped[str] = mapped_column(String(40), nullable=False)
    input_json: Mapped[str] = mapped_column(Text, nullable=False)
    expected_output: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(20), default="review_queue")
    # auto_accepted | review_queue | accepted | rejected | dropped
    drop_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_by: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
