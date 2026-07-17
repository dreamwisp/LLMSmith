"""EvalRunner — executes a Run: k trials per case, grading, aggregation.

Error taxonomy (axiom A7): provider errors after retries make the trial
status=error and it is EXCLUDED from pass-rate denominators; a wrong or
refused answer is a FAILURE and counts. Never conflate the two.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import select

from llmsmith import __version__
from llmsmith.core import stats
from llmsmith.core.cluster import cluster_failures
from llmsmith.core.decorator import Check, EvalEntry, GraderError
from llmsmith.core.eval_types import EvalType
from llmsmith.core.events import EventBroker
from llmsmith.core.graders.base import GraderContext, GraderResult, LLMSpanSummary, get_grader
from llmsmith.core.router import AuthError, ModelRouter, ProviderError
from llmsmith.core.tracer import Tracer
from llmsmith.storage.db import session_factory
from llmsmith.storage.models import (
    CheckRow, FailureCluster, GraderResultRow, LLMSpan, PromptVersion, Run,
    Suite, TestCase, Trial, TrialCluster,
)


def _utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _render_messages(pv: PromptVersion, inputs: dict) -> list[dict]:
    msgs = [{"role": "system", "content": pv.system_text}]
    if pv.user_text:
        try:
            user = pv.user_text.format(**inputs)
        except (KeyError, IndexError):
            user = pv.user_text + "\n\nInputs: " + json.dumps(inputs)
    else:
        user = json.dumps(inputs)
    msgs.append({"role": "user", "content": user})
    return msgs


def _checks_from_rows(rows: list[CheckRow]) -> tuple[Check, ...]:
    out = []
    for i, row in enumerate(sorted(rows, key=lambda r: r.position)):
        out.append(Check(
            eval_type=EvalType(row.eval_type),
            expected=CheckRow.loads(row.expected_json),
            weight=row.weight,
            params=CheckRow.loads(row.params_json) or {},
            check_id=row.check_id or f"{row.eval_type}-{i}",
        ))
    return tuple(out)


def _judge_hash(check: Check) -> str | None:
    if EvalType(check.eval_type) in (EvalType.LLM_JUDGE, EvalType.LLM_PANEL,
                                     EvalType.RUBRIC, EvalType.PAIRWISE):
        return hashlib.sha256(json.dumps(check.expected, default=str).encode()).hexdigest()[:16]
    return None


@dataclass
class TrialOutcome:
    trial: Trial
    results: list[GraderResult]
    spans: list


async def _run_trial(
    router: ModelRouter,
    pv: PromptVersion,
    case: TestCase,
    checks: tuple[Check, ...],
    entry: EvalEntry,
    run: Run,
    trial_index: int,
    judge_model: str,
    base_seed: int,
    fn=None,   # registered @eval function; when set it replaces prompt rendering
) -> TrialOutcome:
    from llmsmith.storage.models import uid
    trial = Trial(id=uid(), run_id=run.id, test_case_id=case.id,
                  trial_index=trial_index, status="running", started_at=_utcnow())
    seed = (base_seed * 1_000_003 + hash(case.id) % 997 + trial_index) % 2**31
    trial.seed = seed
    tracer = Tracer(trial_id=trial.id)
    mc = PromptVersion.loads(pv.model_config_json) or {}
    from llmsmith.settings import get_settings
    model = mc.get("model") or get_settings().models.default
    inputs = TestCase.loads(case.inputs_json) or {}
    results: list[GraderResult] = []

    tool_log: list = []
    try:
        if fn is not None:
            # SDK path: execute the user's @eval function with the ambient
            # tracer + tool log set — llm(), span(), @traced_tool, and framework
            # callbacks all land in this trial's trace.
            from llmsmith.instrument import current_tool_log, current_tracer
            token = current_tracer.set(tracer)
            token_log = current_tool_log.set(tool_log)
            try:
                result = fn(**inputs)
                if hasattr(result, "__await__"):
                    result = await result
            finally:
                current_tracer.reset(token)
                current_tool_log.reset(token_log)
            output = result if isinstance(result, str) else json.dumps(result, default=str)
        else:
            resp = await tracer.traced_call(
                router, _render_messages(pv, inputs), model,
                seed=seed, temperature=mc.get("temperature"),
                max_tokens=mc.get("max_tokens"), purpose="trial")
            output = resp.text
        trial.output_text = output

        async def judge_fn(messages, model=None):
            return await tracer.traced_call(router, messages, model or judge_model,
                                            purpose="judge", seed=seed)

        span_summaries = [LLMSpanSummary(s.model, s.prompt_tokens or 0,
                                         s.completion_tokens or 0, s.latency_ms, 1)
                          for s in tracer.spans]
        for check in checks:
            ctx = GraderContext(
                trial_id=trial.id, test_case=case, spans=span_summaries,
                model_config=mc, judge_model=judge_model, judge_fn=judge_fn,
                seed=seed, expected_output=case.expected_output,
                params=check.params, tool_log=tool_log, inputs=inputs,
            )
            grader = get_grader(check.eval_type)
            try:
                results.append(await grader.grade(output, check.expected, ctx))
            except Exception as exc:  # unexpected grader crash → grader error
                results.append(GraderResult(
                    passed=None, score=None, eval_type=EvalType(check.eval_type).value,
                    detail="grader crashed", status="error", error=repr(exc)[:2000]))

        pending = any(r.status == "pending_human" for r in results)
        try:
            trial.score = entry.trial_score(results)
            trial.passed = None if pending else entry.trial_passed(results)
        except GraderError:
            if pending:
                trial.score, trial.passed = None, None
            else:
                raise
        trial.status = "done"
    except AuthError:
        raise
    except (ProviderError, Exception) as exc:
        trial.status = "error"
        trial.error = f"{exc!r}\n{traceback.format_exc(limit=3)}"[:4000]

    trial.finished_at = _utcnow()
    return TrialOutcome(trial=trial, results=results, spans=tracer.spans)


async def _persist_outcome(session, outcome: TrialOutcome,
                           checks: tuple[Check, ...]) -> None:
    # Without relationship() mappings SQLAlchemy does not order inserts across
    # tables by FK — flush the trial first so grader_results/llm_spans can
    # reference it within the same transaction.
    session.add(outcome.trial)
    await session.flush()
    for check, res in zip(checks, outcome.results):
        session.add(GraderResultRow(
            trial_id=outcome.trial.id, check_id=check.check_id,
            eval_type=res.eval_type, status=res.status, passed=res.passed,
            score=res.score, detail=res.detail, error=res.error,
            grader_version=res.grader_version, latency_ms=res.latency_ms,
            judge_prompt_hash=_judge_hash(check),
        ))
    await session.flush()
    # parents start before their children — insertion order satisfies the
    # self-referential parent_span_id FK
    for s in sorted(outcome.spans, key=lambda sp: sp.started_at):
        session.add(LLMSpan(
            id=s.id, trial_id=outcome.trial.id, parent_span_id=s.parent_span_id,
            model=s.model, status=s.status, error=s.error,
            messages_in_json=json.dumps(s.messages_in, default=str),
            message_out_json=json.dumps(s.message_out, default=str) if s.message_out else None,
            prompt_tokens=s.prompt_tokens, completion_tokens=s.completion_tokens,
            total_tokens=(s.prompt_tokens or 0) + (s.completion_tokens or 0),
            cost_usd=s.cost_usd, latency_ms=s.latency_ms, ttft_ms=s.ttft_ms,
            purpose=s.purpose, started_at=s.started_at, finished_at=s.finished_at,
            name=s.name or s.model, span_type=s.span_type,
        ))


def _se_warning_threshold() -> float:
    from llmsmith.settings import get_settings
    return get_settings().stats.se_warning_threshold


def _percentile(values: list[int | float], q: float) -> float | None:
    if not values:
        return None
    vs = sorted(values)
    idx = min(len(vs) - 1, int(q / 100 * len(vs)))
    return float(vs[idx])


def compute_metrics(run: Run, trials: list[Trial], spans: list[LLMSpan],
                    n_pending: int) -> dict:
    """Metric registry snapshot (§10). Case-level everywhere (axiom A9)."""
    done = [t for t in trials if t.status == "done" and t.passed is not None]
    errors = [t for t in trials if t.status == "error"]

    by_case: dict[str, list[float]] = {}
    for t in done:
        by_case.setdefault(t.test_case_id, []).append(1.0 if t.passed else 0.0)
    score_by_case: dict[str, list[float]] = {}
    for t in done:
        if t.score is not None:
            score_by_case.setdefault(t.test_case_id, []).append(t.score)

    summary = stats.suite_summary(by_case)
    k = run.k
    pk, phk = [], []
    for case_trials in by_case.values():
        n, c = len(case_trials), int(sum(case_trials))
        if n >= k:
            pk.append(stats.pass_at_k(n, c, k))
            phk.append(stats.pass_hat_k(n, c, k))

    trial_spans = [s for s in spans if s.purpose == "trial"]
    lat = [s.latency_ms for s in trial_spans]
    costs = [s.cost_usd for s in spans if s.cost_usd is not None]
    n_total = len(done) + len(errors)

    m = {
        "pass_rate": summary.mean,
        "pass_rate_se": summary.se,
        "pass_rate_ci_lo": summary.ci_lo,
        "pass_rate_ci_hi": summary.ci_hi,
        "ci_method": summary.ci_method,
        "pass_at_k": sum(pk) / len(pk) if pk else None,
        "pass_hat_k": sum(phk) / len(phk) if phk else None,
        "n_cases": summary.n_cases,
        "n_trials": len(trials),
        "n_failures": sum(1 for t in done if t.passed is False),
        "n_errors": len(errors),
        "error_rate": len(errors) / n_total if n_total else 0.0,
        "n_pending_human": n_pending,
        "se_warning": (summary.se >= _se_warning_threshold())
                      if summary.se == summary.se else True,
        "latency_p50_ms": _percentile(lat, 50),
        "latency_p90_ms": _percentile(lat, 90),
        "latency_p99_ms": _percentile(lat, 99),
        "prompt_tokens_mean": (sum(s.prompt_tokens or 0 for s in trial_spans) / len(trial_spans))
                              if trial_spans else None,
        "completion_tokens_mean": (sum(s.completion_tokens or 0 for s in trial_spans)
                                   / len(trial_spans)) if trial_spans else None,
        "cost_usd_total": sum(costs) if costs else None,
        "cost_usd_per_trial": (sum(costs) / len(done)) if costs and done else None,
        "n_spans_per_trial": len(spans) / len(trials) if trials else 0,
        "grader_score_mean": (
            stats.suite_summary(score_by_case).mean if score_by_case else None),
        "grader_score_se": (
            stats.suite_summary(score_by_case).se if score_by_case else None),
    }
    return m


async def execute_run(run_id: str, broker: EventBroker,
                      router: ModelRouter | None = None,
                      parallel: int = 8) -> None:
    """Background task: run all trials, aggregate, cluster, publish SSE."""
    sf = session_factory()
    router = router or ModelRouter()
    db_lock = asyncio.Lock()

    async with sf() as session:
        run = await session.get(Run, run_id)
        if run is None:
            return
        try:
            suite = await session.get(Suite, run.suite_id)
            pv = await session.get(PromptVersion, run.prompt_version_id)
            cases = list((await session.execute(
                select(TestCase).where(TestCase.suite_id == suite.id))).scalars())
            check_rows = list((await session.execute(
                select(CheckRow).where(CheckRow.suite_id == suite.id))).scalars())
            if not cases or not check_rows:
                raise RuntimeError("suite has no cases or no checks")
            checks = _checks_from_rows(check_rows)
            entry = EvalEntry(fn=None, name=suite.name, checks=checks,
                              scoring=suite.scoring or "all",
                              pass_threshold=suite.pass_threshold or 1.0)
            # SDK path: a registered @eval function takes over trial execution
            from llmsmith.core.decorator import registry as code_registry
            fn_entry = code_registry().get(suite.fn_name or "")
            trial_fn = fn_entry.fn if fn_entry else None
            from llmsmith.settings import get_settings
            st = get_settings()
            cfg = Run.loads(run.config_json) or {}
            judge_model = cfg.get("judge_model") or st.models.judge
            base_seed = int(cfg.get("seed") or st.run_defaults.seed)
            parallel = int(cfg.get("parallel") or st.run_defaults.parallel)

            run.status = "running"
            run.started_at = _utcnow()
            run.code_version = __version__
            await session.commit()
            broker.publish(run.id, "run_started",
                           {"run_id": run.id, "n_cases": len(cases), "k": run.k})

            sem = asyncio.Semaphore(parallel)
            total = len(cases) * run.k
            done_count = 0
            err_count = 0

            async def one(case: TestCase, idx: int):
                nonlocal done_count, err_count
                if broker.is_cancelled(run.id):
                    return
                async with sem:
                    outcome = await _run_trial(router, pv, case, checks, entry,
                                               run, idx, judge_model, base_seed,
                                               fn=trial_fn)
                async with db_lock:
                    async with sf() as s2:
                        await _persist_outcome(s2, outcome, checks)
                        await s2.commit()
                done_count += 1
                if outcome.trial.status == "error":
                    err_count += 1
                broker.publish(run.id, "trial_complete", {
                    "trial_id": outcome.trial.id, "case_id": case.id,
                    "case_label": case.label, "trial_index": idx,
                    "status": outcome.trial.status,
                    "passed": outcome.trial.passed, "score": outcome.trial.score,
                    "per_check": [
                        {"check_id": c.check_id, "status": r.status,
                         "passed": r.passed, "score": r.score, "detail": r.detail}
                        for c, r in zip(checks, outcome.results)],
                })
                broker.publish(run.id, "progress",
                               {"done": done_count, "total": total, "errors": err_count})

            async with asyncio.TaskGroup() as tg:
                for case in cases:
                    for idx in range(run.k):
                        tg.create_task(one(case, idx))

            # ── aggregate ────────────────────────────────────────────
            trials = list((await session.execute(
                select(Trial).where(Trial.run_id == run.id))).scalars())
            trial_ids = [t.id for t in trials]
            spans = list((await session.execute(
                select(LLMSpan).where(LLMSpan.trial_id.in_(trial_ids)))).scalars()) \
                if trial_ids else []
            pending_rows = list((await session.execute(
                select(GraderResultRow).where(
                    GraderResultRow.trial_id.in_(trial_ids),
                    GraderResultRow.status == "pending_human"))).scalars()) \
                if trial_ids else []

            metrics = compute_metrics(run, trials, spans, len(pending_rows))
            if broker.is_cancelled(run.id):
                metrics["partial"] = True

            # ── cluster failures (§9) ────────────────────────────────
            failed = [t for t in trials if t.status == "done" and t.passed is False]
            gr_by_trial: dict[str, list[GraderResultRow]] = {}
            if failed:
                rows = list((await session.execute(
                    select(GraderResultRow).where(
                        GraderResultRow.trial_id.in_([t.id for t in failed])))).scalars())
                for row in rows:
                    gr_by_trial.setdefault(row.trial_id, []).append(row)
            clusters = cluster_failures(failed, gr_by_trial)
            for cl in clusters:
                fc = FailureCluster(run_id=run.id, name=cl["name"],
                                    description=cl["description"], size=len(cl["trial_ids"]))
                session.add(fc)
                await session.flush()
                for tid in cl["trial_ids"]:
                    session.add(TrialCluster(cluster_id=fc.id, trial_id=tid))
            metrics["n_clusters"] = len(clusters)

            run.status = "cancelled" if broker.is_cancelled(run.id) else "done"
            run.finished_at = _utcnow()
            run.pass_rate = metrics["pass_rate"]
            run.pass_rate_se = None if metrics["pass_rate_se"] != metrics["pass_rate_se"] \
                else metrics["pass_rate_se"]
            run.pass_at_k = metrics["pass_at_k"]
            run.pass_hat_k = metrics["pass_hat_k"]
            run.metrics_json = json.dumps(metrics, default=str)

            pv.last_pass_rate = run.pass_rate
            pv.last_pass_rate_se = run.pass_rate_se
            pv.last_run_id = run.id
            await session.commit()
            broker.publish(run.id, "run_complete", {
                "run_id": run.id, "status": run.status, "metrics": metrics,
                "clusters": [{"name": c["name"], "size": len(c["trial_ids"])}
                             for c in clusters]})
        except Exception as exc:
            run.status = "failed"
            run.error = f"{exc!r}"[:4000]
            run.finished_at = _utcnow()
            await session.commit()
            broker.publish(run.id, "run_error", {"run_id": run.id, "error": run.error})
