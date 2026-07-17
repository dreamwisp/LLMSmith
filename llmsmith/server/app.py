"""FastAPI app — REST/SSE contract (§11). Serves the dashboard UI at /.

Binds 127.0.0.1 by default; there is one eval engine shared with the CLI
(axiom A5).
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import desc, func, select

from llmsmith import __version__
from llmsmith.core import stats
from llmsmith.labels import auto_run_label
from llmsmith.settings import get_settings
from llmsmith.core.events import broker, sse_format
from llmsmith.core.router import ModelRouter
from llmsmith.core.runner import compute_metrics, execute_run
from llmsmith.core import synth as synth_mod
from llmsmith.storage.db import init_db, session_factory
from llmsmith.storage.models import (
    CheckRow, FailureCluster, GraderResultRow, HumanReview, LLMSpan, Prompt,
    PromptVersion, Run, Suite, SynthBatch, SynthCandidate, TestCase, Trial,
    TrialCluster,
)

STATIC_DIR = Path(__file__).parent.parent / "ui" / "static"

app = FastAPI(title="LLMSmith", version=__version__)
router_singleton = ModelRouter()


def _utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


@app.on_event("startup")
async def _startup():
    await init_db()
    from llmsmith.sync import load_configured_modules, sync_registry
    try:
        loaded = load_configured_modules()   # llmsmith.yaml `modules:` (§16)
        if loaded:
            await sync_registry()            # keep suites/checks current
    except Exception as exc:                 # a bad module must not kill the server
        import logging
        logging.getLogger("llmsmith").warning("module load failed: %r", exc)


# ── helpers ───────────────────────────────────────────────────────────
def _run_dict(r: Run) -> dict:
    return {
        "id": r.id, "label": r.label,
        "suite_id": r.suite_id, "prompt_version_id": r.prompt_version_id,
        "k": r.k, "status": r.status, "error": r.error,
        "started_at": str(r.started_at), "finished_at": str(r.finished_at),
        "pass_rate": r.pass_rate, "pass_rate_se": r.pass_rate_se,
        "pass_at_k": r.pass_at_k, "pass_hat_k": r.pass_hat_k,
        "metrics": Run.loads(r.metrics_json), "config": Run.loads(r.config_json),
        "code_version": r.code_version,
    }


def _trial_dict(t: Trial) -> dict:
    return {
        "id": t.id, "run_id": t.run_id, "test_case_id": t.test_case_id,
        "trial_index": t.trial_index, "status": t.status, "error": t.error,
        "seed": t.seed, "output_text": t.output_text, "passed": t.passed,
        "score": t.score, "started_at": str(t.started_at),
    }


# ── health & settings ────────────────────────────────────────────────
@app.get("/api/v1/health")
async def health():
    return {"ok": True, "version": __version__}


@app.get("/api/v1/settings")
async def settings_view():
    """Effective settings, secrets redacted. Edit llmsmith.yaml + restart."""
    from llmsmith.settings import config_path
    p = config_path()
    return {"config_file": str(p) if p else None,
            "settings": get_settings().redacted()}


# ── overview (dashboard home) ────────────────────────────────────────
@app.get("/api/v1/overview")
async def overview():
    sf = session_factory()
    async with sf() as s:
        suites = list((await s.execute(select(Suite))).scalars())
        out = []
        for suite in suites:
            runs = list((await s.execute(
                select(Run).where(Run.suite_id == suite.id)
                .order_by(desc(Run.started_at)).limit(12))).scalars())
            n_cases = (await s.execute(
                select(func.count()).select_from(TestCase)
                .where(TestCase.suite_id == suite.id))).scalar()
            src_rows = (await s.execute(
                select(TestCase.source, func.count()).where(TestCase.suite_id == suite.id)
                .group_by(TestCase.source))).all()
            latest = runs[0] if runs else None
            se = latest.pass_rate_se if latest else None
            p = latest.pass_rate if (latest and latest.pass_rate is not None) else 0.7
            st = get_settings().stats
            out.append({
                "id": suite.id, "name": suite.name, "description": suite.description,
                "suite_type": suite.suite_type, "eval_mode": suite.eval_mode,
                "n_cases": n_cases, "sources": {k: v for k, v in src_rows},
                "latest_run": _run_dict(latest) if latest else None,
                "history": [{"id": r.id, "pass_rate": r.pass_rate,
                             "se": r.pass_rate_se, "status": r.status,
                             "started_at": str(r.started_at)}
                            for r in reversed(runs)],
                "se_warning": bool(se is not None and se >= st.se_warning_threshold),
                "saturated": (len(runs) >= st.saturated_window and
                              all((r.pass_rate or 0) > st.saturated_pass_rate
                                  for r in runs[:st.saturated_window])),
                "cases_needed": max(0, stats.cases_needed_for_se(
                    p, st.se_target) - (n_cases or 0)),
            })
        return {"suites": out}


# ── prompts ───────────────────────────────────────────────────────────
class PromptIn(BaseModel):
    name: str


class VersionIn(BaseModel):
    system_text: str
    user_text: str | None = None
    model: str | None = None            # default: settings.models.default
    temperature: float | None = None
    max_tokens: int | None = None
    label: str | None = None
    parent_id: str | None = None


@app.get("/api/v1/prompts")
async def list_prompts():
    sf = session_factory()
    async with sf() as s:
        prompts = list((await s.execute(select(Prompt))).scalars())
        out = []
        for p in prompts:
            versions = list((await s.execute(
                select(PromptVersion).where(PromptVersion.prompt_id == p.id)
                .order_by(PromptVersion.version_number))).scalars())
            out.append({"id": p.id, "name": p.name, "versions": [
                {"id": v.id, "version_number": v.version_number, "label": v.label,
                 "is_main_head": v.is_main_head, "system_text": v.system_text,
                 "user_text": v.user_text,
                 "model_config": PromptVersion.loads(v.model_config_json),
                 "last_pass_rate": v.last_pass_rate,
                 "last_pass_rate_se": v.last_pass_rate_se}
                for v in versions]})
        return {"prompts": out}


@app.post("/api/v1/prompts")
async def create_prompt(body: PromptIn):
    sf = session_factory()
    async with sf() as s:
        p = Prompt(name=body.name)
        s.add(p)
        await s.commit()
        return {"id": p.id}


@app.post("/api/v1/prompts/{prompt_id}/versions")
async def create_version(prompt_id: str, body: VersionIn):
    sf = session_factory()
    async with sf() as s:
        if await s.get(Prompt, prompt_id) is None:
            raise HTTPException(404, "prompt_not_found")
        n = (await s.execute(
            select(func.coalesce(func.max(PromptVersion.version_number), 0))
            .where(PromptVersion.prompt_id == prompt_id))).scalar()
        mc = {"model": body.model or get_settings().models.default,
              "temperature": body.temperature, "max_tokens": body.max_tokens}
        v = PromptVersion(prompt_id=prompt_id, version_number=n + 1,
                          system_text=body.system_text, user_text=body.user_text,
                          model_config_json=json.dumps(mc), label=body.label,
                          parent_id=body.parent_id, is_main_head=(n == 0))
        s.add(v)
        await s.commit()
        return {"id": v.id, "version_number": v.version_number}


@app.post("/api/v1/prompt-versions/{version_id}/promote")
async def promote_version(version_id: str):
    sf = session_factory()
    async with sf() as s:
        v = await s.get(PromptVersion, version_id)
        if v is None:
            raise HTTPException(404, "version_not_found")
        siblings = list((await s.execute(
            select(PromptVersion).where(PromptVersion.prompt_id == v.prompt_id))).scalars())
        for sib in siblings:
            sib.is_main_head = sib.id == version_id
        await s.commit()
        return {"ok": True}


# ── suites & cases ───────────────────────────────────────────────────
class CaseIn(BaseModel):
    label: str
    inputs: dict
    expected_output: str | None = None
    source: str = "manual"


@app.get("/api/v1/suites/{suite_id}")
async def get_suite(suite_id: str):
    sf = session_factory()
    async with sf() as s:
        suite = await s.get(Suite, suite_id)
        if suite is None:
            raise HTTPException(404, "suite_not_found")
        cases = list((await s.execute(
            select(TestCase).where(TestCase.suite_id == suite_id))).scalars())
        checks = list((await s.execute(
            select(CheckRow).where(CheckRow.suite_id == suite_id)
            .order_by(CheckRow.position))).scalars())
        runs = list((await s.execute(
            select(Run).where(Run.suite_id == suite_id)
            .order_by(desc(Run.started_at)))).scalars())
        run_dicts = []
        for r in runs:
            d = _run_dict(r)
            d["suite_name"] = suite.name
            d["suite_type"] = suite.suite_type
            d["eval_mode"] = suite.eval_mode
            run_dicts.append(d)
        return {
            "id": suite.id, "name": suite.name, "description": suite.description,
            "eval_mode": suite.eval_mode, "suite_type": suite.suite_type,
            "scoring": suite.scoring, "pass_threshold": suite.pass_threshold,
            "checks": [{"check_id": c.check_id, "eval_type": c.eval_type,
                        "expected": CheckRow.loads(c.expected_json),
                        "params": CheckRow.loads(c.params_json), "weight": c.weight}
                       for c in checks],
            "cases": [{"id": c.id, "label": c.label,
                       "inputs": TestCase.loads(c.inputs_json),
                       "expected_output": c.expected_output, "source": c.source,
                       "synth_confidence": c.synth_confidence} for c in cases],
            "runs": run_dicts,
        }


@app.post("/api/v1/suites/{suite_id}/cases")
async def add_case(suite_id: str, body: CaseIn):
    sf = session_factory()
    async with sf() as s:
        if await s.get(Suite, suite_id) is None:
            raise HTTPException(404, "suite_not_found")
        c = TestCase(suite_id=suite_id, label=body.label,
                     inputs_json=json.dumps(body.inputs),
                     expected_output=body.expected_output, source=body.source)
        s.add(c)
        await s.commit()
        return {"id": c.id}


# ── runs ──────────────────────────────────────────────────────────────
class RunIn(BaseModel):
    suite_id: str
    prompt_version_id: str | None = None   # default: main head of first prompt
    label: str | None = None               # what is being tested; auto-built if empty
    k: int | None = None                   # defaults resolve from llmsmith.yaml
    parallel: int | None = None
    seed: int | None = None
    judge_model: str | None = None


@app.post("/api/v1/runs")
async def start_run(body: RunIn):
    sf = session_factory()
    async with sf() as s:
        suite = await s.get(Suite, body.suite_id)
        if suite is None:
            raise HTTPException(404, "suite_not_found")
        pv_id = body.prompt_version_id
        if pv_id is None:
            pv = (await s.execute(
                select(PromptVersion).where(PromptVersion.is_main_head == True)  # noqa: E712
                .limit(1))).scalar_one_or_none()
            if pv is None:
                raise HTTPException(400, "no_prompt_version")
            pv_id = pv.id
        else:
            pv = await s.get(PromptVersion, pv_id)
            if pv is None:
                raise HTTPException(404, "prompt_version_not_found")
        cfg = get_settings()
        run = Run(suite_id=body.suite_id, prompt_version_id=pv_id,
                  label=(body.label or "").strip() or auto_run_label(suite, pv),
                  k=body.k or cfg.run_defaults.k, status="pending",
                  config_json=json.dumps({
                      "parallel": body.parallel or cfg.run_defaults.parallel,
                      "seed": body.seed or cfg.run_defaults.seed,
                      "judge_model": body.judge_model or cfg.models.judge}))
        s.add(run)
        await s.commit()
        run_id = run.id
    asyncio.create_task(execute_run(run_id, broker, router_singleton))
    return {"run_id": run_id}


@app.get("/api/v1/runs")
async def list_runs(suite_id: str | None = None, limit: int = 50):
    sf = session_factory()
    async with sf() as s:
        q = (select(Run, Suite.name, Suite.suite_type, Suite.eval_mode)
             .join(Suite, Suite.id == Run.suite_id)
             .order_by(desc(Run.started_at)).limit(limit))
        if suite_id:
            q = q.where(Run.suite_id == suite_id)
        rows = (await s.execute(q)).all()
        out = []
        for r, suite_name, suite_type, eval_mode in rows:
            d = _run_dict(r)
            d["suite_name"] = suite_name
            d["suite_type"] = suite_type
            d["eval_mode"] = eval_mode
            out.append(d)
        return {"runs": out}


@app.get("/api/v1/runs/{run_id}")
async def get_run(run_id: str):
    sf = session_factory()
    async with sf() as s:
        run = await s.get(Run, run_id)
        if run is None:
            raise HTTPException(404, "run_not_found")
        clusters = list((await s.execute(
            select(FailureCluster).where(FailureCluster.run_id == run_id))).scalars())
        suite = await s.get(Suite, run.suite_id)
        pv = await s.get(PromptVersion, run.prompt_version_id)
        check_rows = list((await s.execute(
            select(CheckRow).where(CheckRow.suite_id == run.suite_id)
            .order_by(CheckRow.position))).scalars())
        d = _run_dict(run)
        d["checks"] = [{"check_id": c.check_id, "eval_type": c.eval_type,
                        "expected": CheckRow.loads(c.expected_json),
                        "params": CheckRow.loads(c.params_json) or {},
                        "weight": c.weight} for c in check_rows]
        d["scoring"] = suite.scoring if suite else "all"
        d["pass_threshold"] = suite.pass_threshold if suite else None
        d["suite_name"] = suite.name if suite else None
        d["prompt_version"] = ({"id": pv.id, "version_number": pv.version_number,
                                "label": pv.label,
                                "model_config": PromptVersion.loads(pv.model_config_json)}
                               if pv else None)
        d["clusters"] = [{"id": c.id, "name": c.name, "description": c.description,
                          "size": c.size} for c in clusters]
        return d


@app.delete("/api/v1/runs/{run_id}")
async def cancel_run(run_id: str):
    broker.request_cancel(run_id)
    return {"ok": True, "cancelling": run_id}


@app.get("/api/v1/runs/{run_id}/trials")
async def run_trials(run_id: str):
    sf = session_factory()
    async with sf() as s:
        trials = list((await s.execute(
            select(Trial).where(Trial.run_id == run_id)
            .order_by(Trial.started_at))).scalars())
        ids = [t.id for t in trials]
        grs = list((await s.execute(
            select(GraderResultRow).where(GraderResultRow.trial_id.in_(ids)))).scalars()) \
            if ids else []
        by_trial: dict[str, list] = {}
        for g in grs:
            by_trial.setdefault(g.trial_id, []).append(g)
        case_ids = {t.test_case_id for t in trials}
        cases = {c.id: c for c in (await s.execute(
            select(TestCase).where(TestCase.id.in_(case_ids)))).scalars()} \
            if case_ids else {}
        cluster_rows = list((await s.execute(
            select(TrialCluster, FailureCluster.name)
            .join(FailureCluster, FailureCluster.id == TrialCluster.cluster_id)
            .where(TrialCluster.trial_id.in_(ids)))).all()) if ids else []
        cluster_by_trial = {tc.trial_id: name for tc, name in cluster_rows}
        out = []
        for t in trials:
            d = _trial_dict(t)
            case = cases.get(t.test_case_id)
            d["case_label"] = case.label if case else None
            d["case_inputs"] = TestCase.loads(case.inputs_json) if case else None
            d["case_expected"] = case.expected_output if case else None
            d["case_source"] = case.source if case else None
            d["cluster"] = cluster_by_trial.get(t.id)
            d["grader_results"] = [
                {"id": g.id, "check_id": g.check_id, "eval_type": g.eval_type,
                 "status": g.status, "passed": g.passed, "score": g.score,
                 "detail": g.detail, "error": g.error,
                 "latency_ms": g.latency_ms} for g in by_trial.get(t.id, [])]
            out.append(d)
        return {"trials": out}


@app.get("/api/v1/runs/{run_id}/traces")
async def run_traces(run_id: str, trial_id: str):
    sf = session_factory()
    async with sf() as s:
        spans = list((await s.execute(
            select(LLMSpan).where(LLMSpan.trial_id == trial_id)
            .order_by(LLMSpan.started_at))).scalars())
        return {"spans": [
            {"id": sp.id, "parent_span_id": sp.parent_span_id,
             "name": sp.name or sp.model, "span_type": sp.span_type or "llm",
             "model": sp.model,
             "status": sp.status, "error": sp.error, "purpose": sp.purpose,
             "prompt_tokens": sp.prompt_tokens, "completion_tokens": sp.completion_tokens,
             "cost_usd": sp.cost_usd, "latency_ms": sp.latency_ms,
             "ttft_ms": sp.ttft_ms, "started_at": str(sp.started_at)}
            for sp in spans]}


@app.get("/api/v1/spans/{span_id}")
async def get_span(span_id: str):
    sf = session_factory()
    async with sf() as s:
        sp = await s.get(LLMSpan, span_id)
        if sp is None:
            raise HTTPException(404, "span_not_found")
        return {"id": sp.id, "model": sp.model, "status": sp.status,
                "error": sp.error,
                "messages_in": LLMSpan.loads(sp.messages_in_json),
                "message_out": LLMSpan.loads(sp.message_out_json),
                "prompt_tokens": sp.prompt_tokens,
                "completion_tokens": sp.completion_tokens,
                "cost_usd": sp.cost_usd, "latency_ms": sp.latency_ms}


@app.get("/api/v1/runs/{run_id}/stream")
async def stream_run(run_id: str):
    q = broker.subscribe(run_id)

    async def gen():
        try:
            yield sse_format("connected", {"run_id": run_id})
            while True:
                try:
                    item = await asyncio.wait_for(q.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield sse_format("heartbeat", {})
                    continue
                yield sse_format(item["event"], item["data"])
                if item["event"] in ("run_complete", "run_error"):
                    break
        finally:
            broker.unsubscribe(run_id, q)

    return StreamingResponse(gen(), media_type="text/event-stream")


# ── compare (§7.4) ───────────────────────────────────────────────────
@app.get("/api/v1/compare")
async def compare(run_a: str, run_b: str):
    sf = session_factory()
    async with sf() as s:
        async def case_scores(run_id: str) -> dict[str, float]:
            trials = list((await s.execute(
                select(Trial).where(Trial.run_id == run_id,
                                    Trial.status == "done"))).scalars())
            by_case: dict[str, list[float]] = {}
            for t in trials:
                if t.passed is not None:
                    by_case.setdefault(t.test_case_id, []).append(1.0 if t.passed else 0.0)
            return {cid: sum(v) / len(v) for cid, v in by_case.items()}

        a, b = await case_scores(run_a), await case_scores(run_b)
        if not a or not b:
            raise HTTPException(400, "runs_have_no_completed_trials")
        ra, rb = await s.get(Run, run_a), await s.get(Run, run_b)
        cmp = stats.compare_runs(a, b)
        warnings = []
        if ra and rb and ra.suite_id != rb.suite_id:
            warnings.append("runs are from different suites — pairing is meaningless")
        return {
            "run_a": _run_dict(ra) if ra else None,
            "run_b": _run_dict(rb) if rb else None,
            "delta": cmp.delta, "ci_lo": cmp.ci_lo, "ci_hi": cmp.ci_hi,
            "p_value": cmp.p_value, "significant": cmp.significant,
            "n_shared": cmp.n_shared, "unshared_a": cmp.unshared_a,
            "unshared_b": cmp.unshared_b, "method": cmp.method,
            "warnings": warnings,
        }


# ── synth (§8) ───────────────────────────────────────────────────────
class SynthIn(BaseModel):
    suite_id: str
    target_n: int = 20
    planner_model: str | None = None       # defaults resolve from llmsmith.yaml
    executor_model: str | None = None
    judge_model: str | None = None
    target_model: str | None = None
    seed: int | None = None


@app.post("/api/v1/synth")
async def start_synth(body: SynthIn):
    sf = session_factory()
    async with sf() as s:
        suite = await s.get(Suite, body.suite_id)
        if suite is None:
            raise HTTPException(404, "suite_not_found")
        cfg = get_settings()
        planner = body.planner_model or cfg.models.planner
        executor = body.executor_model or cfg.models.executor
        judge = body.judge_model or cfg.models.judge
        seed = body.seed or cfg.run_defaults.seed
        try:
            synth_mod._assert_no_leakage(executor, judge, body.target_model)
        except synth_mod.LeakageError as exc:
            raise HTTPException(400, str(exc))
        batch = SynthBatch(suite_id=body.suite_id, status="running",
                           target_n=body.target_n, planner_model=planner,
                           executor_model=executor, judge_model=judge,
                           target_model=body.target_model, seed=seed)
        s.add(batch)
        await s.commit()
        batch_id = batch.id

    async def job():
        async with sf() as s2:
            b = await s2.get(SynthBatch, batch_id)
            try:
                cases = list((await s2.execute(
                    select(TestCase).where(TestCase.suite_id == body.suite_id))).scalars())
                seeds = [{"inputs": TestCase.loads(c.inputs_json),
                          "expected_output": c.expected_output} for c in cases]
                result = await synth_mod.generate(
                    router_singleton, seeds, body.target_n,
                    body.planner_model, body.executor_model, body.judge_model,
                    body.target_model, body.seed)
                b.plan_json = json.dumps(result.plan)
                for cand in result.candidates:
                    s2.add(SynthCandidate(
                        batch_id=batch_id, variant_type=cand.variant_type,
                        input_json=json.dumps(cand.inputs),
                        expected_output=cand.expected_output,
                        confidence=cand.confidence, status=cand.status,
                        drop_reason=cand.drop_reason))
                b.status = "done"
            except Exception as exc:
                b.status, b.error = "failed", repr(exc)[:2000]
            await s2.commit()

    asyncio.create_task(job())
    return {"batch_id": batch_id}


@app.get("/api/v1/synth/{batch_id}")
async def get_synth(batch_id: str):
    sf = session_factory()
    async with sf() as s:
        b = await s.get(SynthBatch, batch_id)
        if b is None:
            raise HTTPException(404, "batch_not_found")
        cands = list((await s.execute(
            select(SynthCandidate).where(SynthCandidate.batch_id == batch_id))).scalars())
        return {"id": b.id, "suite_id": b.suite_id, "status": b.status,
                "error": b.error, "target_n": b.target_n,
                "plan": SynthBatch.loads(b.plan_json),
                "candidates": [
                    {"id": c.id, "variant_type": c.variant_type,
                     "inputs": SynthCandidate.loads(c.input_json),
                     "expected_output": c.expected_output,
                     "confidence": c.confidence, "status": c.status,
                     "drop_reason": c.drop_reason} for c in cands]}


class SynthReviewIn(BaseModel):
    accept: list[str] = []
    reject: list[str] = []


@app.post("/api/v1/synth/{batch_id}/review")
async def review_synth(batch_id: str, body: SynthReviewIn):
    sf = session_factory()
    async with sf() as s:
        b = await s.get(SynthBatch, batch_id)
        if b is None:
            raise HTTPException(404, "batch_not_found")
        added = 0
        for cid in body.accept:
            c = await s.get(SynthCandidate, cid)
            if c and c.status in ("review_queue", "auto_accepted"):
                c.status = "accepted"
                s.add(TestCase(suite_id=b.suite_id,
                               label=f"synth/{c.variant_type}/{c.id[:6]}",
                               inputs_json=c.input_json,
                               expected_output=c.expected_output,
                               source="synth", synth_confidence=c.confidence))
                added += 1
        for cid in body.reject:
            c = await s.get(SynthCandidate, cid)
            if c:
                c.status = "rejected"
        await s.commit()
        return {"added_cases": added}


# ── human review queue ───────────────────────────────────────────────
@app.get("/api/v1/review-queue")
async def review_queue():
    sf = session_factory()
    async with sf() as s:
        rows = list((await s.execute(
            select(GraderResultRow, Trial).join(Trial, Trial.id == GraderResultRow.trial_id)
            .where(GraderResultRow.status == "pending_human"))).all())
        return {"pending": [
            {"grader_result_id": g.id, "trial_id": t.id, "run_id": t.run_id,
             "eval_type": g.eval_type, "detail": g.detail,
             "output_text": t.output_text} for g, t in rows]}


class ReviewIn(BaseModel):
    passed: bool
    score: float
    note: str | None = None
    assignee: str | None = None


@app.post("/api/v1/review-queue/{grader_result_id}")
async def submit_review(grader_result_id: str, body: ReviewIn):
    """The one permitted mutation of a grader result: pending_human → ok."""
    sf = session_factory()
    async with sf() as s:
        g = await s.get(GraderResultRow, grader_result_id)
        if g is None:
            raise HTTPException(404, "grader_result_not_found")
        if g.status != "pending_human":
            raise HTTPException(409, "result_not_pending")
        g.status, g.passed, g.score = "ok", body.passed, max(0.0, min(1.0, body.score))
        s.add(HumanReview(grader_result_id=g.id, passed=body.passed,
                          score=g.score, note=body.note, assignee=body.assignee))
        # recompute the trial verdict now that the check is resolved
        trial = await s.get(Trial, g.trial_id)
        all_rows = list((await s.execute(
            select(GraderResultRow).where(GraderResultRow.trial_id == trial.id))).scalars())
        oks = [r for r in all_rows if r.status == "ok"]
        if oks and not any(r.status == "pending_human" for r in all_rows):
            trial.score = sum(r.score for r in oks) / len(oks)
            trial.passed = all(r.passed for r in oks)
        await s.commit()
        return {"ok": True}


# ── demo seeding ─────────────────────────────────────────────────────
@app.post("/api/v1/demo/seed")
async def demo_seed(run_evals: bool = True):
    from llmsmith.demo import seed_demo
    result = await seed_demo(run_evals=run_evals, broker=broker,
                             router=router_singleton)
    return result


# ── static UI ────────────────────────────────────────────────────────
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index():
        return FileResponse(str(STATIC_DIR / "index.html"))
