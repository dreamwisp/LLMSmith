"""Failure clustering (§9) — pure-python TF-IDF + greedy agglomerative.

Signature = failing grader details + tail of the output. Density-free greedy
clustering with a cosine threshold; singletons fall into 'Other'. Names are
derived from the dominant failing check, deterministically (no LLM needed —
an optional LLM labelling pass can refine names later).
"""
from __future__ import annotations

import math
import re
from collections import Counter

_WORD = re.compile(r"[a-z_]+")


def _cfg():
    from llmsmith.settings import get_settings
    return get_settings().clustering

_NAME_HINTS = [
    ("parse failed", "Format violations"),
    ("missing:", "Missing required content"),
    ("forbidden present", "Forbidden content"),
    ("fullmatch failed", "Pattern mismatches"),
    ("chars (allowed", "Length violations"),
    ("words (allowed", "Length violations"),
    ("judge:", "Judge-rejected quality"),
    ("cosine", "Reference divergence"),
    ("rejected in both orders", "Pairwise losses"),
]


def _signature(trial, grader_rows) -> str:
    details = " ".join((r.detail or "") for r in grader_rows
                       if r.passed is False or r.status == "error")
    tail = (trial.output_text or "")[-300:]
    return f"{details} || {tail}"


def _vec(text: str) -> Counter:
    return Counter(_WORD.findall(text.lower()))


def _cos(a: Counter, b: Counter) -> float:
    common = set(a) & set(b)
    dot = sum(a[w] * b[w] for w in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def _name_for(details: list[str]) -> tuple[str, str]:
    joined = " ".join(details).lower()
    for hint, name in _NAME_HINTS:
        if hint in joined:
            sample = next((d for d in details if hint in d.lower()), details[0] if details else "")
            return name, sample[:200]
    top = Counter(_WORD.findall(joined)).most_common(3)
    words = ", ".join(w for w, _ in top) or "unlabelled"
    return f"Failure pattern: {words}", (details[0][:200] if details else "")


def cluster_failures(failed_trials: list, grader_rows_by_trial: dict[str, list]) -> list[dict]:
    """Returns [{name, description, trial_ids}]."""
    cfg = _cfg()
    if len(failed_trials) < cfg.min_failures:
        if failed_trials:
            details = []
            for t in failed_trials:
                details += [(r.detail or "") for r in grader_rows_by_trial.get(t.id, [])
                            if r.passed is False]
            name, desc = _name_for(details)
            return [{"name": name, "description": desc,
                     "trial_ids": [t.id for t in failed_trials]}]
        return []

    items = []
    for t in failed_trials:
        rows = grader_rows_by_trial.get(t.id, [])
        items.append((t, _vec(_signature(t, rows)), rows))

    clusters: list[dict] = []
    for t, v, rows in items:
        best, best_sim = None, 0.0
        for cl in clusters:
            sim = _cos(v, cl["_centroid"])
            if sim > best_sim:
                best, best_sim = cl, sim
        if best is not None and best_sim >= cfg.similarity_threshold:
            best["trial_ids"].append(t.id)
            best["_centroid"] += v
            best["_details"] += [(r.detail or "") for r in rows if r.passed is False]
        else:
            clusters.append({
                "trial_ids": [t.id], "_centroid": Counter(v),
                "_details": [(r.detail or "") for r in rows if r.passed is False],
            })

    named, other_ids = [], []
    for cl in clusters:
        if len(cl["trial_ids"]) < 2:
            other_ids += cl["trial_ids"]
            continue
        name, desc = _name_for(cl["_details"])
        named.append({"name": name, "description": desc, "trial_ids": cl["trial_ids"]})
    if other_ids:
        named.append({"name": "Other", "description": "singleton failures",
                      "trial_ids": other_ids})
    named.sort(key=lambda c: -len(c["trial_ids"]))
    return named
