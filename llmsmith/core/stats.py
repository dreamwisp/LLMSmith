"""Statistics — the ONLY module that computes eval statistics (axioms A3, A9).

Everything aggregates at case level first (axiom A9): the k trials of one
test case share an input and are correlated, so the unit of independence is
the CASE. Pure stdlib — no numpy/scipy.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from math import comb, sqrt
from statistics import NormalDist, mean, stdev

SE_WARNING_THRESHOLD = 0.10   # UI red badge at or above this (axiom A3)
SE_TARGET_DEFAULT = 0.05      # synth generator targets this
MIN_CASES_REGRESSION = 200    # recommended floor for regression baselines

_NORM = NormalDist()

# Two-sided 97.5% t critical values for df 1..30; beyond 30 a Cornish-Fisher
# expansion around the normal quantile is accurate to <0.1%.
_T975 = [
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
]


def t_critical(df: int, alpha: float = 0.05) -> float:
    """Two-sided t critical value."""
    if df < 1:
        return float("nan")
    z = _NORM.inv_cdf(1 - alpha / 2)
    if alpha == 0.05 and df <= 30:
        return _T975[df - 1]
    # Cornish-Fisher expansion of the t quantile in terms of z
    g1 = (z**3 + z) / 4
    g2 = (5 * z**5 + 16 * z**3 + 3 * z) / 96
    g3 = (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384
    return z + g1 / df + g2 / df**2 + g3 / df**3


# ── Level 1: aggregate the k trials of one case ──────────────────────
def case_score(trial_scores: list[float]) -> float:
    return mean(trial_scores)


# ── Level 2: aggregate cases across the suite ────────────────────────
@dataclass
class SuiteSummary:
    mean: float
    se: float
    n_cases: int
    ci_lo: float
    ci_hi: float
    ci_method: str


def suite_summary(scores_by_case: dict[str, list[float]]) -> SuiteSummary:
    """Cluster-aware aggregation (axiom A9). Error trials excluded upstream (A7)."""
    means = [case_score(v) for v in scores_by_case.values() if v]
    n = len(means)
    if n == 0:
        return SuiteSummary(float("nan"), float("nan"), 0, float("nan"), float("nan"), "none")
    m = mean(means)
    if n < 2:
        return SuiteSummary(m, float("nan"), n, float("nan"), float("nan"), "none")
    se = stdev(means) / sqrt(n)

    binary = all(s in (0.0, 1.0) for s in means)
    if binary:
        lo, hi = wilson_interval(round(sum(means)), n)
        method = "wilson"
    else:
        lo, hi = t_interval(means)
        # scores live in [0,1]; clamp the t interval to the support
        lo, hi = max(0.0, lo), min(1.0, hi)
        method = "t"
    return SuiteSummary(m, se, n, lo, hi, method)


# ── pass@k and pass^k ────────────────────────────────────────────────
def pass_at_k(n: int, c: int, k: int) -> float:
    """P(at least one of k sampled trials passes).
    Unbiased estimator from Chen et al. 2021 (Codex paper). n >= k."""
    if n < k:
        raise ValueError(f"n ({n}) must be >= k ({k})")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """pass^k: P(all k sampled trials pass) — the reliability floor.
    Exact hypergeometric counterpart of pass_at_k: C(c,k)/C(n,k).
    ((c/n)**k is biased upward for small n.)"""
    if n < k:
        raise ValueError(f"n ({n}) must be >= k ({k})")
    if c < k:
        return 0.0
    return comb(c, k) / comb(n, k)


# ── Intervals ────────────────────────────────────────────────────────
def wilson_interval(passed: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial pass rate. Stays inside [0,1] and
    holds coverage at p near 0/1 and small n — where eval suites live."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = _NORM.inv_cdf(1 - alpha / 2)
    ph = passed / n
    denom = 1 + z * z / n
    centre = (ph + z * z / (2 * n)) / denom
    half = (z / denom) * sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))


def t_interval(values: list[float], alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided t CI for continuous case-level scores."""
    n = len(values)
    if n < 2:
        return (float("nan"), float("nan"))
    m = mean(values)
    se = stdev(values) / sqrt(n)
    tc = t_critical(n - 1, alpha)
    return (m - tc * se, m + tc * se)


def score_se(values: list[float]) -> float:
    if len(values) < 2:
        return float("nan")
    return stdev(values) / sqrt(len(values))


# ── Paired run comparison (llmsmith compare) ─────────────────────────
@dataclass
class Comparison:
    delta: float
    ci_lo: float
    ci_hi: float
    p_value: float | None
    significant: bool
    n_shared: int
    unshared_a: int
    unshared_b: int
    method: str = "paired-bootstrap+mcnemar"
    warnings: list[str] = field(default_factory=list)


def _mcnemar_exact(x01: int, x10: int) -> float:
    """Exact McNemar: two-sided binomial test on discordant pairs."""
    n = x01 + x10
    if n == 0:
        return 1.0
    k = min(x01, x10)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare_runs(
    a: dict[str, float],
    b: dict[str, float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int | None = 1337,
) -> Comparison:
    """Paired comparison over the SHARED cases of two runs (§7.4 of the spec).
    a, b: case_id -> case-level score. Resamples CASES, never trials (A9)."""
    shared = sorted(set(a) & set(b))
    diffs = [b[c] - a[c] for c in shared]
    n = len(diffs)
    if n == 0:
        return Comparison(float("nan"), float("nan"), float("nan"), None, False,
                          0, len(a), len(b))
    delta = mean(diffs)

    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        boots.append(mean(rng.choices(diffs, k=n)))
    boots.sort()
    lo = boots[int((alpha / 2) * n_boot)]
    hi = boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]

    binary = all(a[c] in (0.0, 1.0) and b[c] in (0.0, 1.0) for c in shared)
    if binary:
        x01 = sum(1 for c in shared if a[c] == 0.0 and b[c] == 1.0)
        x10 = sum(1 for c in shared if a[c] == 1.0 and b[c] == 0.0)
        p = _mcnemar_exact(x01, x10)
        sig = p < alpha
    else:
        p = None
        sig = not (lo <= 0.0 <= hi)

    return Comparison(delta, lo, hi, p, sig, n,
                      len(a) - n, len(b) - n)


def cases_needed_for_se(p: float, target_se: float) -> int:
    """How many independent cases are needed for a binomial SE target."""
    p = min(max(p, 0.01), 0.99)
    return max(1, int(p * (1 - p) / target_se**2 + 0.999))
