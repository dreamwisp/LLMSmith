import math

import pytest

from llmsmith.core import stats


def test_pass_at_k_bounds():
    assert stats.pass_at_k(10, 10, 3) == 1.0
    assert stats.pass_at_k(10, 0, 3) == 0.0
    assert 0.0 < stats.pass_at_k(10, 5, 3) < 1.0


def test_pass_at_k_requires_n_ge_k():
    with pytest.raises(ValueError):
        stats.pass_at_k(2, 1, 3)


def test_pass_hat_k_unbiased_vs_naive():
    # n=5, c=4, k=3: naive (4/5)^3 = 0.512; exact C(4,3)/C(5,3) = 4/10 = 0.4
    assert math.isclose(stats.pass_hat_k(5, 4, 3), 0.4)
    assert stats.pass_hat_k(5, 2, 3) == 0.0
    assert stats.pass_hat_k(5, 5, 5) == 1.0


def test_wilson_stays_in_bounds():
    lo, hi = stats.wilson_interval(0, 20)
    assert lo == 0.0 and 0 < hi < 0.3
    lo, hi = stats.wilson_interval(20, 20)
    assert hi == 1.0 and 0.7 < lo < 1.0


def test_suite_summary_case_level():
    # two cases with k=3 trials each — SE computed over 2 case means, not 6 trials
    summary = stats.suite_summary({"a": [1.0, 1.0, 0.0], "b": [0.0, 0.0, 0.0]})
    assert summary.n_cases == 2
    assert math.isclose(summary.mean, (2 / 3 + 0.0) / 2)


def test_suite_summary_binary_uses_wilson():
    summary = stats.suite_summary({f"c{i}": [1.0] for i in range(9)} | {"c9": [0.0]})
    assert summary.ci_method == "wilson"
    assert 0.0 <= summary.ci_lo <= summary.mean <= summary.ci_hi <= 1.0


def test_compare_runs_paired():
    a = {f"c{i}": 1.0 if i < 5 else 0.0 for i in range(10)}
    b = {f"c{i}": 1.0 if i < 8 else 0.0 for i in range(10)}
    cmp = stats.compare_runs(a, b, n_boot=2000)
    assert cmp.n_shared == 10
    assert math.isclose(cmp.delta, 0.3)
    assert cmp.p_value is not None


def test_compare_runs_identical_not_significant():
    a = {f"c{i}": float(i % 2) for i in range(20)}
    cmp = stats.compare_runs(a, dict(a), n_boot=1000)
    assert cmp.delta == 0.0
    assert not cmp.significant


def test_t_critical_matches_table():
    assert math.isclose(stats.t_critical(10), 2.228, abs_tol=1e-3)
    assert math.isclose(stats.t_critical(1000), 1.962, abs_tol=5e-3)
