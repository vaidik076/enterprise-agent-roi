import pytest

from models.trace import Trace
from roi_engine.aggregate import aggregate_roi


def _t(i, resolved, tokens=10_000, retries=0, human=False):
    return Trace(task_id=str(i), resolved=resolved, retries=retries, token_usage=tokens,
                 latency_seconds=60.0, human_intervention=human)


A = {"token_price_per_1k": 0.01, "dev_hourly_rate": 50.0, "hours_saved_per_success": 1.0,
     "review_hours_per_task": 0.0, "rework_hours_per_failure": 0.0,
     "executions_per_year": 100, "implementation_cost": 1000.0, "annual_operating_cost": 0.0}


def test_hand_computed_example():
    # 2 of 4 succeed. value = 2*1h*$50 = $100. cost = 4*10k tokens*$0.01/1k = $0.40.
    traces = [_t(1, True), _t(2, True), _t(3, False), _t(4, False)]
    r = aggregate_roi(traces, A)
    assert r["success_rate"] == 0.5
    assert r["cost_per_task_usd"] == pytest.approx(0.10)
    assert r["cost_per_accepted_task_usd"] == pytest.approx(0.20)
    assert r["net_per_task_usd"] == pytest.approx((100 - 0.4) / 4)
    assert r["annual_net_benefit_usd"] == pytest.approx(24.9 * 100)
    assert r["roi_percent"] == pytest.approx(249.0)


def test_review_and_rework_reduce_roi():
    traces = [_t(1, True), _t(2, False)]
    base = aggregate_roi(traces, A)
    harsher = aggregate_roi(traces, {**A, "review_hours_per_task": 0.5, "rework_hours_per_failure": 1.0})
    assert harsher["roi_percent"] < base["roi_percent"]


def test_all_failures_has_no_accepted_cost_and_negative_roi():
    r = aggregate_roi([_t(1, False), _t(2, False)], A)
    assert r["cost_per_accepted_task_usd"] is None
    assert r["roi_percent"] < 0 and r["payback_months"] is None


def test_empty_raises():
    with pytest.raises(ValueError):
        aggregate_roi([], A)


def test_wilson_interval_behaviour():
    from roi_engine.aggregate import wilson_interval
    lo, hi = wilson_interval(80, 100)
    assert 0.70 < lo < 0.80 < hi < 0.88
    lo2, hi2 = wilson_interval(1600, 2000)           # same 80%, 20x more data
    assert (hi2 - lo2) < (hi - lo) / 3               # much tighter range
    assert wilson_interval(0, 0) == (0.0, 0.0)
    assert wilson_interval(10, 10)[1] <= 1.0
