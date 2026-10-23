"""Aggregate ROI across many traces for one agent.

The per-trace calculator annualizes a single run, which is misleading when a
single lucky/unlucky run is multiplied by thousands. This module instead
measures the agent over many traces and reports unit economics, including
"cost per accepted task" (cost of all attempts divided by accepted outcomes).
"""
import math
from typing import Any, Dict, List, Optional, Tuple

from models.trace import Trace
from roi_engine.trace_calculator import DEFAULT_ASSUMPTIONS


def aggregate_roi(traces: List[Trace], assumptions: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not traces:
        raise ValueError("aggregate_roi needs at least one trace")

    cfg = dict(DEFAULT_ASSUMPTIONS)
    cfg.setdefault("review_hours_per_task", 0.0)
    cfg.setdefault("rework_hours_per_failure", 0.0)
    if assumptions:
        cfg.update(assumptions)

    n = len(traces)
    successes = sum(1 for t in traces if t.resolved)
    failures = n - successes
    success_rate = successes / n

    rate = float(cfg["dev_hourly_rate"])
    token_cost = sum(t.token_usage for t in traces) / 1000.0 * float(cfg["token_price_per_1k"])
    compute_cost = sum(t.latency_seconds for t in traces) / 3600.0 * float(cfg.get("compute_hourly_cost", 0.0))
    review_cost = n * float(cfg.get("review_hours_per_task", 0.0)) * rate
    rework_cost = failures * float(cfg.get("rework_hours_per_failure", 0.0)) * rate
    value = successes * float(cfg["hours_saved_per_success"]) * rate

    total_cost = token_cost + compute_cost + review_cost + rework_cost
    net_per_task = (value - total_cost) / n

    executions = float(cfg["executions_per_year"])
    operating = float(cfg["annual_operating_cost"])
    implementation = float(cfg["implementation_cost"])
    annual_net = net_per_task * executions - operating

    roi_percent = (annual_net / implementation * 100.0) if implementation > 0 else None
    payback_months = (implementation / annual_net * 12.0) if annual_net > 0 and implementation > 0 else None

    return {
        "n_tasks": n,
        "success_rate": round(success_rate, 4),
        "avg_retries": round(sum(t.retries for t in traces) / n, 3),
        "human_intervention_rate": round(sum(1 for t in traces if t.human_intervention) / n, 4),
        "avg_tokens": round(sum(t.token_usage for t in traces) / n, 1),
        "avg_latency_seconds": round(sum(t.latency_seconds for t in traces) / n, 1),
        "cost_per_task_usd": round(total_cost / n, 4),
        "cost_per_accepted_task_usd": round(total_cost / successes, 4) if successes else None,
        "value_per_task_usd": round(value / n, 4),
        "net_per_task_usd": round(net_per_task, 4),
        "annual_net_benefit_usd": round(annual_net, 2),
        "roi_percent": round(roi_percent, 2) if roi_percent is not None else None,
        "payback_months": round(payback_months, 2) if payback_months is not None else None,
        "assumptions_used": cfg,
    }


def wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% confidence range for a success rate (Wilson score interval).

    Tells you how much to trust a rate: 80% from 20 samples is much less certain
    than 80% from 2,000 samples.
    """
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
