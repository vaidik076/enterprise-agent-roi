"""Synthetic trace generator with realistic, seeded behaviour.

Each call draws ONE success rate for the agent (from its maturity profile) and
then produces `n` traces around it, so agents differ from each other the way
real agents do. Results are fully reproducible via `seed`.
"""
import math
import random
from typing import List, Optional

from config.assumptions import (
    FAILURE_MODE_WEIGHTS,
    RUNAWAY_TOKEN_MULTIPLIER,
    SLOW_LATENCY_MULTIPLIER,
    UNSTABLE_MIN_RETRIES,
    SYNTHETIC_TRACE_PROFILES,
    TOKEN_LOG_SIGMA,
    LATENCY_LOG_SIGMA,
    MAX_RETRIES,
)
from models.trace import Trace


def _retries(rng: random.Random, mean: float) -> int:
    """Geometric-style retry count with the given mean, capped."""
    q = mean / (1.0 + mean)
    count = 0
    while count < MAX_RETRIES and rng.random() < q:
        count += 1
    return count


def _lognormal(rng: random.Random, median: float, sigma: float) -> float:
    return median * math.exp(rng.gauss(0.0, sigma))


def generate_traces(
    n: int,
    maturity: str = "Beta",
    seed: Optional[int] = None,
    id_prefix: str = "syn",
) -> List[Trace]:
    if maturity not in SYNTHETIC_TRACE_PROFILES:
        raise ValueError(
            f"Unknown maturity '{maturity}'. Choose from {sorted(SYNTHETIC_TRACE_PROFILES)}"
        )
    prof = SYNTHETIC_TRACE_PROFILES[maturity]
    rng = random.Random(seed)

    agent_success_rate = rng.uniform(*prof["success_rate"])
    traces: List[Trace] = []

    for i in range(1, n + 1):
        resolved = rng.random() < agent_success_rate
        retries = _retries(
            rng, prof["mean_retries_success"] if resolved else prof["mean_retries_failure"]
        )

        # A failed run fails in one specific way (see FAILURE_MODE_WEIGHTS in config).
        mode = None
        if not resolved:
            mode = rng.choices(list(FAILURE_MODE_WEIGHTS), weights=list(FAILURE_MODE_WEIGHTS.values()))[0]
            if mode == "unstable":
                retries = max(retries, UNSTABLE_MIN_RETRIES)
            elif mode in ("runaway_cost", "slow", "needs_human"):
                retries = min(retries, 2)  # keep this failure's own fingerprint clear

        # Each retry re-reads context and re-runs tools: more tokens and time.
        growth = 1.0 + 0.4 * retries
        tokens = int(_lognormal(rng, prof["median_tokens"], TOKEN_LOG_SIGMA) * growth)
        latency = round(
            _lognormal(rng, prof["median_latency_seconds"], LATENCY_LOG_SIGMA) * growth, 1
        )
        if mode == "runaway_cost":
            tokens = int(tokens * RUNAWAY_TOKEN_MULTIPLIER)
        if mode == "slow":
            latency = round(latency * SLOW_LATENCY_MULTIPLIER, 1)

        human = rng.random() < (prof["human_on_success"] if resolved else prof["human_on_failure"])
        if mode == "needs_human":
            human = True

        task_id = f"{id_prefix}-t{i:03d}"
        runs_tests = resolved or mode == "test_loop"
        tool_calls = [{"name": "edit_file"}] * (1 + retries)
        if runs_tests:
            tool_calls += [{"name": "pytest"}] * (1 + retries)

        traces.append(
            Trace(
                task_id=task_id,
                resolved=resolved,
                retries=retries,
                token_usage=tokens,
                latency_seconds=latency,
                human_intervention=human,
                tool_calls=tool_calls,
                raw_evidence_refs=[f"{task_id}:synthetic"],
            )
        )
    return traces
