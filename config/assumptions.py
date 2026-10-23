"""Single source of truth for every ROI / simulation assumption.

IMPORTANT: none of these numbers are measured facts about a specific company.
They are editable assumptions. Change them here and re-run `python run_hybrid.py`.

Where a number is loosely anchored to public evidence, the comment says so.
Where it is a plain guess, the comment says "assumption".
"""

# ---------------------------------------------------------------------------
# Money assumptions (used by roi_engine.trace_calculator / roi_engine.aggregate)
# ---------------------------------------------------------------------------
ROI_ASSUMPTIONS = {
    # Blended USD per 1,000 tokens. Assumption - check your model provider's pricing page.
    "token_price_per_1k": 0.01,
    # Fully-burdened developer cost in USD/hour. Assumption.
    "dev_hourly_rate": 50.0,
    # Developer hours saved when the agent's output is accepted. Assumption.
    "hours_saved_per_success": 1.0,
    # Human time spent reviewing every agent output (hours). Assumption.
    "review_hours_per_task": 0.15,
    # Extra human time to finish/redo a task the agent failed (hours). Assumption.
    "rework_hours_per_failure": 0.5,
    # Fallbacks; the hybrid runner overrides these per agent.
    "executions_per_year": 1000,
    "implementation_cost": 20000.0,
    "annual_operating_cost": 5000.0,
    "compute_hourly_cost": 0.0,
}

# ---------------------------------------------------------------------------
# Synthetic trace behaviour, by agent maturity
# ---------------------------------------------------------------------------
# success_rate ranges are loosely anchored to public SWE-bench-style resolution
# rates (roughly 35% for early agents up to ~75-80% for recent ones). They are
# NOT a claim about any particular product. Everything else is an assumption.
SYNTHETIC_TRACE_PROFILES = {
    "Prototype": {
        "success_rate": (0.35, 0.50),
        "median_tokens": 55_000,
        "median_latency_seconds": 480.0,
        "mean_retries_success": 0.8,
        "mean_retries_failure": 3.0,
        "human_on_success": 0.25,
        "human_on_failure": 0.80,
    },
    "Beta": {
        "success_rate": (0.50, 0.65),
        "median_tokens": 45_000,
        "median_latency_seconds": 360.0,
        "mean_retries_success": 0.5,
        "mean_retries_failure": 2.5,
        "human_on_success": 0.15,
        "human_on_failure": 0.70,
    },
    "Production": {
        "success_rate": (0.65, 0.80),
        "median_tokens": 35_000,
        "median_latency_seconds": 240.0,
        "mean_retries_success": 0.3,
        "mean_retries_failure": 2.0,
        "human_on_success": 0.08,
        "human_on_failure": 0.60,
    },
}
# How failed runs fail (weights sum to 1). Assumption: real failure mixes differ per company.
# Each mode leaves a different "fingerprint" that the RCA rules turn into a root cause,
# and the ownership map turns into a responsible team:
#   test_loop    -> tests keep failing            -> QA Engineering
#   unstable     -> many retries                  -> AI Engineering
#   runaway_cost -> huge token usage              -> FinOps
#   slow         -> very high latency             -> Platform Engineering
#   needs_human  -> a person had to step in       -> Dev Team
FAILURE_MODE_WEIGHTS = {
    "test_loop": 0.35,
    "unstable": 0.20,
    "runaway_cost": 0.15,
    "slow": 0.15,
    "needs_human": 0.15,
}
RUNAWAY_TOKEN_MULTIPLIER = 3.5
SLOW_LATENCY_MULTIPLIER = 4.0
UNSTABLE_MIN_RETRIES = 4

TOKEN_LOG_SIGMA = 0.5      # spread of token usage between tasks (assumption)
LATENCY_LOG_SIGMA = 0.5    # spread of latency between tasks (assumption)
MAX_RETRIES = 8

# ---------------------------------------------------------------------------
# Thresholds re-tuned for realistic agent runs (demo defaults assume ~2k tokens)
# ---------------------------------------------------------------------------
SCORING_CONFIG = {
    "norm": {
        "token_penalty_per_unit": 1.0,    # points lost per 1k tokens
        "latency_penalty_per_unit": 3.0,  # points lost per minute
    }
}

RCA_CONFIG = {
    "thresholds": {
        "excessive_retries": 3,
        "high_token_usage": 100_000,
        "high_latency_seconds": 900.0,
        "low_overall_score": 50.0,
    }
}

# ---------------------------------------------------------------------------
# Real data (AIDev) - tokens are NOT in that dataset, so they are assumed.
# ---------------------------------------------------------------------------
AIDEV_ASSUMED_MEDIAN_TOKENS = 40_000

# ---------------------------------------------------------------------------
# Simulated evidence situations (see evidence/catalog.py SCENARIOS)
# Which evidence each simulated agent's team has connected. Assumption: real mixes differ.
# ---------------------------------------------------------------------------
SCENARIO_WEIGHTS = {
    "full_telemetry": 0.10,
    "no_business_kpi": 0.30,
    "no_test_results": 0.20,
    "no_requirements_docs": 0.15,
    "coding_agent_only": 0.15,
    "no_ai_agents": 0.10,
}
