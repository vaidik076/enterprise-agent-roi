import collections

import pytest

from agent_generator.metadata_generator import AgentGenerator
from agent_generator.trace_generator import generate_traces
from config.assumptions import SYNTHETIC_TRACE_PROFILES


def test_same_seed_is_reproducible():
    a = [t.model_dump() for t in generate_traces(25, "Beta", seed=1)]
    b = [t.model_dump() for t in generate_traces(25, "Beta", seed=1)]
    assert a == b


def test_different_seed_differs():
    a = [t.model_dump() for t in generate_traces(25, "Beta", seed=1)]
    b = [t.model_dump() for t in generate_traces(25, "Beta", seed=2)]
    assert a != b


def test_values_are_sane():
    for t in generate_traces(200, "Production", seed=3):
        assert t.token_usage > 0 and t.latency_seconds > 0
        assert 0 <= t.retries <= 8


def test_maturity_orders_success_rate_on_average():
    def avg(maturity):
        rates = []
        for s in range(40):
            tr = generate_traces(50, maturity, seed=s)
            rates.append(sum(t.resolved for t in tr) / len(tr))
        return sum(rates) / len(rates)

    assert avg("Prototype") < avg("Beta") < avg("Production")
    lo, hi = SYNTHETIC_TRACE_PROFILES["Prototype"]["success_rate"]
    assert lo - 0.05 <= avg("Prototype") <= hi + 0.05


def test_unknown_maturity_raises():
    with pytest.raises(ValueError):
        generate_traces(1, "Nonsense")


def test_agent_ids_are_unique():
    agents = AgentGenerator().generate()
    counts = collections.Counter(a.agent_id for a in agents)
    assert all(v == 1 for v in counts.values())
