import pytest

from config.assumptions import SCENARIO_WEIGHTS
from evidence.catalog import BANDS, EVIDENCE_SOURCES, INSIGHTS, SCENARIOS
from evidence.confidence import band_for, evidence_report, insight_confidence, sample_factor


def test_catalog_is_consistent():
    assert sum(v["weight"] for v in EVIDENCE_SOURCES.values()) == 100
    for ins in INSIGHTS.values():
        assert set(ins["requires"]) <= set(EVIDENCE_SOURCES)
    for sc in SCENARIOS.values():
        assert set(sc["sources"]) <= set(EVIDENCE_SOURCES)
    assert abs(sum(SCENARIO_WEIGHTS.values()) - 1.0) < 1e-9
    assert set(SCENARIO_WEIGHTS) == set(SCENARIOS)


def test_hand_computed_confidence():
    # Business ROI needs source_control (20) + llm_platform (15) + business_kpi (10) = 45.
    # Present: 20 + 15 = 35 -> coverage 35/45. n=90 -> sample factor 90/100 = 0.9. 100 * 7/9 * 0.9 = 70.
    r = insight_confidence("engineering_roi", {"source_control", "llm_platform"}, 90)
    assert r["confidence"] == 70
    assert r["evidence_missing"] == ["business_kpi"]
    assert r["basis"] == "partly estimated"
    assert r["band"] == "Partial evidence, some inferred metrics"


def test_single_source_never_reaches_the_strong_band():
    r = insight_confidence("engineering_outcome", {"source_control"}, 1_000_000)
    assert r["confidence"] == 94 and r["basis"] == "measured"


def test_multiple_systems_can_reach_the_strong_band():
    r = insight_confidence("engineering_roi", {"source_control", "llm_platform", "business_kpi"}, 5000)
    assert r["confidence"] >= 95 and r["evidence_missing"] == []


def test_adding_evidence_or_data_never_lowers_confidence():
    order = list(EVIDENCE_SOURCES)
    for insight in INSIGHTS:
        prev = -1
        for k in range(len(order) + 1):
            c = insight_confidence(insight, set(order[:k]), 50)["confidence"]
            assert c >= prev
            prev = c
    assert sample_factor(5) < sample_factor(50) < sample_factor(5000) < 1.0
    assert sample_factor(0) == 0.0


def test_no_evidence_means_zero():
    assert insight_confidence("engineering_roi", set(), 1000)["confidence"] == 0


def test_band_edges():
    names = {95: "Strong", 94: "Good", 80: "Good", 79: "Partial", 60: "Partial",
             59: "Limited", 40: "Limited", 39: "Insufficient", 0: "Insufficient"}
    for conf, prefix in names.items():
        assert band_for(conf).startswith(prefix)
    assert [b[0] for b in BANDS] == sorted((b[0] for b in BANDS), reverse=True)


def test_unknown_names_are_rejected():
    with pytest.raises(KeyError):
        insight_confidence("made_up", {"source_control"}, 10)
    with pytest.raises(KeyError):
        insight_confidence("engineering_roi", {"made_up"}, 10)


def test_report_lists_next_steps_biggest_first():
    rep = evidence_report({"source_control"}, 2000)
    weights = [s["weight"] for s in rep["next_steps"]]
    assert weights == sorted(weights, reverse=True)
    assert all(s["how_to_add"] and s["would_raise_confidence_of"] for s in rep["next_steps"])
    assert rep["sources_present"] == ["source_control"] and "ci_cd" in rep["sources_missing"]


def test_scenarios_order_matches_common_sense():
    def roi(name):
        return insight_confidence("engineering_roi", SCENARIOS[name]["sources"], 100)["confidence"]
    assert roi("full_telemetry") > roi("no_business_kpi") > roi("no_ai_agents")
