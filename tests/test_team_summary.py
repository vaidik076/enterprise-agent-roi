from agent_generator.trace_generator import generate_traces
from config.assumptions import RCA_CONFIG, ROI_ASSUMPTIONS, SCORING_CONFIG
from pipeline.runner import process_traces
from recommendation.team_summary import team_workload, top_problem


def _records(n=600, maturity="Prototype", seed=5):
    traces = generate_traces(n, maturity, seed=seed, id_prefix="A-1")
    return process_traces(traces, assumptions=ROI_ASSUMPTIONS, scoring_config=SCORING_CONFIG, rca_config=RCA_CONFIG)


def test_failures_are_spread_across_causes_and_teams():
    recs = _records()
    causes = {r["rca"]["root_cause"] for r in recs} - {"success", "success-with-warnings"}
    teams = {r["owner"]["owner"] for r in recs} - {"N/A"}
    assert len(causes) >= 4 and len(teams) >= 4
    qa_share = sum(r["owner"]["owner"] == "QA Engineering" for r in recs) / max(
        1, sum(r["owner"]["owner"] != "N/A" for r in recs))
    assert qa_share < 0.6  # not everything is blamed on QA any more


def test_top_problem_names_a_team():
    tp = top_problem(_records())
    assert tp["top_problem"] != "none" and tp["responsible_team"] not in ("none", "N/A")
    assert 0 < tp["problem_share"] <= 1


def test_all_success_means_nothing_to_fix():
    fake = [{"rca": {"root_cause": "success"}, "owner": {"owner": "N/A"}}] * 3
    assert top_problem(fake)["top_problem"] == "none"


def test_team_workload_shares_add_up_and_name_agents():
    recs = _records(300)
    rows = team_workload({"A-1": recs}, {"A-1": "Invoice Agent"})
    assert abs(sum(r["share_of_all_problems"] for r in rows) - 1.0) < 0.01
    assert "Invoice Agent" in rows[0]["most_affected_agents"]
