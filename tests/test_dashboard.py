import json
import os

import pandas as pd
from streamlit.testing.v1 import AppTest

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dashboard", "app.py"))


def _make_results(tmp_path):
    pd.DataFrame({
        "agent": ["Devin", "OpenAI_Codex", "Google_Jules"], "prs_used": [2000, 2000, 412],
        "accepted_rate": [0.57, 0.86, 0.69], "accepted_rate_ci_low": [0.55, 0.85, 0.64],
        "accepted_rate_ci_high": [0.59, 0.88, 0.74], "median_hours_to_decision": [3.0, 1.0, 5.0],
        "avg_retries": [1.2, 0.8, 1.0], "assumed_avg_tokens": [40000] * 3,
        "assumed_cost_per_task_usd": [10.0, 5.0, 8.0], "assumed_cost_per_accepted_task_usd": [30.0, 13.0, 22.0],
    }).to_csv(tmp_path / "real_agents_summary.csv", index=False)
    pd.DataFrame({
        "agent_id": ["A-1", "B-1"], "agent_name": ["Agent A", "Agent B"], "domain": ["Finance", "HR"],
        "maturity": ["Beta", "Prototype"], "success_rate": [0.8, 0.3], "cost_per_accepted_task_usd": [20.0, 90.0],
        "roi_percent": [80.0, -60.0], "payback_months": [10.0, None],
        "top_problem": ["test_failure_loop", "excessive_retries"],
        "responsible_team": ["QA Engineering", "AI Engineering"],
    }).to_csv(tmp_path / "agent_roi_summary.csv", index=False)
    pd.DataFrame({
        "team": ["QA Engineering", "AI Engineering"], "problem_runs": [10, 6],
        "share_of_all_problems": [0.625, 0.375], "main_causes": ["test_failure_loop (10)", "excessive_retries (6)"],
        "most_affected_agents": ["Agent A (10)", "Agent B (6)"],
    }).to_csv(tmp_path / "team_action_summary.csv", index=False)


def test_dashboard_runs_with_all_results(tmp_path):
    _make_results(tmp_path)
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.sidebar.text_input[0].set_value(str(tmp_path)).run()
    assert not at.exception
    assert len(at.tabs) == 6
    assert len(at.metric) >= 3 + 3  # real-data cards + simulated cards


def test_dashboard_shows_help_when_results_missing(tmp_path):
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.sidebar.text_input[0].set_value(str(tmp_path / "nothing_here")).run()
    assert not at.exception
    assert any("run_hybrid.py" in w.value for w in at.warning) or any("run_hybrid.py" in i.value for i in at.info)


def test_dashboard_shows_evidence_and_judge_tabs(tmp_path):
    _make_results(tmp_path)
    (tmp_path / "evidence_report.json").write_text(json.dumps({"data": "real", "report": {
        "sources_present": ["source_control"], "sources_missing": ["ci_cd"], "sample_size": 100,
        "overall_confidence": 20, "next_steps": [{"source": "ci_cd", "label": "CI/CD pipelines", "weight": 15,
                                                   "how_to_add": "Connect CI", "would_raise_confidence_of": ["Root cause"]}],
        "insights": [
            {"insight": "engineering_outcome", "label": "Engineering outcome", "confidence": 90, "band": "Good evidence with minor gaps",
             "basis": "measured", "evidence_used": ["source_control"], "evidence_missing": []},
            {"insight": "ai_cost", "label": "AI cost", "confidence": 50, "band": "Limited evidence, recommendations only",
             "basis": "partly estimated", "evidence_used": ["source_control"], "evidence_missing": ["llm_platform"]},
            {"insight": "engineering_roi", "label": "Business ROI", "confidence": 40, "band": "Limited evidence, recommendations only",
             "basis": "estimated", "evidence_used": ["source_control"], "evidence_missing": ["llm_platform", "business_kpi"]}]}}))
    crit = json.dumps([{"name": "clarity", "score": 4, "rationale": "clear"}])
    pd.DataFrame([{"item_id": "pr-1", "judge_type": "pull_request", "agent": "Devin", "backend": "rule_based", "model": "",
                   "overall_score": 60, "verdict": "needs_work", "judge_confidence": 35, "summary": "s", "strengths": "",
                   "risks": "", "suggested_fix": "", "missing_evidence": "code diff", "human_decision": "accepted",
                   "error": "", "criteria_json": crit}]).to_csv(tmp_path / "judge_results.csv", index=False)
    (tmp_path / "judge_agreement.json").write_text(json.dumps({
        "n": 10, "accuracy": 0.6, "baseline_accuracy_always_majority": 0.5, "auc": 0.65, "precision_accept": 0.5,
        "recall_accept": 0.5, "confusion": {"true_accept": 3, "false_accept": 2, "false_reject": 2, "true_reject": 3},
        "mean_score_when_human_accepted": 55.0, "mean_score_when_human_rejected": 40.0, "caveat": "title only",
        "per_agent": [{"agent": "Devin", "n": 10, "mean_judge_score": 50.0, "judge_accept_rate": 0.5, "human_accept_rate": 0.5}]}))
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.sidebar.text_input[0].set_value(str(tmp_path)).run()
    assert not at.exception
    assert any("NOT from an LLM" in w.value for w in at.warning)          # honest about the rule-based reviewer
    assert any("Judge accuracy" == m.label for m in at.metric)
    assert any("Confidence in these results" in s.value for s in at.success)


def test_dashboard_warns_loudly_when_most_reviews_fell_back(tmp_path):
    crit = json.dumps([{"name": "clarity", "score": 4, "rationale": "clear"}])
    rows = [{"item_id": f"pr-{i}", "judge_type": "pull_request", "agent": "Devin",
             "backend": "rule_based_fallback" if i else "openai_compatible", "model": "m" if not i else "",
             "overall_score": 50, "verdict": "needs_work", "judge_confidence": 35, "summary": "s", "strengths": "",
             "risks": "", "suggested_fix": "", "missing_evidence": "", "human_decision": "accepted",
             "error": "Backend error: HTTP 400" if i else "", "criteria_json": crit} for i in range(4)]
    pd.DataFrame(rows).to_csv(tmp_path / "judge_results.csv", index=False)
    (tmp_path / "judge_agreement.json").write_text(json.dumps({"n": 0, "n_fallback": 3, "n_reviewed": 4}))
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.sidebar.text_input[0].set_value(str(tmp_path)).run()
    assert not at.exception
    assert any("did NOT come from the LLM" in e.value for e in at.error)
    assert any("no agreement result" in w.value for w in at.warning)
    assert not at.success      # no green "reviewed by an LLM" banner
