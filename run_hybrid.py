"""Hybrid ROI run: synthetic enterprise agents + simulated traces (+ optional real AIDev data).

  python run_hybrid.py                       # synthetic only
  python run_hybrid.py --seed 7 --traces 20  # different, still reproducible
  python run_hybrid.py --aidev-pr data/aidev/pull_request.parquet [--aidev-commits data/aidev/pr_commits.parquet]

Outputs (default folder output/hybrid):
  agent_roi_summary.csv   one row per synthetic agent (ROI + top problem + responsible team +
                          evidence scenario and confidence levels)
  team_action_summary.csv which team owns how many problems, and which agents suffer most
  real_agents_summary.csv one row per real AIDev agent (only with --aidev-pr); columns starting
                          with 'assumed_' are assumptions, all others come from real data
  evidence_report.json    (only with --aidev-pr) confidence per insight for the real data, and
                          which evidence to connect next to raise it
  traces/*.json           per-trace records for the dashboard
(run_judge.py adds judge_results.csv and judge_agreement.json to the same folder)
All money assumptions live in config/assumptions.py.
"""
import argparse
import csv
import json
import os
import random
import statistics

from agent_generator.metadata_generator import AgentGenerator
from agent_generator.trace_generator import generate_traces
from config.assumptions import ROI_ASSUMPTIONS, SCENARIO_WEIGHTS, SCORING_CONFIG, RCA_CONFIG
from evidence.catalog import EVIDENCE_SOURCES, SCENARIOS
from evidence.confidence import evidence_report, insight_confidence
from pipeline.runner import process_traces
from recommendation.team_summary import top_problem, team_workload
from roi_engine.aggregate import aggregate_roi, wilson_interval


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def run_synthetic(out_dir, traces_per_agent, seed):
    random.seed(seed)  # AgentGenerator uses the global RNG
    agents = AgentGenerator().generate()
    rows = []
    records_by_agent, names = {}, {}
    trace_dir = os.path.join(out_dir, "traces")
    scenario_rng = random.Random(seed * 7919)  # separate stream: scenarios never change the other data

    for idx, agent in enumerate(agents):
        traces = generate_traces(
            traces_per_agent, maturity=agent.maturity, seed=seed * 10_000 + idx, id_prefix=agent.agent_id
        )
        # Tasks per year = the annual workload the agent is meant to cover.
        hours_per_task = ROI_ASSUMPTIONS["hours_saved_per_success"]
        per_agent = dict(ROI_ASSUMPTIONS)
        per_agent.update(
            implementation_cost=float(agent.implementation_cost),
            annual_operating_cost=float(agent.annual_operating_cost),
            executions_per_year=agent.estimated_hours_saved / hours_per_task,
        )
        agg = aggregate_roi(traces, per_agent)
        agg.pop("assumptions_used")
        records = process_traces(traces, assumptions=per_agent, scoring_config=SCORING_CONFIG,
                                 write_path=trace_dir, rca_config=RCA_CONFIG)
        records_by_agent[agent.agent_id] = records
        names[agent.agent_id] = agent.agent_name

        # Which evidence does this agent's team have connected? (simulated situation)
        scenario = scenario_rng.choices(list(SCENARIO_WEIGHTS), weights=list(SCENARIO_WEIGHTS.values()))[0]
        present = SCENARIOS[scenario]["sources"]
        conf = {k: insight_confidence(k, present, traces_per_agent)
                for k in ("engineering_outcome", "ai_cost", "engineering_roi", "root_cause")}
        evidence = {
            "scenario": scenario,
            "confidence_outcome": conf["engineering_outcome"]["confidence"],
            "confidence_ai_cost": conf["ai_cost"]["confidence"],
            "confidence_roi": conf["engineering_roi"]["confidence"],
            "confidence_root_cause": conf["root_cause"]["confidence"],
            "evidence_missing": "; ".join(s for s in EVIDENCE_SOURCES if s not in present),
        }
        rows.append({"agent_id": agent.agent_id, "agent_name": agent.agent_name,
                     "domain": agent.business_domain, "maturity": agent.maturity,
                     **top_problem(records), **evidence, **agg})

    _write_csv(os.path.join(out_dir, "agent_roi_summary.csv"), rows)
    teams = team_workload(records_by_agent, names)
    _write_csv(os.path.join(out_dir, "team_action_summary.csv"), teams)
    return rows, teams


def run_real(out_dir, pr_path, commits_path, sample_per_agent):
    """Real AIDev results. Column names say what is REAL and what is ASSUMED."""
    from ingest.adapters.aidev_adapter import load_aidev_traces
    by_agent = load_aidev_traces(pr_path, commits_path=commits_path, sample_per_agent=sample_per_agent)
    rows = []
    present = {"source_control"}  # AIDev contains GitHub pull requests (and commits) only
    for name, traces in sorted(by_agent.items()):
        agg = aggregate_roi(traces, ROI_ASSUMPTIONS)
        n = len(traces)
        wins = sum(1 for t in traces if t.resolved)
        lo, hi = wilson_interval(wins, n)
        rows.append({
            "agent": name,
            "prs_used": n,
            "accepted_rate": round(wins / n, 4),                      # REAL
            "accepted_rate_ci_low": round(lo, 4),                     # REAL (95% range)
            "accepted_rate_ci_high": round(hi, 4),                    # REAL (95% range)
            "median_hours_to_decision": round(                        # REAL (includes human review wait)
                statistics.median(t.latency_seconds for t in traces) / 3600.0, 2),
            "avg_retries": agg["avg_retries"] if commits_path else None,  # REAL (needs commits file)
            "assumed_avg_tokens": agg["avg_tokens"],                  # ASSUMED
            "assumed_cost_per_task_usd": agg["cost_per_task_usd"],    # ASSUMED
            "assumed_cost_per_accepted_task_usd": agg["cost_per_accepted_task_usd"],  # ASSUMED
            "confidence_outcome": insight_confidence("engineering_outcome", present, n)["confidence"],
            "confidence_ai_cost": insight_confidence("ai_cost", present, n)["confidence"],
            "confidence_roi": insight_confidence("engineering_roi", present, n)["confidence"],
        })
    _write_csv(os.path.join(out_dir, "real_agents_summary.csv"), rows)
    total = sum(r["prs_used"] for r in rows)
    report = {"data": "real AIDev pull requests", "report": evidence_report(present, total)}
    with open(os.path.join(out_dir, "evidence_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--traces", type=int, default=20, help="simulated traces per agent")
    ap.add_argument("--out", default=os.path.join("output", "hybrid"))
    ap.add_argument("--aidev-pr", help="AIDev pull-request table (.csv or .parquet)")
    ap.add_argument("--aidev-commits", help="optional AIDev commits table")
    ap.add_argument("--aidev-sample", type=int, default=2000,
                    help="max PRs per agent to use from AIDev (keeps the run fast)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rows, teams = run_synthetic(args.out, args.traces, args.seed)

    ranked = sorted(rows, key=lambda r: (r["roi_percent"] is None, -(r["roi_percent"] or 0)))
    positive = sum(1 for r in rows if (r["roi_percent"] or 0) > 0)
    print(f"\nSimulated {len(rows)} agents x {args.traces} traces (seed={args.seed}). "
          f"Positive ROI: {positive}/{len(rows)}")
    print("\nTop 5 by ROI%:")
    for r in ranked[:5]:
        print(f"  {r['agent_id']:8} {r['agent_name'][:34]:34} success={r['success_rate']:.0%}  ROI={r['roi_percent']}%")
    print("Bottom 5 by ROI%:")
    for r in ranked[-5:]:
        print(f"  {r['agent_id']:8} {r['agent_name'][:34]:34} success={r['success_rate']:.0%}  ROI={r['roi_percent']}%")

    by_scenario = {}
    for r in rows:
        by_scenario.setdefault(r["scenario"], []).append(r["confidence_roi"])
    print("\nConfidence in ROI by evidence situation (simulated):")
    for sc, vals in sorted(by_scenario.items(), key=lambda kv: -sum(kv[1]) / len(kv[1])):
        print(f"  {sc:22} {len(vals):3} agents   average confidence {sum(vals) / len(vals):.0f}%")

    print("\nWhich team needs to act (share of all problem runs):")
    for tm in teams:
        print(f"  {tm['team']:22} {tm['share_of_all_problems']:.0%}   {tm['main_causes']}")

    if args.aidev_pr:
        real = run_real(args.out, args.aidev_pr, args.aidev_commits, args.aidev_sample)
        print("\nReal AIDev agents (tokens assumed, see config/assumptions.py):")
        for r in real:
            print(f"  {r['agent']:14} PRs={r['prs_used']:6}  accepted={r['accepted_rate']:.0%} "
                  f"(95% range {r['accepted_rate_ci_low']:.0%}-{r['accepted_rate_ci_high']:.0%})  "
                  f"cost/accepted task=${r['assumed_cost_per_accepted_task_usd']}  "
                  f"confidence: outcome {r['confidence_outcome']}%, ROI {r['confidence_roi']}%")

    print(f"\nWrote results to {os.path.abspath(args.out)}")
    print("Dashboard: streamlit run dashboard/app.py  -> set folder to " + os.path.join(args.out, "traces"))


if __name__ == "__main__":
    main()
