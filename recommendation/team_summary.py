"""Which team needs to act? Turns per-trace RCA + owner records into team-level summaries."""
from collections import Counter
from typing import Any, Dict, List

# Root causes that are not problems to fix.
NOT_A_PROBLEM = {"success", "success-with-warnings"}


def _problem_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in records if r["rca"]["root_cause"] not in NOT_A_PROBLEM]


def top_problem(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Most common problem for ONE agent, and the team responsible for it."""
    problems = _problem_records(records)
    if not problems:
        return {"top_problem": "none", "responsible_team": "none", "problem_share": 0.0}
    counts = Counter(r["rca"]["root_cause"] for r in problems)
    cause, n = counts.most_common(1)[0]
    team = next(r["owner"]["owner"] for r in problems if r["rca"]["root_cause"] == cause)
    return {"top_problem": cause, "responsible_team": team, "problem_share": round(n / len(records), 3)}


def team_workload(records_by_agent: Dict[str, List[Dict[str, Any]]], names: Dict[str, str]) -> List[Dict[str, Any]]:
    """One row per team: how many problem runs it owns, why, and which agents suffer most."""
    per_team_total: Counter = Counter()
    per_team_causes: Dict[str, Counter] = {}
    per_team_agents: Dict[str, Counter] = {}
    grand_total = 0

    for agent_id, records in records_by_agent.items():
        for r in _problem_records(records):
            team = r["owner"]["owner"]
            per_team_total[team] += 1
            per_team_causes.setdefault(team, Counter())[r["rca"]["root_cause"]] += 1
            per_team_agents.setdefault(team, Counter())[agent_id] += 1
            grand_total += 1

    rows = []
    for team, n in per_team_total.most_common():
        rows.append({
            "team": team,
            "problem_runs": n,
            "share_of_all_problems": round(n / grand_total, 3) if grand_total else 0.0,
            "main_causes": "; ".join(f"{c} ({k})" for c, k in per_team_causes[team].most_common(3)),
            "most_affected_agents": "; ".join(
                f"{names.get(a, a)} ({k})" for a, k in per_team_agents[team].most_common(3)
            ),
        })
    return rows
