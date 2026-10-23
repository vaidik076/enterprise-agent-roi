"""How good is the judge? Compare its verdicts with what human maintainers actually decided.

For real pull requests we know the human decision (merged or not). This was never shown
to the judge, so agreement is a fair check. We also report a naive baseline, because
accuracy alone is misleading when most pull requests are accepted.
"""
from typing import Any, Dict, List, Optional


def _mean(xs: List[float]) -> Optional[float]:
    return round(sum(xs) / len(xs), 2) if xs else None


def _auc(pos: List[float], neg: List[float]) -> Optional[float]:
    """Chance that a random accepted PR gets a higher judge score than a random rejected one."""
    if not pos or not neg:
        return None
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return round(wins / (len(pos) * len(neg)), 3)


def agreement_report(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """rows: dicts with agent, verdict, overall_score and human_accepted (bool)."""
    n = len(rows)
    if n == 0:
        return {"n": 0}

    tp = sum(1 for r in rows if r["verdict"] == "accept" and r["human_accepted"])
    fp = sum(1 for r in rows if r["verdict"] == "accept" and not r["human_accepted"])
    fn = sum(1 for r in rows if r["verdict"] != "accept" and r["human_accepted"])
    tn = n - tp - fp - fn
    human_rate = sum(1 for r in rows if r["human_accepted"]) / n

    pos = [r["overall_score"] for r in rows if r["human_accepted"]]
    neg = [r["overall_score"] for r in rows if not r["human_accepted"]]

    per_agent = []
    for agent in sorted({r["agent"] for r in rows}):
        sub = [r for r in rows if r["agent"] == agent]
        per_agent.append({
            "agent": agent, "n": len(sub),
            "mean_judge_score": _mean([r["overall_score"] for r in sub]),
            "judge_accept_rate": round(sum(r["verdict"] == "accept" for r in sub) / len(sub), 3),
            "human_accept_rate": round(sum(r["human_accepted"] for r in sub) / len(sub), 3)})

    return {
        "n": n,
        "accuracy": round((tp + tn) / n, 3),
        "baseline_accuracy_always_majority": round(max(human_rate, 1 - human_rate), 3),
        "precision_accept": round(tp / (tp + fp), 3) if tp + fp else None,
        "recall_accept": round(tp / (tp + fn), 3) if tp + fn else None,
        "confusion": {"true_accept": tp, "false_accept": fp, "false_reject": fn, "true_reject": tn},
        "mean_score_when_human_accepted": _mean(pos),
        "mean_score_when_human_rejected": _mean(neg),
        "auc": _auc(pos, neg),
        "per_agent": per_agent,
    }
