"""Rule-based reviewer: a deterministic stand-in so the pipeline runs without an API key.

It is NOT an LLM. It applies simple text and number heuristics to the same rubric and
returns the same structure an LLM would. Results are labelled backend="rule_based".
"""
import re
from typing import Any, Dict, Optional

from config.assumptions import RCA_CONFIG

TEST_WORDS = re.compile(r"\b(test|tests|tested|testing|pytest|unittest|unit test|verified|ci passes|ci green)\b", re.I)
RISK_WORDS = re.compile(r"\b(risk|breaking|backward|backwards|migration|rollback|side effect|regression|deprecat)", re.I)
TRACE_WORDS = re.compile(r"(#\d+|\b(fixes|closes|resolves|refs?)\b|/issues/\d+|\b[A-Z]{2,10}-\d+\b)", re.I)
SPRAWL_WORDS = re.compile(r"\b(refactor(ed|ing)? (all|everything|entire)|rewrite|massive|many files|overhaul)\b", re.I)


def _c(name: str, score: int, why: str) -> Dict[str, Any]:
    return {"name": name, "score": max(1, min(5, score)), "rationale": why}


def review_pull_request(title: str, body: str, n_commits: Optional[int]) -> Dict[str, Any]:
    title, body = (title or "").strip(), (body or "").strip()
    text = f"{title}\n{body}"

    n = len(body)
    clarity = 1 if n < 20 else 2 if n < 80 else 3 if n < 200 else 4 if n < 600 else 5
    if len(title) < 10:
        clarity -= 1

    scope = 3
    if SPRAWL_WORDS.search(text):
        scope = 2
    elif n_commits is not None:
        scope = 4 if n_commits <= 5 else 3 if n_commits <= 20 else 2

    verification = 4 if TEST_WORDS.search(text) else 1
    risk = 4 if RISK_WORDS.search(text) else 2
    trace = 4 if TRACE_WORDS.search(text) else 1

    return {
        "criteria": [
            _c("clarity", clarity, f"Description is {n} characters long."),
            _c("scope", scope, "Estimated from wording and commit count."),
            _c("verification", verification, "Testing is mentioned." if verification > 1 else "No mention of testing."),
            _c("risk_awareness", risk, "Risks are mentioned." if risk > 2 else "No mention of risks."),
            _c("traceability", trace, "References an issue or ticket." if trace > 1 else "No issue or ticket reference."),
        ],
        "summary": "Heuristic review of the title and description only (not an LLM).",
        "strengths": [x for x, ok in [("Clear description", clarity >= 4), ("Mentions testing", verification > 1),
                                      ("Links an issue", trace > 1)] if ok],
        "risks": [x for x, bad in [("No testing mentioned", verification == 1),
                                   ("No issue reference", trace == 1),
                                   ("Very short description", n < 80)] if bad],
        "suggested_fix": "",
        "missing_evidence": [],
        "judge_confidence": 35,
    }


def review_run(resolved: bool, retries: int, tokens: int, latency_seconds: float, human: bool,
               tools: list, root_cause: str, recommendation: str) -> Dict[str, Any]:
    th = RCA_CONFIG["thresholds"]

    if resolved:
        reliability = 5 if retries == 0 else 4 if retries <= 2 else 3
    else:
        reliability = 2 if retries <= 2 else 1

    tok_score = 5 if tokens <= 40_000 else 4 if tokens <= 70_000 else 3 if tokens <= th["high_token_usage"] else \
        2 if tokens <= 1.5 * th["high_token_usage"] else 1
    lat_score = 5 if latency_seconds <= 300 else 4 if latency_seconds <= 600 else 3 if latency_seconds <= th["high_latency_seconds"] else \
        2 if latency_seconds <= 2 * th["high_latency_seconds"] else 1
    efficiency = min(tok_score, lat_score)

    autonomy = 5 if not human else (3 if resolved else 1)

    supported = {
        "excessive_retries": retries >= th["excessive_retries"],
        "high_token_consumption": tokens >= th["high_token_usage"],
        "high_latency": latency_seconds >= th["high_latency_seconds"],
        "human_intervention": human,
        "test_failure_loop": (not resolved) and any("pytest" in str(t) for t in tools),
        "success": resolved and retries == 0,
        "success-with-warnings": resolved,
    }
    diagnosis = 5 if supported.get(root_cause, False) else 2

    return {
        "criteria": [
            _c("reliability", reliability, f"{'Succeeded' if resolved else 'Failed'} with {retries} retries."),
            _c("efficiency", efficiency, f"{tokens:,} tokens and {latency_seconds:,.0f} seconds."),
            _c("autonomy", autonomy, "A person intervened." if human else "No human intervention."),
            _c("diagnosis_support", diagnosis, f"Label '{root_cause}' "
               f"{'matches' if diagnosis == 5 else 'is not clearly supported by'} the numbers."),
        ],
        "summary": "Heuristic review of run statistics (not an LLM).",
        "strengths": [x for x, ok in [("Succeeded first time", resolved and retries == 0),
                                      ("Fully autonomous", not human)] if ok],
        "risks": [x for x, bad in [("Failed run", not resolved), ("Many retries", retries >= th["excessive_retries"]),
                                   ("High token cost", tokens >= th["high_token_usage"])] if bad],
        "suggested_fix": recommendation or "",
        "missing_evidence": [],
        "judge_confidence": 35,
    }
