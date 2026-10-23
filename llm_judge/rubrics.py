"""Scoring rubrics. Each criterion is scored 1-5 and has a weight (weights sum to 1).

The overall score and the verdict are computed in code from the criterion scores,
so the LLM only has to judge each criterion, and results stay consistent.
"""
from typing import Dict

PR_RUBRIC = {
    "judge_type": "pull_request",
    "intro": "You are reviewing a pull request written by an AI coding agent. "
             "You can see ONLY its title and description (and sometimes its commit count). "
             "You cannot see the code, the tests or the review comments.",
    "criteria": [
        {"name": "clarity", "weight": 0.25,
         "question": "Does the title and description explain what changed and why?",
         "anchors": {1: "empty or meaningless", 3: "says what changed but not why", 5: "clear what and why"}},
        {"name": "scope", "weight": 0.20,
         "question": "Is the change focused and a sensible size, as far as the description shows?",
         "anchors": {1: "sprawling or unrelated changes", 3: "unclear scope", 5: "one focused change"}},
        {"name": "verification", "weight": 0.25,
         "question": "Does it say how the change was tested or verified?",
         "anchors": {1: "no mention of testing", 3: "vague mention", 5: "specific tests or checks named"}},
        {"name": "risk_awareness", "weight": 0.15,
         "question": "Does it mention risks, side effects, breaking changes or rollback?",
         "anchors": {1: "no mention though the change looks risky", 3: "brief mention", 5: "risks and mitigations stated"}},
        {"name": "traceability", "weight": 0.15,
         "question": "Does it link to an issue, ticket or requirement?",
         "anchors": {1: "no link or reference", 3: "vague reference", 5: "explicit issue or ticket link"}},
    ],
}

RUN_RUBRIC = {
    "judge_type": "agent_run",
    "intro": "You are reviewing one run of an AI engineering agent from its execution statistics. "
             "You cannot see the code it produced.",
    "criteria": [
        {"name": "reliability", "weight": 0.35,
         "question": "Did the run reach its goal without excessive retries?",
         "anchors": {1: "failed after many retries", 3: "succeeded after several retries", 5: "succeeded first time"}},
        {"name": "efficiency", "weight": 0.25,
         "question": "Were token usage and time reasonable for one task?",
         "anchors": {1: "extreme cost or time", 3: "above typical", 5: "lean"}},
        {"name": "autonomy", "weight": 0.20,
         "question": "Did it work without human intervention?",
         "anchors": {1: "a person had to take over and it still failed", 3: "a person helped", 5: "fully autonomous"}},
        {"name": "diagnosis_support", "weight": 0.20,
         "question": "Is the automatic root-cause label supported by the numbers?",
         "anchors": {1: "label contradicts the numbers", 3: "partly supported", 5: "clearly supported"}},
    ],
}

# How much an LLM judge may trust itself, given the evidence it was shown (percent).
EVIDENCE_CAPS = {"pull_request": 60, "agent_run": 70}

ACCEPT_AT = 70
NEEDS_WORK_AT = 45


def overall_from_scores(rubric: Dict, scores: Dict[str, int]) -> int:
    """Weighted average of criterion scores, mapped from 1-5 to 0-100."""
    total = sum(c["weight"] for c in rubric["criteria"])
    value = sum(c["weight"] * (scores[c["name"]] - 1) / 4.0 for c in rubric["criteria"]) / total
    return int(round(100 * value))


def verdict_from_overall(overall: int) -> str:
    if overall >= ACCEPT_AT:
        return "accept"
    if overall >= NEEDS_WORK_AT:
        return "needs_work"
    return "reject"
