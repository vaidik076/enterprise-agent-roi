"""The judge: turns one pull request or one agent run into a structured, scored review.

Design rules (known weak points of "LLM as judge", and what is done about each):
  * The outcome (merged or not) is NEVER given to the judge, so it cannot just copy it.
  * Scores are computed here from the criterion scores; the LLM does not set the overall score.
  * Content under review is fenced as untrusted data (prompt-injection defence).
  * Output is validated; if invalid it is retried once, then replaced by the rule-based
    reviewer and clearly labelled "rule_based_fallback". Bad keys / unknown models stop the run.
  * judge_confidence is capped by how little the judge could see (title and text only).
"""
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from llm_judge import rules
from llm_judge.backends import JudgeBackendError
from llm_judge.prompts import SYSTEM_PROMPT, build_user_prompt, tool_schema
from llm_judge.rubrics import (EVIDENCE_CAPS, PR_RUBRIC, RUN_RUBRIC, overall_from_scores, verdict_from_overall)
from llm_judge.schema import CriterionScore, JudgeResult

PR_MISSING = ["code diff", "CI and test results", "review comments"]
RUN_MISSING = ["generated code", "test output"]
MAX_ITEMS_TEXT = 300


@dataclass
class PRItem:
    item_id: str
    agent: str
    title: str
    body: str
    n_commits: Optional[int] = None


@dataclass
class RunItem:
    item_id: str
    resolved: bool
    retries: int
    token_usage: int
    latency_seconds: float
    human_intervention: bool
    root_cause: str
    tools: List[str] = field(default_factory=list)
    recommendation: str = ""


def _text(value: Any) -> str:
    return str(value or "")[:MAX_ITEMS_TEXT]


def _coerce(raw: Any, rubric: Dict[str, Any]) -> Any:
    """Accept the few ways small models commonly (but harmlessly) reshape the criteria.

    Only unambiguous reshaping is done: {"clarity": 4} or {"criteria": {"clarity": 4}} become the
    standard list, and a score written as the text "4" becomes the number 4. Anything else is still rejected.
    """
    if not isinstance(raw, dict):
        return raw
    names = [c["name"] for c in rubric["criteria"]]
    crit = raw.get("criteria")

    def as_item(name, v):
        return {"name": name, **(v if isinstance(v, dict) else {"score": v})}

    if isinstance(crit, dict):
        crit = [as_item(k, v) for k, v in crit.items()]
    elif not isinstance(crit, list) and any(n in raw for n in names):
        crit = [as_item(n, raw[n]) for n in names if n in raw]
    if crit is None:
        return raw
    fixed = []
    for c in crit:
        if isinstance(c, dict) and isinstance(c.get("score"), str) and re.fullmatch(r"\s*[1-5]\s*", c["score"]):
            c = {**c, "score": int(c["score"])}
        fixed.append(c)
    return {**raw, "criteria": fixed}


def _validate(raw: Any, rubric: Dict[str, Any]) -> Dict[str, Any]:
    """Check a model reply against the rubric. Raises ValueError if anything is wrong."""
    raw = _coerce(raw, rubric)
    if not isinstance(raw, dict):
        raise ValueError("reply is not an object")
    by_name: Dict[str, Dict[str, Any]] = {}
    for c in raw.get("criteria") or []:
        if isinstance(c, dict) and "name" in c:
            by_name[str(c["name"])] = c
    out = []
    for crit in rubric["criteria"]:
        c = by_name.get(crit["name"])
        if c is None:
            raise ValueError(f"missing criterion '{crit['name']}' (the reply had these keys: {sorted(raw)[:8]})")
        score = c.get("score")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or int(score) != score or not 1 <= score <= 5:
            raise ValueError(f"bad score for '{crit['name']}': {score!r}")
        out.append({"name": crit["name"], "score": int(score), "rationale": _text(c.get("rationale"))})

    def str_list(key):
        v = raw.get(key) or []
        return [_text(x) for x in v][:5] if isinstance(v, list) else []

    conf = raw.get("judge_confidence", 0)
    conf = int(conf) if isinstance(conf, (int, float)) and not isinstance(conf, bool) else 0
    return {"criteria": out, "summary": _text(raw.get("summary")), "strengths": str_list("strengths"),
            "risks": str_list("risks"), "suggested_fix": _text(raw.get("suggested_fix")),
            "missing_evidence": str_list("missing_evidence"), "judge_confidence": max(0, min(100, conf))}


class LLMJudge:
    def __init__(self, backend, max_retries: int = 1):
        self.backend = backend
        self.max_retries = max_retries

    # ---- public API -------------------------------------------------------------------
    def judge_pull_request(self, item: PRItem) -> JudgeResult:
        content = f"Pull request title: {item.title}\nPull request description:\n{item.body}"
        if item.n_commits is not None:
            content += f"\nNumber of commits: {item.n_commits}"
        available = ["PR title", "PR description"] + (["commit count"] if item.n_commits is not None else [])
        return self._judge(PR_RUBRIC, item.item_id, content, available, PR_MISSING,
                           lambda: rules.review_pull_request(item.title, item.body, item.n_commits))

    def judge_run(self, item: RunItem) -> JudgeResult:
        content = (f"Run id: {item.item_id}\nResolved: {item.resolved}\nRetries: {item.retries}\n"
                   f"Tokens used: {item.token_usage}\nLatency seconds: {item.latency_seconds}\n"
                   f"Human intervention: {item.human_intervention}\nTools called: {sorted(set(item.tools))}\n"
                   f"Automatic root-cause label: {item.root_cause}")
        return self._judge(RUN_RUBRIC, item.item_id, content, ["run statistics", "root-cause label"], RUN_MISSING,
                           lambda: rules.review_run(item.resolved, item.retries, item.token_usage, item.latency_seconds,
                                                    item.human_intervention, item.tools, item.root_cause,
                                                    item.recommendation))

    # ---- internals --------------------------------------------------------------------
    def _judge(self, rubric, item_id: str, content: str, available: List[str], default_missing: List[str],
               rule_fn: Callable[[], Dict[str, Any]]) -> JudgeResult:
        kind = rubric["judge_type"]
        backend_label, model, error, raw = self.backend.name, self.backend.model, None, None

        if self.backend.is_rule_based:
            raw = _validate(rule_fn(), rubric)
        else:
            for _ in range(1 + self.max_retries):
                try:
                    reply = self.backend.review(SYSTEM_PROMPT, build_user_prompt(rubric, content), tool_schema(rubric))
                    raw = _validate(reply, rubric)
                    error = None
                    break
                except JudgeBackendError as e:
                    if e.fatal:
                        raise
                    error = f"Backend error: {e}"
                except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
                    error = f"Invalid judge output: {e}"
            if raw is None:
                raw = _validate(rule_fn(), rubric)
                backend_label, model = "rule_based_fallback", None

        scores = {c["name"]: c["score"] for c in raw["criteria"]}
        overall = overall_from_scores(rubric, scores)
        missing = list(dict.fromkeys(default_missing + raw["missing_evidence"]))
        return JudgeResult(
            item_id=item_id, judge_type=kind, backend=backend_label, model=model,
            criteria=[CriterionScore(**c) for c in raw["criteria"]],
            overall_score=overall, verdict=verdict_from_overall(overall),
            summary=raw["summary"], strengths=raw["strengths"], risks=raw["risks"],
            suggested_fix=raw["suggested_fix"], evidence_available=available, missing_evidence=missing,
            judge_confidence=min(raw["judge_confidence"], EVIDENCE_CAPS[kind]), error=error)
