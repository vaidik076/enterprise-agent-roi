from typing import List, Optional

from pydantic import BaseModel, Field


class CriterionScore(BaseModel):
    name: str
    score: int = Field(ge=1, le=5)
    rationale: str = ""


class JudgeResult(BaseModel):
    item_id: str
    judge_type: str                 # "pull_request" or "agent_run"
    backend: str                    # "anthropic", "openai_compatible", "rule_based", "rule_based_fallback"
    model: Optional[str] = None
    criteria: List[CriterionScore]
    overall_score: int              # 0-100, computed HERE from criteria and weights, never taken from the LLM
    verdict: str                    # "accept", "needs_work" or "reject", derived from overall_score
    summary: str = ""
    strengths: List[str] = []
    risks: List[str] = []
    suggested_fix: str = ""
    evidence_available: List[str] = []
    missing_evidence: List[str] = []
    judge_confidence: int = 0       # 0-100, capped by how much evidence the judge actually saw
    error: Optional[str] = None
