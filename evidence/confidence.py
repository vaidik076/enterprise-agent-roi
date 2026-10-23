"""Confidence for every insight, based on the evidence that is actually available.

confidence = coverage x sample_factor, as a percentage
  coverage      = weight of the required sources that are present / weight of all required sources
  sample_factor = n / (n + SAMPLE_K): few observations means low trust, many means high trust

A single system can never give "strong" confidence (the brief asks for multiple
systems for the top band), so insights backed by only one source are capped.
"""
from typing import Any, Dict, Iterable, List, Optional

from evidence.catalog import BANDS, EVIDENCE_SOURCES, INSIGHTS

SAMPLE_K = 10
SINGLE_SOURCE_CAP = 94


def sample_factor(n: int) -> float:
    return n / (n + SAMPLE_K) if n > 0 else 0.0


def band_for(confidence: int) -> str:
    for minimum, meaning in BANDS:
        if confidence >= minimum:
            return meaning
    return BANDS[-1][1]


def insight_confidence(insight: str, present: Iterable[str], n: int) -> Dict[str, Any]:
    if insight not in INSIGHTS:
        raise KeyError(f"Unknown insight '{insight}'. Choose from {sorted(INSIGHTS)}")
    present = set(present)
    unknown = present - set(EVIDENCE_SOURCES)
    if unknown:
        raise KeyError(f"Unknown evidence source(s): {sorted(unknown)}")

    required: List[str] = INSIGHTS[insight]["requires"]
    total = sum(EVIDENCE_SOURCES[s]["weight"] for s in required)
    got = sum(EVIDENCE_SOURCES[s]["weight"] for s in required if s in present)
    coverage = got / total if total else 0.0

    confidence = round(100 * coverage * sample_factor(n))
    used = [s for s in required if s in present]
    missing = [s for s in required if s not in present]
    if len(used) < 2:
        confidence = min(confidence, SINGLE_SOURCE_CAP)

    basis = "measured" if not missing else ("partly estimated" if coverage >= 0.5 else "estimated")
    return {
        "insight": insight,
        "label": INSIGHTS[insight]["label"],
        "confidence": int(confidence),
        "band": band_for(int(confidence)),
        "basis": basis,
        "evidence_used": used,
        "evidence_missing": missing,
    }


def evidence_report(present: Iterable[str], n: int, insights: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Confidence for each insight, plus what to connect next to raise it."""
    present = set(present)
    keys = list(insights) if insights else list(INSIGHTS)
    results = [insight_confidence(k, present, n) for k in keys]

    # What to connect next: missing sources, biggest weight first.
    needed_by: Dict[str, List[str]] = {}
    for r in results:
        for s in r["evidence_missing"]:
            needed_by.setdefault(s, []).append(r["label"])
    next_steps = [
        {"source": s, "label": EVIDENCE_SOURCES[s]["label"], "weight": EVIDENCE_SOURCES[s]["weight"],
         "how_to_add": EVIDENCE_SOURCES[s]["how_to_add"], "would_raise_confidence_of": labels}
        for s, labels in sorted(needed_by.items(), key=lambda kv: -EVIDENCE_SOURCES[kv[0]]["weight"])
    ]

    all_weight = sum(v["weight"] for v in EVIDENCE_SOURCES.values())
    overall_cov = sum(EVIDENCE_SOURCES[s]["weight"] for s in present) / all_weight
    return {
        "sources_present": sorted(present),
        "sources_missing": [s for s in EVIDENCE_SOURCES if s not in present],
        "sample_size": n,
        "overall_confidence": round(100 * overall_cov * sample_factor(n)),
        "insights": results,
        "next_steps": next_steps,
    }
