"""LLM-as-judge run.

Reviews real pull requests (title + description) and simulated agent runs against a fixed
rubric, then checks how well the judge agrees with what human maintainers really decided.

  python run_judge.py                                  # rule-based reviewer, runs on simulated runs only
  python run_judge.py --aidev-pr data/aidev/pull_request.parquet --sample 10
  set ANTHROPIC_API_KEY=...   (then the same command uses a real Claude model)

Secrets: put API keys in a .env file (python run_judge.py --init-env creates it). Never share that file.

Backends (--backend auto picks the first that is configured):
  anthropic          needs ANTHROPIC_API_KEY            (optional: JUDGE_MODEL or --model)
  openai_compatible  needs JUDGE_BASE_URL + JUDGE_MODEL (OpenAI, Groq, OpenRouter, or free local Ollama)
  rule_based         no key, no LLM: simple heuristics, clearly labelled as such

Outputs in --out (default output/hybrid):
  judge_results.csv     one row per reviewed item
  judge_agreement.json  how often the judge agrees with the human decision (pull requests only)
"""
import argparse
import csv
import glob
import json
import os
import random
import sys
import time
from collections import Counter

from config.env import init_env, load_env
from llm_judge.backends import JudgeBackendError, list_models, make_backend
from llm_judge.evaluate import agreement_report
from llm_judge.judge import LLMJudge, PRItem, RunItem

FIELDS = ["item_id", "judge_type", "agent", "backend", "model", "overall_score", "verdict", "judge_confidence",
          "summary", "strengths", "risks", "suggested_fix", "missing_evidence", "human_decision", "error",
          "criteria_json"]


class TooManyFallbacks(Exception):
    """The first reviews all failed: the model is not working, so stop instead of producing fake LLM results."""


class FailFast:
    LIMIT = 5

    def __init__(self, enabled):
        self.enabled, self.seen, self.failed = enabled, 0, 0

    def check(self, res):
        if not self.enabled or self.seen >= self.LIMIT:
            return
        self.seen += 1
        self.failed += res.backend == "rule_based_fallback"
        if self.seen == self.LIMIT and self.failed == self.LIMIT:
            raise TooManyFallbacks(res.error or "unknown error")


def to_row(result, agent="", human_decision=""):
    return {
        "item_id": result.item_id, "judge_type": result.judge_type, "agent": agent, "backend": result.backend,
        "model": result.model or "", "overall_score": result.overall_score, "verdict": result.verdict,
        "judge_confidence": result.judge_confidence, "summary": result.summary,
        "strengths": "; ".join(result.strengths), "risks": "; ".join(result.risks),
        "suggested_fix": result.suggested_fix, "missing_evidence": "; ".join(result.missing_evidence),
        "human_decision": human_decision, "error": result.error or "",
        "criteria_json": json.dumps([c.model_dump() for c in result.criteria]),
    }


def judge_pull_requests(judge, pr_path, commits_path, per_agent, seed, max_calls, guard, delay):
    from ingest.adapters.aidev_adapter import load_aidev_pr_texts
    prs = load_aidev_pr_texts(pr_path, commits_path=commits_path, sample_per_agent=per_agent, seed=seed)
    if len(prs) > max_calls:
        print(f"  (limiting to {max_calls} pull requests because of --max-calls)")
        prs = prs[:max_calls]
    rows, eval_rows = [], []
    for i, pr in enumerate(prs, 1):
        # NOTE: the human decision (pr.merged) is deliberately NOT passed to the judge.
        res = judge.judge_pull_request(PRItem(pr.item_id, pr.agent, pr.title, pr.body, pr.n_commits))
        guard.check(res)
        if delay:
            time.sleep(delay)
        rows.append(to_row(res, agent=pr.agent, human_decision="accepted" if pr.merged else "rejected"))
        eval_rows.append({"agent": pr.agent, "verdict": res.verdict, "overall_score": res.overall_score,
                          "human_accepted": pr.merged, "fallback": res.backend == "rule_based_fallback"})
        if i % 10 == 0:
            print(f"  judged {i}/{len(prs)} pull requests")
    return rows, eval_rows


def judge_runs(judge, traces_dir, n, seed, guard, delay):
    files = sorted(glob.glob(os.path.join(traces_dir, "*.json")))
    random.Random(seed).shuffle(files)
    rows = []
    for path in files[:n]:
        with open(path, "r", encoding="utf-8") as f:
            rec = json.load(f)
        t = rec["trace"]
        item = RunItem(
            item_id=rec["task_id"], resolved=bool(t["resolved"]), retries=int(t["retries"]),
            token_usage=int(t["token_usage"]), latency_seconds=float(t["latency_seconds"]),
            human_intervention=bool(t["human_intervention"]), root_cause=rec["rca"]["root_cause"],
            tools=[str(c.get("name", "")) for c in t.get("tool_calls", [])],
            recommendation=rec.get("recommendation", {}).get("text", ""))
        res = judge.judge_run(item)
        guard.check(res)
        if delay:
            time.sleep(delay)
        rows.append(to_row(res, agent=rec["task_id"].rsplit("-t", 1)[0]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join("output", "hybrid"))
    ap.add_argument("--backend", default="auto", choices=["auto", "anthropic", "openai_compatible", "rule_based"])
    ap.add_argument("--model", help="model name (overrides JUDGE_MODEL)")
    ap.add_argument("--aidev-pr", help="AIDev pull_request table (.parquet or .csv) with title and description")
    ap.add_argument("--aidev-commits", help="optional AIDev pr_commits table")
    ap.add_argument("--sample", type=int, default=10, help="pull requests to judge PER AI TOOL (default 10)")
    ap.add_argument("--runs", type=int, default=30, help="simulated runs to judge (default 30)")
    ap.add_argument("--max-calls", type=int, default=300, help="safety limit on pull requests judged")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--delay", type=float, default=0.0,
                    help="seconds to wait between model calls (use 2 on free tiers to avoid rate limits)")
    ap.add_argument("--allow-fallback", action="store_true",
                    help="keep going even if the model fails (otherwise stop after 5 failed reviews in a row)")
    ap.add_argument("--init-env", action="store_true", help="create your .env file for API keys, then stop")
    ap.add_argument("--list-models", action="store_true",
                    help="print the model names your service accepts (uses JUDGE_BASE_URL and JUDGE_API_KEY), then stop")
    args = ap.parse_args()

    if args.init_env:
        print(init_env())
        return 0
    loaded = load_env()
    if loaded:
        print("Loaded settings from .env: " + ", ".join(loaded))  # names only, never the values

    if args.list_models:
        try:
            names = list_models()
        except JudgeBackendError as e:
            print(f"Cannot list models: {e}")
            return 2
        print("Models you can use (copy ONE into JUDGE_MODEL in your .env file):")
        for n in names:
            print("  " + n)
        return 0

    try:
        backend = make_backend(args.backend, model=args.model)
    except JudgeBackendError as e:
        print(f"Cannot start the judge: {e}")
        return 2
    judge = LLMJudge(backend)
    if backend.is_rule_based:
        print("Judge backend: rule_based. This is NOT an LLM, only simple heuristics. "
              "Set ANTHROPIC_API_KEY (or JUDGE_BASE_URL + JUDGE_MODEL) for real LLM judging.")
    else:
        print(f"Judge backend: {backend.name}, model: {backend.model}")

    os.makedirs(args.out, exist_ok=True)
    rows, agreement = [], None
    guard = FailFast(enabled=not backend.is_rule_based and not args.allow_fallback)
    try:
        if args.aidev_pr:
            print("Judging real pull requests...")
            pr_rows, eval_rows = judge_pull_requests(
                judge, args.aidev_pr, args.aidev_commits, args.sample, args.seed, args.max_calls, guard, args.delay)
            rows += pr_rows
            # Agreement is measured ONLY on reviews that really came from the chosen reviewer.
            used = eval_rows if backend.is_rule_based else [r for r in eval_rows if not r["fallback"]]
            agreement = agreement_report(used)
            agreement.update({
                "backend": backend.name if used else "rule_based_fallback",
                "model": backend.model if used else None,
                "n_reviewed": len(eval_rows), "n_fallback": len(eval_rows) - len(used) if not backend.is_rule_based else 0,
                "caveat": "The judge saw only each pull request's title and description (no code, tests or "
                          "reviews), so it can only judge how well the change is explained."})
            with open(os.path.join(args.out, "judge_agreement.json"), "w", encoding="utf-8") as f:
                json.dump(agreement, f, indent=2)
        traces_dir = os.path.join(args.out, "traces")
        if os.path.isdir(traces_dir) and args.runs > 0:
            print("Judging simulated agent runs...")
            rows += judge_runs(judge, traces_dir, args.runs, args.seed, guard, args.delay)
        elif args.runs > 0:
            print(f"No simulated runs found in {traces_dir}. Run python run_hybrid.py first to include them.")
    except JudgeBackendError as e:
        print(f"\nStopped: {e}\nCheck your API key and model name, then run again.")
        return 2
    except TooManyFallbacks as e:
        print(f"\nStopped: the first {FailFast.LIMIT} reviews all failed, so the model is not working.\n"
              f"Reason: {str(e)[:300]}\n"
              "Fix this first (check JUDGE_MODEL with --list-models, or try another model). "
              "Use --allow-fallback to continue anyway with the simple rule-based reviewer.")
        return 2

    if not rows:
        print("Nothing to judge. Give --aidev-pr, or run python run_hybrid.py first.")
        return 1

    with open(os.path.join(args.out, "judge_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    fallbacks = sum(1 for r in rows if r["backend"] == "rule_based_fallback")
    print(f"\nJudged {len(rows)} items. Fallbacks to rule-based after errors: {fallbacks}")
    if fallbacks:
        top = Counter(r["error"] for r in rows if r["backend"] == "rule_based_fallback").most_common(1)[0][0]
        print(f"WARNING: {fallbacks} of {len(rows)} reviews ({fallbacks / len(rows):.0%}) did NOT come from the LLM.")
        print(f"Most common error: {top[:300]}")
    if agreement and agreement.get("n"):
        a = agreement
        which = "by the rule-based reviewer (not an LLM)" if backend.is_rule_based else "judged by the LLM"
        print(f"Agreement with human decisions on {a['n']} real pull requests {which}:")
        print(f"  judge accuracy {a['accuracy']:.0%}  vs  always-guess-majority baseline {a['baseline_accuracy_always_majority']:.0%}")
        print(f"  ranking quality (AUC) {a['auc']}   (0.5 = no better than chance, 1.0 = perfect)")
        print(f"  mean score: accepted PRs {a['mean_score_when_human_accepted']}, rejected PRs {a['mean_score_when_human_rejected']}")
    elif agreement is not None and not agreement.get("n"):
        print("No review came from the LLM, so there is no agreement result to report.")
    print(f"Wrote results to {os.path.abspath(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
