"""Adapter: AIDev (agent-authored pull requests on GitHub) -> canonical Trace objects.

AIDev (Li, Zhang, Hassan; arXiv 2602.09185) is a public dataset of pull requests
authored by coding agents (Codex, Devin, Copilot, Cursor, Claude Code).

What this adapter derives from REAL data
  * resolved   : the PR was merged
  * latency    : time from PR creation to merge/close
  * retries    : number of commits after the first one (needs a commits table)
What AIDev does NOT contain, so it is ASSUMED (and marked in raw_evidence_refs)
  * token_usage        -> lognormal around AIDEV_ASSUMED_MEDIAN_TOKENS
  * human_intervention -> False (unknown)

Still-open PRs are skipped: their outcome is not known yet.

Notes for the real dataset
  * AIDev v4 has two sizes: `all_pull_request` (2.7M rows, ~1.5 GB) and the much
    smaller `pull_request` (71.7k rows, repos with >100 stars). The small
    `pull_request` + `pr_commits` pair is recommended. Only the needed columns are read.
  * Use `sample_per_agent` to keep large tables fast.
  * pr_commits only covers the curated subset of PRs. When you pass a commits
    table, only PRs that appear in it are kept, so `retries` is never faked.

Column names are matched case-insensitively against a few common variants, so
small schema differences between dataset versions do not break loading. If your
file uses different names, adjust the *_COLS tuples below.
"""
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

from config.assumptions import AIDEV_ASSUMED_MEDIAN_TOKENS, TOKEN_LOG_SIGMA
from models.trace import Trace

ID_COLS = ("id", "pr_id", "pull_request_id")
AGENT_COLS = ("agent", "agent_name")
CREATED_COLS = ("created_at",)
CLOSED_COLS = ("closed_at",)
MERGED_COLS = ("merged_at",)
COMMIT_PR_COLS = ("pr_id", "pull_request_id", "pr", "pull_request")


def _read_table(path: str, wanted=()) -> pd.DataFrame:
    """Read a table, loading ONLY the columns whose lowercase name is in `wanted`.

    Skipping heavy text columns (title, body, ...) keeps memory small even for
    the big AIDev tables.
    """
    wanted = {w.lower() for w in wanted}
    if path.lower().endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
        except ImportError as e:
            raise ImportError(
                "Reading .parquet needs pyarrow: pip install pyarrow (or export the table to CSV)."
            ) from e
        cols = None
        if wanted:
            cols = [n for n in pq.read_schema(path).names if n.lower() in wanted] or None
        return pd.read_parquet(path, columns=cols)
    if wanted:
        return pd.read_csv(path, usecols=lambda c: c.lower() in wanted)
    return pd.read_csv(path)


def _pick(df: pd.DataFrame, candidates, required: bool = True) -> Optional[str]:
    lower = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name in lower:
            return lower[name]
    if required:
        raise KeyError(f"None of the columns {candidates} found. Available: {list(df.columns)}")
    return None


TITLE_COLS = ("title",)
BODY_COLS = ("body", "description")


def _load_decided(pr_path, commits_path, agent, sample_per_agent, seed, extra_cols=()):
    """Load PRs whose outcome is known (merged or closed), optionally restricted to PRs
    that have commit info, and optionally sampled per agent. Shared by both loaders."""
    prs = _read_table(pr_path, ID_COLS + AGENT_COLS + CREATED_COLS + CLOSED_COLS + MERGED_COLS + tuple(extra_cols))
    cols = {
        "id": _pick(prs, ID_COLS),
        "agent": _pick(prs, AGENT_COLS),
        "created": _pick(prs, CREATED_COLS),
        "closed": _pick(prs, CLOSED_COLS, required=False),
        "merged": _pick(prs, MERGED_COLS, required=False),
    }
    for c in (cols["created"], cols["closed"], cols["merged"]):
        if c:
            prs[c] = pd.to_datetime(prs[c], errors="coerce", utc=True)

    if agent:
        prs = prs[prs[cols["agent"]].astype(str).str.lower() == agent.lower()]

    # Outcome must be known: keep only PRs that were merged or closed.
    end_series = prs[cols["merged"]] if cols["merged"] else pd.Series(pd.NaT, index=prs.index)
    if cols["closed"]:
        end_series = end_series.fillna(prs[cols["closed"]])
    prs = prs.assign(_end=end_series)
    prs = prs[prs[cols["created"]].notna() & prs["_end"].notna()]

    commit_counts: Dict[object, int] = {}
    if commits_path:
        commits = _read_table(commits_path, COMMIT_PR_COLS)
        pr_ref = _pick(commits, COMMIT_PR_COLS)
        commit_counts = commits.groupby(pr_ref).size().to_dict()
        prs = prs[prs[cols["id"]].isin(commit_counts)]  # only PRs with real commit info

    if sample_per_agent:
        prs = prs.sample(frac=1.0, random_state=seed).groupby(cols["agent"]).head(sample_per_agent)
    return prs, cols, commit_counts


@dataclass
class PRText:
    """A real pull request with its text. `merged` is the human decision (kept for scoring the judge only)."""
    item_id: str
    agent: str
    title: str
    body: str
    merged: bool
    n_commits: Optional[int]


def load_aidev_pr_texts(
    pr_path: str,
    commits_path: Optional[str] = None,
    agent: Optional[str] = None,
    sample_per_agent: Optional[int] = None,
    seed: int = 0,
) -> List[PRText]:
    """Real AIDev pull requests with title and description, for the LLM judge."""
    prs, cols, commit_counts = _load_decided(
        pr_path, commits_path, agent, sample_per_agent, seed, extra_cols=TITLE_COLS + BODY_COLS)
    title_c = _pick(prs, TITLE_COLS, required=False)
    body_c = _pick(prs, BODY_COLS, required=False)
    if title_c is None and body_c is None:
        raise KeyError("The PR table has no title/description columns. Use pull_request.parquet "
                       "(the small table that contains the text).")

    def clean(v):
        return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)

    out: List[PRText] = []
    for _, row in prs.iterrows():
        pr_id = row[cols["id"]]
        merged = bool(pd.notna(row[cols["merged"]])) if cols["merged"] else False
        out.append(PRText(
            item_id=f"aidev-{row[cols['agent']]}-{pr_id}", agent=str(row[cols["agent"]]),
            title=clean(row[title_c]) if title_c else "", body=clean(row[body_c]) if body_c else "",
            merged=merged, n_commits=int(commit_counts[pr_id]) if pr_id in commit_counts else None))
    return out


def load_aidev_traces(
    pr_path: str,
    commits_path: Optional[str] = None,
    agent: Optional[str] = None,
    limit: Optional[int] = None,
    seed: int = 0,
    sample_per_agent: Optional[int] = None,
) -> Dict[str, List[Trace]]:
    """Return {agent_name: [Trace, ...]} built from an AIDev PR table (CSV or parquet)."""
    prs, cols, commit_counts = _load_decided(pr_path, commits_path, agent, sample_per_agent, seed)
    id_c, agent_c, created_c, merged_c = cols["id"], cols["agent"], cols["created"], cols["merged"]

    rng = random.Random(seed)
    result: Dict[str, List[Trace]] = defaultdict(list)

    for _, row in prs.iterrows():
        merged = row[merged_c] if merged_c else pd.NaT
        created = row[created_c]
        end = row["_end"]

        pr_id = row[id_c]
        agent_name = str(row[agent_c])
        resolved = bool(pd.notna(merged))
        latency = max(1.0, (end - created).total_seconds())
        retries = max(0, int(commit_counts.get(pr_id, 1)) - 1)
        tokens = int(AIDEV_ASSUMED_MEDIAN_TOKENS * math.exp(rng.gauss(0.0, TOKEN_LOG_SIGMA)))

        result[agent_name].append(
            Trace(
                task_id=f"aidev-{agent_name}-{pr_id}",
                resolved=resolved,
                retries=retries,
                token_usage=tokens,
                latency_seconds=round(latency, 1),
                human_intervention=False,
                tool_calls=[],
                raw_evidence_refs=[f"aidev:{agent_name}:{pr_id}", "assumed:token_usage"],
                first_timestamp=created.to_pydatetime(),
                last_timestamp=end.to_pydatetime(),
            )
        )
        if limit and sum(len(v) for v in result.values()) >= limit:
            break

    return dict(result)
