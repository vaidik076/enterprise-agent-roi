import pandas as pd

from ingest.adapters.aidev_adapter import load_aidev_traces


def _write(tmp_path):
    prs = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "agent": ["Devin", "Devin", "Copilot", "Copilot"],
        "created_at": ["2025-06-01T10:00:00Z"] * 4,
        "closed_at": ["2025-06-01T12:00:00Z", "2025-06-02T10:00:00Z", None, "2025-06-01T10:30:00Z"],
        "merged_at": ["2025-06-01T12:00:00Z", None, None, None],
    })
    commits = pd.DataFrame({"pr_id": [1, 1, 1, 2, 4]})
    p, c = tmp_path / "pr.csv", tmp_path / "commits.csv"
    prs.to_csv(p, index=False)
    commits.to_csv(c, index=False)
    return str(p), str(c)


def test_maps_real_fields_and_skips_open_prs(tmp_path):
    pr, commits = _write(tmp_path)
    out = load_aidev_traces(pr, commits_path=commits, seed=0)
    devin = {t.task_id: t for t in out["Devin"]}
    assert devin["aidev-Devin-1"].resolved is True
    assert devin["aidev-Devin-1"].latency_seconds == 7200.0
    assert devin["aidev-Devin-1"].retries == 2          # 3 commits -> 2 after the first
    assert devin["aidev-Devin-2"].resolved is False
    assert len(out["Copilot"]) == 1                      # PR 3 is still open -> skipped
    assert out["Copilot"][0].resolved is False


def test_tokens_are_marked_as_assumed(tmp_path):
    pr, _ = _write(tmp_path)
    t = load_aidev_traces(pr)["Devin"][0]
    assert "assumed:token_usage" in t.raw_evidence_refs and t.token_usage > 0


def test_agent_filter(tmp_path):
    pr, _ = _write(tmp_path)
    assert list(load_aidev_traces(pr, agent="devin")) == ["Devin"]


def test_only_prs_with_commit_info_are_kept_when_commits_given(tmp_path):
    pr, _ = _write(tmp_path)
    only_pr1 = tmp_path / "c2.csv"
    pd.DataFrame({"pr_id": [1, 1]}).to_csv(only_pr1, index=False)
    out = load_aidev_traces(pr, commits_path=str(only_pr1))
    assert [t.task_id for v in out.values() for t in v] == ["aidev-Devin-1"]


def test_sample_per_agent_caps_each_agent(tmp_path):
    n = 50
    df = pd.DataFrame({
        "id": range(n), "agent": ["A"] * 30 + ["B"] * 20,
        "created_at": ["2025-01-01T00:00:00Z"] * n,
        "closed_at": ["2025-01-01T01:00:00Z"] * n,
        "merged_at": ["2025-01-01T01:00:00Z"] * n,
    })
    p = tmp_path / "big.csv"
    df.to_csv(p, index=False)
    out = load_aidev_traces(str(p), sample_per_agent=5)
    assert len(out["A"]) == 5 and len(out["B"]) == 5


def test_reads_parquet(tmp_path):
    pytest = __import__("pytest")
    pytest.importorskip("pyarrow")
    df = pd.DataFrame({
        "id": [1], "agent": ["Devin"],
        "created_at": pd.to_datetime(["2025-06-01T10:00:00Z"]),
        "closed_at": pd.to_datetime(["2025-06-01T11:00:00Z"]),
        "merged_at": pd.to_datetime(["2025-06-01T11:00:00Z"]),
    })
    p = tmp_path / "pr.parquet"
    df.to_parquet(p)
    out = load_aidev_traces(str(p))
    assert out["Devin"][0].resolved is True and out["Devin"][0].latency_seconds == 3600.0


def _write_text_table(tmp_path, flip=False):
    merged = ["2025-06-01T12:00:00Z", None, "2025-06-01T12:00:00Z", None, None]
    if flip:  # swap the human decision of every DECIDED pull request (the 5th stays open)
        merged = [None if m else "2025-06-01T12:00:00Z" for m in merged[:4]] + [None]
    df = pd.DataFrame({
        "id": [1, 2, 3, 4, 5], "agent": ["Devin", "Devin", "Copilot", "Copilot", "Copilot"],
        "title": ["Fix crash", "update", "Add retry", None, "still open"],
        "body": ["Fixes #1. Added tests.", "", "Adds retry. Tested with pytest.", "wip", "open one"],
        "created_at": ["2025-06-01T10:00:00Z"] * 5,
        "closed_at": ["2025-06-01T12:00:00Z", "2025-06-02T10:00:00Z", "2025-06-01T12:00:00Z",
                      "2025-06-01T11:00:00Z", None],
        "merged_at": merged,
    })
    p = tmp_path / ("pr_flip.csv" if flip else "pr_text.csv")
    df.to_csv(p, index=False)
    return str(p)


def test_pr_texts_have_text_and_human_decision_and_skip_open_prs(tmp_path):
    from ingest.adapters.aidev_adapter import load_aidev_pr_texts
    prs = {p.item_id: p for p in load_aidev_pr_texts(_write_text_table(tmp_path))}
    assert set(prs) == {"aidev-Devin-1", "aidev-Devin-2", "aidev-Copilot-3", "aidev-Copilot-4"}  # PR 5 still open
    assert prs["aidev-Devin-1"].title == "Fix crash" and prs["aidev-Devin-1"].merged is True
    assert prs["aidev-Devin-2"].merged is False and prs["aidev-Copilot-4"].title == ""  # missing title becomes ""


def test_pr_texts_need_a_text_column(tmp_path):
    import pytest
    from ingest.adapters.aidev_adapter import load_aidev_pr_texts
    pr, _ = _write(tmp_path)  # this table has no title/body columns
    with pytest.raises(KeyError, match="title"):
        load_aidev_pr_texts(pr)


def test_pr_texts_sampling_per_agent(tmp_path):
    from ingest.adapters.aidev_adapter import load_aidev_pr_texts
    out = load_aidev_pr_texts(_write_text_table(tmp_path), sample_per_agent=1)
    assert sorted(p.agent for p in out) == ["Copilot", "Devin"]
