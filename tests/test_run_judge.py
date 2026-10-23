import csv
import json
import os
import sys

import pytest

import run_judge
from tests.test_aidev_adapter import _write_text_table
from tests.test_llm_judge import review


def _run(monkeypatch, tmp_path, pr_path, out_name):
    out = tmp_path / out_name
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("JUDGE_BASE_URL", raising=False)
    monkeypatch.setattr(sys, "argv", ["run_judge.py", "--out", str(out), "--aidev-pr", pr_path, "--runs", "0"])
    assert run_judge.main() == 0
    with open(out / "judge_results.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(out / "judge_agreement.json", encoding="utf-8") as f:
        agreement = json.load(f)
    return rows, agreement


def test_end_to_end_writes_results_and_agreement(monkeypatch, tmp_path):
    rows, agreement = _run(monkeypatch, tmp_path, _write_text_table(tmp_path), "o1")
    assert len(rows) == 4 and {r["backend"] for r in rows} == {"rule_based"}
    assert {r["human_decision"] for r in rows} <= {"accepted", "rejected"}
    assert agreement["n"] == 4 and agreement["backend"] == "rule_based" and "caveat" in agreement
    assert all(json.loads(r["criteria_json"]) for r in rows)


def test_judge_cannot_see_the_human_decision(monkeypatch, tmp_path):
    """Flip every human decision in the data: the judge's scores must not change at all."""
    a, _ = _run(monkeypatch, tmp_path, _write_text_table(tmp_path), "o_a")
    b, _ = _run(monkeypatch, tmp_path, _write_text_table(tmp_path, flip=True), "o_b")
    key = lambda r: r["item_id"]
    sa, sb = sorted(a, key=key), sorted(b, key=key)
    assert [(r["item_id"], r["overall_score"], r["verdict"]) for r in sa] == \
           [(r["item_id"], r["overall_score"], r["verdict"]) for r in sb]
    assert [r["human_decision"] for r in sa] != [r["human_decision"] for r in sb]


def test_cli_reports_a_missing_key_clearly(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["run_judge.py", "--backend", "anthropic", "--out", str(tmp_path)])
    assert run_judge.main() == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().out


def _llm_env(monkeypatch, server):
    monkeypatch.setenv("JUDGE_BASE_URL", server.url)
    monkeypatch.setenv("JUDGE_MODEL", "m")
    monkeypatch.setenv("JUDGE_API_KEY", "k")


BAD = (400, {"error": {"message": "model not found"}})
GOOD = (200, {"choices": [{"message": {"content": json.dumps(review(4))}}]})


def test_stops_early_when_the_first_five_reviews_all_fail(monkeypatch, tmp_path, server, capsys):
    import pandas as pd
    df = pd.read_csv(_write_text_table(tmp_path))
    big = pd.concat([df] * 3).assign(id=range(15))     # enough pull requests to reach the limit of 5
    big.to_csv(tmp_path / "big.csv", index=False)
    _llm_env(monkeypatch, server)
    server.handler.script = [BAD] * 40
    monkeypatch.setattr(sys, "argv", ["run_judge.py", "--out", str(tmp_path / "o"), "--runs", "0",
                                      "--aidev-pr", str(tmp_path / "big.csv"), "--sample", "20"])
    assert run_judge.main() == 2
    out = capsys.readouterr().out
    assert "all failed" in out and "model not found" in out
    assert len(server.handler.seen) == 10                 # 5 reviews x (1 try + 1 retry), then it stopped
    assert not (tmp_path / "o" / "judge_results.csv").exists()


def test_allow_fallback_continues_but_reports_zero_llm_reviews(monkeypatch, tmp_path, server, capsys):
    _llm_env(monkeypatch, server)
    server.handler.script = [BAD] * 20
    out = tmp_path / "o"
    monkeypatch.setattr(sys, "argv", ["run_judge.py", "--out", str(out), "--runs", "0", "--allow-fallback",
                                      "--aidev-pr", _write_text_table(tmp_path)])
    assert run_judge.main() == 0
    text = capsys.readouterr().out
    assert "WARNING: 4 of 4 reviews (100%) did NOT come from the LLM" in text
    assert "No review came from the LLM" in text
    ag = json.loads((out / "judge_agreement.json").read_text())
    assert ag["n"] == 0 and ag["n_fallback"] == 4 and ag["backend"] == "rule_based_fallback"


def test_agreement_is_computed_only_on_real_llm_reviews(monkeypatch, tmp_path, server):
    _llm_env(monkeypatch, server)
    server.handler.script = [GOOD] + [BAD] * 20           # first review works, the other three fail
    out = tmp_path / "o"
    monkeypatch.setattr(sys, "argv", ["run_judge.py", "--out", str(out), "--runs", "0",
                                      "--aidev-pr", _write_text_table(tmp_path)])
    assert run_judge.main() == 0
    ag = json.loads((out / "judge_agreement.json").read_text())
    assert ag["n"] == 1 and ag["n_fallback"] == 3 and ag["n_reviewed"] == 4 and ag["backend"] == "openai_compatible"
    with open(out / "judge_results.csv", encoding="utf-8") as f:
        backends = [r["backend"] for r in csv.DictReader(f)]
    assert sorted(backends) == ["openai_compatible"] + ["rule_based_fallback"] * 3
