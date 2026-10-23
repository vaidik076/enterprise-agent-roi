import json
import os
import sys

import pytest

import config.env as env
import run_judge
from tests.test_aidev_adapter import _write_text_table
from tests.test_llm_judge import review

NAMES = ["ANTHROPIC_API_KEY", "JUDGE_BASE_URL", "JUDGE_API_KEY", "JUDGE_MODEL", "MY_TEST_A", "MY_TEST_B", "MY_TEST_C"]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Start every test with none of these set, and restore afterwards whatever the code sets."""
    for n in NAMES:
        monkeypatch.setenv(n, "x")
        monkeypatch.delenv(n)


def test_parsing_rules(tmp_path):
    f = tmp_path / ".env"
    f.write_bytes("\ufeff# comment\nMY_TEST_A=plain\nexport MY_TEST_B = \"quoted value\" \nMY_TEST_C=\nnot a setting\n1BAD=x\n"
                  .encode("utf-8"))
    assert env.load_env(f) == ["MY_TEST_A", "MY_TEST_B"]          # BOM, comment, export, quotes all handled
    assert os.environ["MY_TEST_A"] == "plain" and os.environ["MY_TEST_B"] == "quoted value"
    assert "MY_TEST_C" not in os.environ                            # empty values are ignored


def test_real_environment_variables_win(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_TEST_A", "from-terminal")
    f = tmp_path / ".env"
    f.write_text("MY_TEST_A=from-file\nMY_TEST_B=b\n")
    assert env.load_env(f) == ["MY_TEST_B"] and os.environ["MY_TEST_A"] == "from-terminal"


def test_missing_file_is_fine(tmp_path):
    assert env.load_env(tmp_path / "nope.env") == []


def test_values_are_never_printed(tmp_path, capsys):
    f = tmp_path / ".env"
    f.write_text("MY_TEST_A=super-secret-value\n")
    names = env.load_env(f)
    assert "super-secret-value" not in capsys.readouterr().out and "super-secret-value" not in str(names)


def test_init_env_creates_once_and_never_overwrites(tmp_path):
    template = tmp_path / ".env.example"
    template.write_text("JUDGE_API_KEY=\n")
    target = tmp_path / ".env"
    assert "Created" in env.init_env(target, template) and target.read_text() == "JUDGE_API_KEY=\n"
    target.write_text("JUDGE_API_KEY=my-real-key\n")
    assert "already exists" in env.init_env(target, template)
    assert target.read_text() == "JUDGE_API_KEY=my-real-key\n"      # the user's key survived
    assert "missing" in env.init_env(tmp_path / "other", tmp_path / "no_template")


def test_the_shipped_template_has_no_secrets_and_the_secret_file_is_git_ignored():
    root = env.PROJECT_ROOT
    for line in (root / ".env.example").read_text().splitlines():
        item = env._parse_line(line)
        assert item is None, f"the template must not contain a filled-in value: {line}"
    ignored = (root / ".gitignore").read_text().splitlines()
    assert ".env" in ignored and ".env.*" in ignored and "!.env.example" in ignored and ".venv/" in ignored


def test_key_in_dot_env_reaches_the_model_call(tmp_path, monkeypatch, server, capsys):
    """.env -> environment -> backend -> HTTP request carrying the key, all through run_judge."""
    (tmp_path / ".env").write_text(
        f"JUDGE_BASE_URL={server.url}\nJUDGE_API_KEY=key-from-dotenv\nJUDGE_MODEL=test-model\n")
    monkeypatch.setattr(env, "PROJECT_ROOT", tmp_path)
    reply = (200, {"choices": [{"message": {"content": json.dumps(review(4))}}]})
    server.handler.script = [reply] * 4
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["run_judge.py", "--out", str(out), "--runs", "0",
                                      "--aidev-pr", _write_text_table(tmp_path)])
    assert run_judge.main() == 0
    printed = capsys.readouterr().out
    assert "Loaded settings from .env: JUDGE_BASE_URL, JUDGE_API_KEY, JUDGE_MODEL" in printed
    assert "key-from-dotenv" not in printed                                   # key never printed
    assert len(server.handler.seen) == 4
    assert all(r["headers"]["authorization"] == "Bearer key-from-dotenv" for r in server.handler.seen)
    assert all(r["body"]["model"] == "test-model" for r in server.handler.seen)
    assert "openai_compatible" in (out / "judge_results.csv").read_text()


def test_run_judge_init_env_flag(tmp_path, monkeypatch, capsys):
    (tmp_path / ".env.example").write_text("ANTHROPIC_API_KEY=\n")
    monkeypatch.setattr(env, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_judge.py", "--init-env"])
    assert run_judge.main() == 0 and (tmp_path / ".env").is_file()
    assert "Created" in capsys.readouterr().out


def test_list_models_uses_the_key_from_dot_env(tmp_path, monkeypatch, server, capsys):
    (tmp_path / ".env").write_text(f"JUDGE_BASE_URL={server.url}\nJUDGE_API_KEY=key-from-dotenv\n")
    monkeypatch.setattr(env, "PROJECT_ROOT", tmp_path)
    server.handler.script = [(200, {"data": [{"id": "b-model"}, {"id": "a-model"}]})]
    monkeypatch.setattr(sys, "argv", ["run_judge.py", "--list-models"])
    assert run_judge.main() == 0
    out = capsys.readouterr().out
    assert out.index("a-model") < out.index("b-model") and "key-from-dotenv" not in out
    sent = server.handler.seen[0]
    assert sent["path"] == "/models" and sent["body"] is None
    assert sent["headers"]["authorization"] == "Bearer key-from-dotenv"


def test_list_models_without_a_base_url_explains_itself(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(env, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["run_judge.py", "--list-models"])
    assert run_judge.main() == 2 and "JUDGE_BASE_URL" in capsys.readouterr().out
