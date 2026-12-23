import pytest

from local_coder import cli
from local_coder.model import ModelClient, ModelInfo, ServerUnavailable

MODELS = [ModelInfo("idle", "idle", False), ModelInfo("coder", "coder", True, 16000, 32768)]


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(ModelClient, "list_models", lambda self: MODELS)
    return lambda *args: cli.main(["--config", str(tmp_path / "config.toml"), *args])


def test_check_reports_model_and_context(run, capsys):
    assert run("--check", "--model", "coder") == 0
    output = capsys.readouterr().out
    assert "created" in output and "coder" in output and "16,000 tokens" in output


def test_check_lists_models_when_none_is_set(run, capsys):
    assert run("--check") == 1
    output = capsys.readouterr().out
    assert "model.name" in output
    assert output.index("coder (loaded") < output.index("idle (not loaded")


def test_check_rejects_output_limit_larger_than_context(run, capsys):
    assert run("--check", "--model", "coder", "--max-output-tokens", "16000") == 1
    assert "leaves no room" in capsys.readouterr().out


def test_check_reports_unreachable_server(run, monkeypatch, capsys):
    def fail(self):
        raise ServerUnavailable("Could not reach it")

    monkeypatch.setattr(ModelClient, "list_models", fail)
    assert run("--check") == 1
    assert "Could not reach it" in capsys.readouterr().out


def test_bad_flag_value_is_a_config_error(run, capsys):
    assert run("--check", "--base-url", "nonsense") == 2
    assert "server.base_url" in capsys.readouterr().err
