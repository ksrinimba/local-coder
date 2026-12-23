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


def test_index_leaves_the_project_unchanged(run, make_project, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "GRAPH_DIR", tmp_path / "graphs")
    root = make_project({"a.py": "import os", "bad.py": "def ("})
    before = {path: path.read_bytes() for path in root.rglob("*")}
    assert run("--index", str(root)) == 0
    output = capsys.readouterr().out
    assert "2 added" in output and "Unparsed bad.py: SyntaxError" in output
    assert {path: path.read_bytes() for path in root.rglob("*")} == before


def test_index_reports_missing_and_empty_folders(run, make_project, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "GRAPH_DIR", tmp_path / "graphs")
    assert run("--index", str(tmp_path / "missing")) == 1
    assert "Folder not found" in capsys.readouterr().err
    assert run("--index", str(make_project({}))) == 1
    assert "No Python files" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (["--overview"], "1 Python file, 1 test file"),
        (["--uses", "low"], "Used indirectly by\n  top  through middle  a.py:3"),
        (["--uses", "low", "--depth", "1"], "Used directly by\n  middle  calls it  a.py:2"),
        (["--calls", "top"], "Uses directly\n  middle  calls  a.py:2"),
        (["--path", "top", "low"], "calls middle  (line 3; a.py:2)\n    calls low"),
        (["--path", "low", "top"], "the other way: --path a.py::top a.py::low"),
        (["--search", "middle"], "middle  a.py:2"),
    ],
)
def test_questions(run, make_project, tmp_path, monkeypatch, capsys, question, expected):
    monkeypatch.setattr(cli, "GRAPH_DIR", tmp_path / "graphs")
    source = "def low(): ...\ndef middle(): low()\ndef top(): middle()\n"
    root = make_project({"a.py": source, "test_a.py": "import a\ndef test_low(): a.low()"})
    # The model server is never contacted.
    monkeypatch.setattr(cli, "ModelClient", None)
    assert run("--project", str(root), *question) == 0
    assert expected in capsys.readouterr().out


def test_question_about_unknown_name(run, make_project, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "GRAPH_DIR", tmp_path / "graphs")
    root = make_project({"a.py": "def low(): ..."})
    assert run("--project", str(root), "--uses", "lwo") == 1
    assert "Did you mean: low" in capsys.readouterr().err
