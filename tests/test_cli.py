import pytest

from local_coder import cli
from local_coder.model import ModelClient, ModelInfo, ServerUnavailable

MODELS = [ModelInfo("idle", "idle", False), ModelInfo("coder", "coder", True, 16000, 32768)]


def unreachable(self, url):
    raise ServerUnavailable("Could not reach it")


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
    monkeypatch.setattr(ModelClient, "_get", unreachable)
    assert run("--project", str(root), *question) == 0
    assert expected in capsys.readouterr().out


def test_question_about_unknown_name(run, make_project, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "GRAPH_DIR", tmp_path / "graphs")
    root = make_project({"a.py": "def low(): ..."})
    assert run("--project", str(root), "--uses", "lwo") == 1
    assert "Did you mean: low" in capsys.readouterr().err


@pytest.fixture
def ask(run, make_project, tmp_path, monkeypatch):
    """Ask a typed question, giving these replies to the prompts."""
    monkeypatch.setattr(cli, "GRAPH_DIR", tmp_path / "graphs")
    monkeypatch.setattr(ModelClient, "_get", unreachable)
    root = make_project({"a.py": "def low(): ...\ndef middle(): low()\ndef top(): middle()\n"})

    def ask(question, *replies, terminal=True):
        left = list(replies)
        monkeypatch.setattr("sys.stdin.isatty", lambda: terminal, raising=False)
        monkeypatch.setattr("builtins.input", lambda prompt: left.pop(0))
        code = run("--project", str(root), "--ask", question)
        assert not left
        return code

    return ask


def test_ask_confirms_before_answering(ask, capsys):
    assert ask("who calls low?", "what", "") == 0
    output = capsys.readouterr().out
    assert "1  Who uses a.low, and what might break if it changes?" in output
    assert "middle  calls it  a.py:2" in output


def test_ask_can_be_declined(ask, capsys):
    assert ask("who calls low?", "m") == 1
    output = capsys.readouterr().out
    assert "needs the model" in output and "Used directly by" not in output


def test_ask_without_confirmation(ask, tmp_path, capsys):
    (tmp_path / "config.toml").write_text("[understand]\nconfirm_match = false")
    assert ask("where is low defined?") == 0
    assert "Where is a.low?\n\nlow  (a.py:1)" in capsys.readouterr().out


def test_ask_without_a_terminal(ask, monkeypatch, capsys):
    assert ask("who calls low?", terminal=False) == 0
    assert "Used directly by" in capsys.readouterr().out
    readings = [cli.Reading("overview", "")]
    monkeypatch.setattr(cli.meaning, "suggest", lambda *args: readings)
    assert ask("tell me what this lot is about", terminal=False) == 1  # never guesses
    assert "no terminal" in capsys.readouterr().out


def test_ask_offers_suggestions(ask, monkeypatch, capsys):
    readings = [cli.Reading("search", "x"), cli.Reading("overview", "")]
    monkeypatch.setattr(cli.meaning, "suggest", lambda *args: readings)
    assert ask("tell me what this lot is about", "2") == 0
    assert "1 Python file" in capsys.readouterr().out


def test_ask_says_when_a_model_is_needed(ask, monkeypatch, capsys):
    monkeypatch.setattr(cli.meaning, "suggest", None)  # not consulted for a clear case
    assert ask("why does low exist?") == 1
    assert "needs the model" in capsys.readouterr().out


def test_ask_without_the_embedding_model(ask, capsys):
    assert ask("tell me what this lot is about") == 1
    captured = capsys.readouterr()
    assert "needs the model" in captured.out
    assert "only checked for known wordings. Could not reach it" in captured.err


def test_ask_about_a_misspelt_name(ask, capsys):
    assert ask("who calls midle()?") == 1
    assert "Did you mean: middle" in capsys.readouterr().err


LISTED, COUNTED = "Tests that reach it\n  test_low", "Tests: reached from 1 place in test files"


@pytest.mark.parametrize(
    ("show_tests", "question", "listed"),
    [
        (False, ["--uses", "low"], False),
        (True, ["--uses", "low"], True),
        (False, ["--ask", "who calls low?"], False),
        (False, ["--ask", "which tests cover low?"], True),
        (False, ["--ask", "is low tested?"], True),
    ],
)
def test_show_tests(run, make_project, tmp_path, monkeypatch, capsys, show_tests, question, listed):
    monkeypatch.setattr(cli, "GRAPH_DIR", tmp_path / "graphs")
    monkeypatch.setattr(ModelClient, "_get", unreachable)
    settings = f"[understand]\nconfirm_match = false\nshow_tests = {str(show_tests).lower()}"
    (tmp_path / "config.toml").write_text(settings)
    root = make_project(
        {"a.py": "def low(): ...", "test_a.py": "import a\ndef test_low(): a.low()"}
    )
    assert run("--project", str(root), *question) == 0
    output = capsys.readouterr().out
    assert (LISTED in output) is listed
    assert (COUNTED in output) is not listed
    assert "No uses found outside tests." in output


@pytest.mark.parametrize(("text", "shown"), [("low", False), ("tests for low", True)])
def test_word_search_leaves_out_tests(
    run, make_project, tmp_path, monkeypatch, capsys, text, shown
):
    monkeypatch.setattr(cli, "GRAPH_DIR", tmp_path / "graphs")
    monkeypatch.setattr(ModelClient, "_get", unreachable)
    root = make_project(
        {"a.py": "def low(): ...", "test_a.py": "import a\ndef test_low(): a.low()"}
    )
    assert run("--project", str(root), "--search", text) == 0
    assert ("test_low" in capsys.readouterr().out) is shown
