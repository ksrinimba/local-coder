import pytest

from local_coder import cli, meaning
from local_coder.intent import Reading
from local_coder.model import Chunk, ModelClient, ModelError, ModelInfo, ServerUnavailable

MODELS = [ModelInfo("idle", "idle", False), ModelInfo("coder", "coder", True, 16000, 32768)]


def unreachable(self, url):
    raise ServerUnavailable("Could not reach it")


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(ModelClient, "list_models", lambda self: MODELS)
    monkeypatch.setattr(ModelClient, "limits_thinking", lambda self: True)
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


def test_check_shows_that_output_is_limited_to_half_the_context(run, capsys):
    assert run("--check", "--model", "coder", "--max-output-tokens", "16000") == 0
    assert "8,000 tokens at most, half of the context" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (True, "Thinking 512 tokens at most\n"),
        (False, "WARNING: the model ignores this limit"),
        (None, "did not think"),
    ],
)
def test_check_tests_the_thinking_limit(run, monkeypatch, capsys, result, message):
    monkeypatch.setattr(ModelClient, "limits_thinking", lambda self: result)
    assert run("--check", "--model", "coder") == 0
    assert message in capsys.readouterr().out
    assert run("--check", "--model", "coder", "--max-thinking-tokens", "0") == 0
    assert "Thinking no limit" in capsys.readouterr().out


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


END = Chunk("end", finish_reason="stop")


@pytest.fixture
def answers(monkeypatch):
    """Let the model reply with these chunks. An exception is raised in its place."""

    def answers(*chunks):
        def stream(self, messages, max_tokens, schema, max_thinking):
            if schema:
                yield from (Chunk("text", '{"searches": []}'), END)
                return
            for chunk in chunks:
                if isinstance(chunk, Exception):
                    raise chunk
                yield chunk

        monkeypatch.setattr(ModelClient, "resolve", lambda self: MODELS[1])
        monkeypatch.setattr(ModelClient, "_stream", stream)

    return answers


def test_ask_confirms_before_answering(ask, capsys):
    assert ask("who calls low?", "what", "") == 0
    output = capsys.readouterr().out
    assert "1  Who uses a.low, and what might break if it changes?" in output
    assert "middle  calls it  a.py:2" in output


def test_ask_can_go_to_the_model_instead(ask, answers, capsys):
    answers(Chunk("text", "Because."), END)
    assert ask("who calls low?", "m") == 0
    output = capsys.readouterr().out
    assert "Because." in output and "Used directly by" not in output


def test_ask_without_confirmation(ask, tmp_path, capsys):
    (tmp_path / "config.toml").write_text("[understand]\nconfirm_match = false")
    assert ask("where is low defined?") == 0
    assert "Where is a.low?\n\nlow  (a.py:1)" in capsys.readouterr().out


def test_ask_without_a_terminal(ask, monkeypatch, capsys):
    assert ask("who calls low?", terminal=False) == 0
    assert "Used directly by" in capsys.readouterr().out
    readings = [Reading("overview", "")]
    monkeypatch.setattr(meaning, "suggest", lambda *args: readings)
    assert ask("tell me what this lot is about", terminal=False) == 1  # never guesses
    assert "no terminal" in capsys.readouterr().out


def test_ask_offers_suggestions(ask, monkeypatch, capsys):
    readings = [Reading("search", "x"), Reading("overview", "")]
    monkeypatch.setattr(meaning, "suggest", lambda *args: readings)
    assert ask("tell me what this lot is about", "2") == 0
    assert "1 Python file" in capsys.readouterr().out


def test_ask_says_when_the_model_is_used(ask, answers, monkeypatch, capsys):
    monkeypatch.setattr(meaning, "suggest", None)  # not consulted for a clear case
    answers(Chunk("thinking", "hmm"), Chunk("text", "See a.py:1"), Chunk("text", "."), END)
    assert ask("why does low exist?", "") == 0
    output = capsys.readouterr().out
    assert output.endswith("See a.py:1.\n") and "hmm" not in output


def test_ask_without_names_goes_to_the_model(ask, answers, monkeypatch, capsys):
    answers(Chunk("text", "Because."), END)
    assert ask("why is it like this?") == 0
    assert "matches no question about the code graph" in capsys.readouterr().out
    assert ask("model: why does low exist?") == 0  # no menu
    assert "Because." in capsys.readouterr().out
    assert ask("why does low exist?", terminal=False) == 0
    assert "Because." in capsys.readouterr().out


def test_show(ask, capsys):
    assert ask("show me the code of low", "") == 0
    assert "low  (a.py:1)" in capsys.readouterr().out


def test_explain_warns_about_wrong_references(ask, answers, capsys):
    answers(Chunk("text", "\x1b[31mSee a.py:77."), END)
    assert ask("why does low exist?", "") == 0
    output = capsys.readouterr().out
    assert "a.py:77: no such lines in that file" in output and "\x1b" not in output


def test_explain_reports_unfinished_answers(ask, answers, capsys):
    answers(Chunk("text", "Partly"), Chunk("end", finish_reason="length"))
    assert ask("why does low exist?", "") == 0
    assert "cut off" in capsys.readouterr().out
    answers(Chunk("text", "Partly"), ModelError("Lost the connection"))
    assert ask("why does low exist?", "") == 1
    captured = capsys.readouterr()
    assert "Partly" in captured.out and "incomplete" in captured.out
    assert "Lost the connection" in captured.err


def test_explain_adds_to_an_answer_from_the_graph(
    run, answers, make_project, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(cli, "GRAPH_DIR", tmp_path / "graphs")
    root = make_project({"a.py": "def low(): ...\ndef top(): low()"})
    answers(Chunk("text", "In words."), END)
    assert run("--project", str(root), "--uses", "low", "--explain") == 0
    output = capsys.readouterr().out
    assert output.index("Used directly by") < output.index("In words.")


def test_ask_without_the_embedding_model(ask, capsys):
    assert ask("tell me what this lot is about") == 1
    captured = capsys.readouterr()
    assert "No model is set" in captured.err
    assert "only checked for known wordings. Could not reach it" in captured.err


def test_ask_about_a_misspelt_name(ask, capsys):
    assert ask("who calls midle()?", "1") == 0
    assert "Who uses a.middle" in capsys.readouterr().out
    assert ask("who calls nothing_like_it()?") == 1
    assert "Nothing in the project is named" in capsys.readouterr().err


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
