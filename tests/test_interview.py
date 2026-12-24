import json
import os

import pytest

from local_coder import cli
from local_coder.config import Config
from local_coder.interview import Interview
from local_coder.model import Chunk, ModelClient, ModelError, ModelInfo, ServerUnavailable
from local_coder.session import Session, Turn, saved_sessions

PROJECT = {
    "app.py": """
        def low(): return 1
        def middle(): return low()
        def top(): return middle()
        class Box:
            def save(self): ...
            @property
            def size(self): ...
            @size.setter
            def size(self, value): ...
        """,
    "other.py": "def low(): ...",
    "test_app.py": "import app\ndef test_low(): app.low()",
}


class ScriptedPrompts:
    """Gives prepared replies. A menu reply is the start of an option's label."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.offered = []

    def _next(self):
        reply = self.replies.pop(0)
        if reply is KeyboardInterrupt:
            raise KeyboardInterrupt
        return reply

    def select(self, message, options):
        self.offered.append([label for label, _ in options])
        reply = self._next()
        found = [value for label, value in options if label.startswith(reply)]
        assert len(found) == 1, f"{reply!r} is not one of {self.offered[-1]}"
        return found[0]

    def text(self, message):
        return self._next()

    def pick(self, message, names):
        self.offered.append(list(names))
        reply = self._next()
        assert reply in ("", *names)
        return reply


@pytest.fixture
def talk(make_project, tmp_path, monkeypatch):
    """Run the interview. Model replies are lists of chunks; an exception is raised."""
    root = make_project(PROJECT)
    monkeypatch.chdir(root)
    requests, limits = [], []

    def talk(*replies, model=(), folder=root):
        left = [list(chunks) for chunks in model]

        def stream(self, messages, max_tokens, schema, max_thinking):
            if schema:
                yield from (Chunk("text", '{"searches": []}'), Chunk("end", finish_reason="stop"))
                return
            requests.append(messages[1]["content"])
            limits.append(max_thinking)
            for chunk in left.pop(0):
                if isinstance(chunk, BaseException):
                    raise chunk
                yield Chunk("text", chunk) if isinstance(chunk, str) else chunk
            yield Chunk("end", finish_reason="stop")

        def unreachable(self, url):
            raise ServerUnavailable("Could not reach it")

        monkeypatch.setattr(ModelClient, "_get", unreachable)
        if model:
            info = ModelInfo("coder", "coder", True, 32_000)
            monkeypatch.setattr(ModelClient, "resolve", lambda self: info)
            monkeypatch.setattr(ModelClient, "_stream", stream)
        prompts = ScriptedPrompts(*replies)
        folders = [tmp_path / name for name in ("graphs", "sessions", "home")]
        Interview(prompts, Config(), *folders).run(folder)
        assert not prompts.replies and not left
        return prompts

    talk.requests = requests
    talk.limits = limits
    talk.root = root
    talk.sessions = tmp_path / "sessions"
    return talk


def test_graph_questions_work_without_a_server(talk, capsys):
    talk("About a function", "app.py::low", "Who uses it", "Ask something new",
         "About a function", "top", "How does it reach", "app.py::low", "Ask something new",
         "About a file", "app.py", "What does it call", "Ask something new",
         "Overview", "Quit")  # fmt: skip
    output = capsys.readouterr().out
    assert "middle  calls it  app.py:2" in output
    assert "calls low  (line 2; app.py:1)" in output
    assert "2 Python files, 1 test file" in output
    [session] = saved_sessions(talk.sessions)
    assert [turn.intent for turn in session.turns] == ["uses", "path", "calls", "overview"]


def test_names_offered(talk):
    prompts = talk("About a function", "", "About a file", "", "Quit")
    # `low` is defined in two files, `size` twice in one class, and tests are left out.
    names = ["app.py::low", "Box", "Box.save", "Box.size", "middle", "other.py::low", "top"]
    assert prompts.offered[1] == names
    assert prompts.offered[3] == ["app.py", "other.py"]


def test_getter_and_setter_are_chosen_together(talk, capsys):
    talk("About a function", "Box.size", "What does it call", "Quit")
    assert capsys.readouterr().out.count("Box.size  (app.py:") == 2


def test_how_does_it_work_goes_to_the_model(talk, capsys):
    talk("About a function", "top", "How does it work", "Quit", model=[["It calls middle."]])
    assert "It calls middle." in capsys.readouterr().out
    assert "def top(): return middle()" in talk.requests[0]
    assert "How does app.top work?" in talk.requests[0]


def test_follow_up_knows_the_conversation(talk):
    talk("Ask in your own", "why does middle exist?", "Ask the model",
         "Ask a follow-up", "and is that good?", "Quit",
         model=[["To call low."], ["Yes."]])  # fmt: skip
    first, second = talk.requests
    assert "Earlier in this conversation" not in first
    assert "Question: why does middle exist?\nAnswer: To call low." in second
    assert "def middle()" in second and second.endswith("and is that good?")


def test_follow_up_on_a_graph_answer_keeps_its_code(talk):
    talk("About a function", "Box.save", "Who uses it", "Ask a follow-up",
         "should it be public?", "Quit", model=[["Maybe."]])  # fmt: skip
    assert "def save(self): ..." in talk.requests[0]


def test_follow_up_answered_by_the_graph(talk, capsys):
    talk("Overview", "Ask a follow-up", "who calls middle?", "Who uses app.middle", "Quit")
    assert "top  calls it" in capsys.readouterr().out


def test_follow_up_that_names_code_gets_suggestions(talk, capsys):
    prompts = talk("Overview", "Ask a follow-up", "what about Box methods, then",
                   "Who calls the methods of app.Box", "Quit")  # fmt: skip
    assert prompts.offered[-2][-1] == "Ask the model instead (slower)"
    assert "No uses found outside tests: save, size" in capsys.readouterr().out


def test_it_means_the_code_of_the_last_question(talk, capsys):
    talk("About a function", "middle", "What does it call", "Ask a follow-up", "who calls it?",
         "Who uses app.middle", "Ask a follow-up", "show it", "Show the code of app.middle",
         "Ask a follow-up", "is it good?", "Ask a follow-up", "and who calls it?",
         "Who uses app.middle", "Quit", model=[["Yes."]])  # fmt: skip
    assert "def middle(): return low()" in capsys.readouterr().out
    assert talk.requests[0].endswith("is it good?")


def test_shown_code_is_not_saved(talk, capsys):
    talk("About a function", "Box.save", "Show its code", "Quit")
    assert "def save(self): ..." in capsys.readouterr().out
    [session] = saved_sessions(talk.sessions)
    assert session.turns[0].answer == "Box.save  (app.py:5)"


def test_explain_a_graph_answer(talk):
    prompts = talk("About a function", "middle", "Who uses it", "Let the model explain", "Quit",
                   model=[["Only top."]])  # fmt: skip
    assert "Used directly by" in talk.requests[0]
    assert "Let the model explain this" not in prompts.offered[-1]


def test_failed_answer_can_be_tried_again(talk, capsys):
    talk("Ask in your own", "why does top exist?", "Ask the model", "Try again", "Quit",
         model=[["Half", ModelError("Lost it")], ["Whole."]])  # fmt: skip
    output = capsys.readouterr().out
    assert "[This answer is incomplete.]" in output and "Whole." in output
    [session] = saved_sessions(talk.sessions)
    assert [(turn.answer, turn.complete) for turn in session.turns] == [("Whole.", True)]
    assert "Half" not in talk.requests[1]


def test_think_longer_replaces_the_answer(talk):
    prompts = talk("Ask in your own", "why does top exist?", "Ask the model", "Think longer",
                   "Quit", model=[["Quick."], ["Thorough."]])  # fmt: skip
    assert talk.limits == [512, 0]
    assert talk.requests[0] == talk.requests[1]
    [session] = saved_sessions(talk.sessions)
    assert [turn.answer for turn in session.turns] == ["Thorough."]
    assert not any(label.startswith("Think longer") for label in prompts.offered[-1])


def test_think_longer_keeps_the_answer_if_cancelled(talk, capsys):
    talk("Ask in your own", "why does top exist?", "Ask the model", "Think longer", "Quit",
         model=[["Quick."], ["Half", KeyboardInterrupt()]])  # fmt: skip
    assert "The answer before this one is kept." in capsys.readouterr().out
    [session] = saved_sessions(talk.sessions)
    assert [(turn.answer, turn.complete) for turn in session.turns] == [("Quick.", True)]


def test_only_follow_ups_are_repeated_with_the_conversation(talk):
    talk("Ask in your own", "why does low exist?", "Ask the model",
         "Ask something new", "Ask in your own", "why does top exist?", "Ask the model",
         "Think longer", "Ask a follow-up", "is it good?", "Think longer", "Quit",
         model=[["A"], ["B"], ["C"], ["D"], ["E"]])  # fmt: skip
    earlier = ["Earlier in this conversation" in request for request in talk.requests]
    assert earlier == [False, False, False, True, True]
    assert talk.requests[3] == talk.requests[4]


def test_cancelling_an_answer_returns_to_the_menu(talk, capsys):
    talk(
        "Ask in your own",
        "why does top exist?",
        "Ask the model",
        "Quit",
        model=[["Half", KeyboardInterrupt()]],
    )
    assert "Cancelled." in capsys.readouterr().err


def test_server_down_still_offers_other_questions(talk, capsys):
    talk(
        "Ask in your own",
        "why does top exist?",
        "Ask the model",
        "Ask something new",
        "Overview",
        "Quit",
    )
    captured = capsys.readouterr()
    assert "No model is set" in captured.err or "Could not reach it" in captured.err
    assert "2 Python files" in captured.out


def test_misspelt_and_empty_questions_return_to_the_menu(talk, capsys):
    talk("Ask in your own", "who calls xyz()?", "Ask in your own", "", "Quit")
    assert "Nothing in the project is named 'xyz'" in capsys.readouterr().out
    assert saved_sessions(talk.sessions) == []


def test_ctrl_c_at_a_menu_leaves(talk):
    with pytest.raises(KeyboardInterrupt):
        talk(KeyboardInterrupt)


def test_choosing_and_resuming_projects(talk, make_project, tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    prompts = talk("Current folder", "Overview", "Choose another", "Enter a path", str(empty),
                   "Enter a path", str(tmp_path / "missing"), "Quit", folder=None)  # fmt: skip
    output = capsys.readouterr().out
    assert "No Python files found" in output and "Folder not found" in output
    assert prompts.offered[0][0].startswith("Current folder")
    assert prompts.offered[3][0].startswith("Resume project: What is in this project")

    os.chdir(tmp_path)
    capsys.readouterr()
    prompts = talk("Resume", "Ask something new", "Quit", folder=None)
    assert prompts.offered[0][2] == f"Recent: {talk.root}"
    assert "2 Python files" in capsys.readouterr().out  # the last answer is shown again
    assert len(saved_sessions(talk.sessions)) == 1


def test_resuming_after_the_code_changed(talk, capsys):
    talk("About a function", "middle", "Who uses it", "Quit")
    (talk.root / "app.py").write_text("def other(): ...")
    talk("Resume", "Let the model explain", "Quit", folder=None)
    assert "no longer exists" in capsys.readouterr().out


def test_the_project_is_unchanged(talk):
    def contents():
        return {path: path.read_bytes() for path in talk.root.rglob("*") if path.is_file()}

    before = contents()
    talk("Overview", "Ask a follow-up", "why?", "Quit", model=[["Because."]])
    assert contents() == before


def test_sessions_are_private_and_damaged_ones_are_skipped(tmp_path):
    folder = tmp_path / "sessions"
    session = Session.new(folder, tmp_path)
    session.turns.append(Turn("q", "open", "q", [], "answer \ud800", True))
    session.save()
    assert session.path.stat().st_mode & 0o077 == 0 and folder.stat().st_mode & 0o077 == 0
    (folder / "bad.json").write_text("{")
    (folder / "old.json").write_text(json.dumps({"version": 0}))
    (folder / "odd.json").write_text("[]")
    assert [item.path for item in saved_sessions(folder)] == [session.path]
    assert not list(folder.glob("*.tmp"))


def test_interview_needs_a_terminal(tmp_path, capsys):
    assert cli.main(["--config", str(tmp_path / "config.toml")]) == 2
    assert "needs a terminal" in capsys.readouterr().err
