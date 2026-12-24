import json
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from local_coder import cli, fixing
from local_coder.config import Config
from local_coder.console import Workspace
from local_coder.graph.indexer import refresh
from local_coder.graph.queries import CodeQueries
from local_coder.graph.store import CodeGraph
from local_coder.model import Chunk, FakeModelClient, ModelError
from local_coder.project import Project
from local_coder.testing import can_confine

PROJECT = {
    "shop.py": """
        RATE = 2

        class Line:
            count: int = 1

        def total(prices):
            return add(prices) * RATE

        def add(prices):
            return sum(prices) + 1

        def size(line: Line):
            return Line().count + 1

        def unused(): ...
        """,
    "tests/test_shop.py": """
        import pytest
        from shop import Line, add, size, total

        @pytest.fixture
        def prices(): return [1, 2]

        def test_total(prices): assert total(prices) == 6
        def test_add(): assert add([]) != 0
        def test_size(): assert size(Line()) == 1
        """,
}


def edit(search, new, cause="Off by one."):
    return f"{cause}\n\n<<<<<<< SEARCH\n{search}\n=======\n{new}\n>>>>>>> REPLACE"


BREAKS_ADD = edit("return sum(prices) + 1", "return sum(prices)")
GOOD = edit("return add(prices) * RATE", "return (add(prices) - 1) * RATE")
USELESS = edit("return add(prices) * RATE", "return add(prices) * RATE + 1")


@pytest.fixture
def fix(make_project, tmp_path, monkeypatch, capsys):
    """Run --fix with scripted model replies and typed answers."""
    monkeypatch.setattr(fixing, "can_confine", lambda: True)  # so that nothing extra is asked
    if not can_confine():  # e.g. when these tests are themselves confined
        monkeypatch.setattr("local_coder.testing.can_confine", lambda: True)
        monkeypatch.setattr("local_coder.testing._confine", lambda command, *_: command)
    root = make_project(PROJECT)
    project, graph = Project(root), CodeGraph()

    def run(name, replies=(), typed=("",), config=None, python=sys.executable):
        refresh(project, graph)
        client, answers = FakeModelClient(replies), list(typed)
        workspace = Workspace(
            project, CodeQueries(graph, project), client, config or Config(), None, graph
        )

        def ask(question):
            print(question)
            return answers.pop(0)

        status = fixing.fix_test(name, workspace, python, tmp_path / "home", ask)
        assert not answers, "not all answers were asked for"
        output = capsys.readouterr()
        return status, output.out, output.err, client.requests

    run.root, run.home = root, tmp_path / "home"
    return run


def source(fix):
    return (fix.root / "shop.py").read_text()


def test_fix_apply_and_undo(fix, capsys):
    before = source(fix)
    status, output, notes, requests = fix("total", [GOOD], ["y"])
    assert status == 0
    assert "3 tests, 2 failing" in output and "Off by one." in output
    assert "-    return add(prices) * RATE\n+    return (add(prices) - 1) * RATE" in output
    assert "1 other test still fails" in output and "\n  tests/test_shop.py::test_size" in output
    assert "This works" not in output
    assert "(add(prices) - 1)" in source(fix)
    assert requests[0]["max_thinking"] == 512

    assert fixing.undo_last(fix.root, fix.home, lambda _: "n") == 1
    assert source(fix) != before
    assert fixing.undo_last(fix.root, fix.home, lambda _: "y") == 0
    assert source(fix) == before
    assert fixing.undo_last(fix.root, fix.home, None) == 0
    assert "no change to undo" in capsys.readouterr().out


def test_the_prompt_has_the_code_that_ran(fix):
    prompt = fix("total", [GOOD], ["n"])[-1][0]["messages"][1]["content"]
    for text in (
        "def test_total(prices)",
        "def prices()",
        "assert 8 == 6",
        "def total(",
        "def add(",
    ):
        assert text in prompt
    assert "RATE = 2" in prompt  # the trace does not show constants
    assert "unused" not in prompt and "def size" not in prompt
    prompt = fix("size", [edit("+ 1", "", "?")] * 2, [])[-1][0]["messages"][1]["content"]
    assert "count: int = 1" in prompt  # nor classes without __init__


def test_nothing_changes_without_a_yes(fix):
    before = source(fix)
    status, output, *_ = fix("total", [GOOD], ["n"])
    assert status == 0 and "Nothing was changed" in output
    assert source(fix) == before and not (fix.home / "changes").exists()


def test_the_second_try_starts_afresh_with_more_thinking(fix):
    status, _, notes, requests = fix("total", [USELESS, GOOD], ["n"])
    assert status == 0
    assert "This did not work: The test still fails" in notes
    assert [request["max_thinking"] for request in requests] == [512, 2048]
    assert requests[0]["messages"] == requests[1]["messages"]


def test_a_fix_that_breaks_another_test_is_not_offered(fix):
    before = source(fix)
    status, output, *_ = fix("total", [USELESS, BREAKS_ADD], [])
    assert status == 1
    assert (
        "NOT WORKING" in output and "passed before now fail: tests/test_shop.py::test_add" in output
    )
    assert "This works" not in output and source(fix) == before


def test_a_tested_fix_is_shown_rather_than_an_unusable_one(fix):
    _, output, *_ = fix("total", [USELESS, "I do not know."], [])
    assert "+    return add(prices) * RATE + 1" in output and "The test still fails" in output
    _, output, *_ = fix("total", ["No idea.", "I do not know."], [])
    assert "proposed no change" in output


@pytest.mark.parametrize(
    ("search", "new", "problem"),
    [
        ("== 6", "== 8", "found nowhere"),  # tests are shown, but cannot be changed
        ("return add(prices) * RATE", "return (", "not valid Python"),
    ],
)
def test_changes_that_cannot_be_made(fix, search, new, problem):
    status, output, *_ = fix("total", [edit(search, new)] * 2, [])
    assert status == 1 and problem in output


def test_model_problems(fix):
    cut_off = [Chunk("text", GOOD), Chunk("end", finish_reason="length")]
    status, output, *_ = fix("total", [cut_off, cut_off], [])
    assert status == 1 and "cut off" in output

    def fail(*_):
        raise ModelError("Could not reach LM Studio")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(FakeModelClient, "_stream", fail)
        status, _, errors, _ = fix("total", [], [])
    assert status == 1 and "Could not reach LM Studio" in errors


def test_choosing_a_test(fix):
    status, output, *_ = fix("", [], [""])
    assert status == 1 and "1  tests/test_shop.py::test_total" in output
    _, output, *_ = fix("", [GOOD], ["7", "1", "n"])
    assert "Fixing tests/test_shop.py::test_total" in output
    assert "No failing test has 'nothing'" in fix("nothing", [], [])[2]
    assert "does not fail" in fix("tests/test_shop.py::test_add", [], [])[2]


def test_failures_that_cannot_be_fixed(fix):
    test = fix.root / "tests/test_shop.py"
    test.write_text("import missing\n")
    assert "could not be imported" in fix("", [], [])[2]
    test.write_text("seen = []\ndef test_a(): seen.append(1)\ndef test_b(): assert not seen\n")
    assert "only fails together" in fix("", [], [])[2]
    test.write_text("def test_a(): assert 0\n")
    assert "ran no code of the project" in fix("", [], [])[2]
    test.write_text("def test_a(): pass\n")
    status, output, *_ = fix("", [], [])
    assert status == 0 and "nothing to fix" in output
    test.write_text("import os\ndef test_a(): os._exit(3)\n")
    status, _, errors, _ = fix("", [], [])
    assert status == 1 and "stopped unexpectedly" in errors


def test_code_that_does_not_fit_is_outlined(fix):
    config = replace(Config(), changes=replace(Config().changes, max_prompt_tokens=430))
    long = "\n".join(f"    x{number} = {number}" for number in range(300))
    (fix.root / "shop.py").write_text(
        source(fix).replace("def total(prices):\n", f"def total(prices):\n{long}\n")
    )
    _, _, notes, requests = fix("total", [GOOD], ["n"], config)
    prompt = requests[0]["messages"][1]["content"]
    assert "1 did not fit" in notes and "x299" not in prompt
    assert "def add(prices):" in prompt and "outline only" in prompt


def test_without_confinement_every_change_needs_approval(fix, monkeypatch):
    monkeypatch.setattr(fixing, "can_confine", lambda: False)
    status, output, _, requests = fix("total", [], ["n"])
    assert status == 1 and "WARNING" in output and not requests
    status, output, *_ = fix("total", [GOOD, GOOD], ["y", "n", "n"])
    assert status == 1 and "you did not approve it" in output
    assert output.index("+    return (add") < output.index("Run the tests with this change?")
    assert fix("total", [GOOD], ["y", "y", "n"])[0] == 0


def test_the_python_is_asked_for_once(fix):
    file = fix.home / "test-pythons.json"
    status, output, *_ = fix("total", [GOOD], ["", "n"], python=None)
    assert status == 0 and f"{sys.executable} -m pytest" in output
    assert json.loads(file.read_text()) == {str(fix.root.resolve()): sys.executable}
    assert "-m pytest" not in fix("total", [GOOD], ["n"], python=None)[1]
    assert "Not a Python program" in fix("total", [], [], python="missing")[2]
    file.write_text("damaged")
    assert "Not a Python program" in fix("total", [], ["missing"], python=None)[2]
    assert "Add --test-python" in fix("total", [], [None], python=None)[2]


@pytest.fixture
def command(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "HOME", tmp_path / "home")
    return lambda *args: cli.main(["--config", str(tmp_path / "config.toml"), *args])


def test_commands(command, make_project, monkeypatch, capsys):
    root = make_project(PROJECT)
    calls = []

    @contextmanager
    def workspace(folder, config, graphs):
        yield folder

    monkeypatch.setattr(cli, "open_workspace", workspace)
    monkeypatch.setattr(cli, "fix_test", lambda *args: calls.append(args) or 0)
    assert command("--project", str(root), "--fix") == 0
    assert command("--project", str(root), "--fix", "total", "--test-python", "p") == 0
    home = cli.HOME
    assert calls == [("", Path(root), None, home), ("total", Path(root), "p", home)]
    assert command("--project", str(root), "--undo") == 0
    assert "no change to undo" in capsys.readouterr().out

    def cancel(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "fix_test", cancel)
    assert command("--project", str(root), "--fix") == 130
    assert "Nothing was changed" in capsys.readouterr().err
    assert command("--project", str(root / "missing"), "--undo") == 1


def test_works_is_only_said_when_all_tests_pass(fix):
    test = fix.root / "tests/test_shop.py"
    test.write_text(test.read_text().replace("size(Line()) == 1", "size(Line()) == 2"))
    output = fix("total", [GOOD], ["n"])[1]
    assert "This works: all tests pass." in output and "still fail" not in output
