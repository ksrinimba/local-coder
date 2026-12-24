import sys

import pytest
from test_fixing import BREAKS_ADD, GOOD, PROJECT, USELESS, edit
from test_interview import ScriptedPrompts

from local_coder import fixing
from local_coder.config import Config
from local_coder.interview import Interview
from local_coder.model import Chunk, ModelClient, ModelInfo, ServerUnavailable
from local_coder.testing import can_confine

OTHER = edit("    return add(prices) * RATE", "    return RATE * (add(prices) - 1)", "Another way.")
TOTAL = "tests/test_shop.py::test_total"
SIZE = "tests/test_shop.py::test_size"
START = ("Fix a failing", "")  # Enter: use the suggested Python


@pytest.fixture
def repair(make_project, tmp_path, monkeypatch):
    """Run the interview with prepared answers and model replies. An exception is raised."""
    monkeypatch.setattr(fixing, "can_confine", lambda: True)
    if not can_confine():
        monkeypatch.setattr("local_coder.testing.can_confine", lambda: True)
        monkeypatch.setattr("local_coder.testing._confine", lambda command, *_: command)
    root = make_project(PROJECT)

    def run(*replies, model=()):
        left, requests = list(model), []

        def stream(self, messages, max_tokens, schema, max_thinking):
            requests.append((messages[-1]["content"], max_thinking))
            reply = left.pop(0)
            if isinstance(reply, BaseException):
                raise reply
            yield Chunk("text", reply)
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
        Interview(prompts, Config(), *folders).run(root)
        assert not prompts.replies and not left
        return prompts.offered, requests

    run.file = root / "shop.py"
    run.root = root
    return run


def test_fix_apply_and_undo(repair, capsys):
    before = repair.file.read_text()
    offered, _ = repair(
        *START, TOTAL, "Apply it to shop.py", "Fix another", "Go back",
        "Undo the fix to shop.py (just now)", "Quit", model=[GOOD],
    )  # fmt: skip
    output = capsys.readouterr().out
    assert "3 tests, 2 failing" in output and "3 tests, 1 failing" in output
    assert "This fixes the chosen test" in output and "Applied." in output and "Undone." in output
    assert offered[1][:2] == [TOTAL, SIZE]
    assert repair.file.read_text() == before
    assert not any(label.startswith("Undo") for label in offered[-1])


def test_later_questions_see_the_changed_code(repair, capsys):
    source = repair.file.read_text()
    show = ("About a function", "total", "Show its code", "Ask something new")
    repair(*START, TOTAL, "Apply", "Done", *show, "Undo the fix", *show, "Quit", model=[GOOD])
    shown = capsys.readouterr().out.split("Applied.")[1].split("Undone.")
    assert "(add(prices) - 1) * RATE" in shown[0]
    assert "- 1" not in shown[1] and "add(prices) * RATE" in shown[1]
    assert repair.file.read_text() == source


def test_undo_directly_after_applying(repair):
    before = repair.file.read_text()
    offered, _ = repair(*START, TOTAL, "Apply", "Undo it", "Go back", "Quit", model=[GOOD])
    assert repair.file.read_text() == before
    assert TOTAL in offered[-2]  # the tests ran again


def test_undo_is_not_offered_after_later_edits(repair):
    repair(*START, TOTAL, "Apply", "Done", "Quit", model=[GOOD])
    repair.file.write_text(repair.file.read_text() + "# by the user\n")
    offered, _ = repair("Quit")
    assert not any(label.startswith("Undo") for label in offered[0])


def test_more_thinking(repair):
    offered, requests = repair(
        *START, TOTAL, "Try again with more thinking (can take a minute)",
        "Try again with more thinking (without a limit", "Discard", "Go back", "Quit",
        model=[GOOD, OTHER, GOOD],
    )  # fmt: skip
    assert [limit for _, limit in requests] == [512, 2048, 0]
    assert not any("more thinking" in label for label in offered[-3])


def test_remarks_reach_the_model(repair, capsys):
    _, requests = repair(
        *START, TOTAL, "Tell the model", "Multiply first.", "Tell the model", "Keep it short.",
        "Tell the model", "", "Discard", "Go back", "Quit", model=[GOOD, OTHER, GOOD],
    )  # fmt: skip
    first, second, third = (text for text, _ in requests)
    assert second.startswith(first.partition("# Task")[0])
    assert "+    return (add(prices) - 1) * RATE" in second and "Multiply first." in second
    assert "+    return RATE * (add(prices) - 1)" in third
    assert "Multiply first.\nKeep it short." in third
    assert "Another way." in capsys.readouterr().out


def test_a_working_proposal_is_kept(repair, capsys):
    repair(
        *START, TOTAL, "Try again", "Try again", "Apply", "Done", "Quit",
        model=[GOOD, BREAKS_ADD, KeyboardInterrupt()],
    )  # fmt: skip
    output = capsys.readouterr().out
    assert "which works, is kept" in output and "Cancelled." in output
    assert "(add(prices) - 1) * RATE" in repair.file.read_text()


def test_a_fix_that_does_not_work_cannot_be_applied(repair, capsys):
    before = repair.file.read_text()
    offered, _ = repair(
        *START, TOTAL, "Show what the model", "Discard", "Go back", "Quit", model=[USELESS] * 2
    )
    assert "NOT WORKING" in (output := capsys.readouterr().out)
    assert "# Code that the test ran" in output and "Nothing was changed" in output
    assert not any(label.startswith("Apply") for menu in offered for label in menu)
    assert repair.file.read_text() == before


def test_an_edit_in_the_meantime_is_kept(repair, monkeypatch, capsys):
    real = ScriptedPrompts.select

    def select(self, message, options):
        if options[0][1] == "apply":
            repair.file.write_text("# by the user\n")
        return real(self, message, options)

    monkeypatch.setattr(ScriptedPrompts, "select", select)
    repair(*START, TOTAL, "Apply", "Go back", "Quit", model=[GOOD])
    assert "Nothing was applied" in capsys.readouterr().out
    assert repair.file.read_text() == "# by the user\n"


def test_cancelling_and_errors_return_to_the_menu(repair, capsys):
    before = repair.file.read_text()
    repair(*START, TOTAL, "Go back", "Quit", model=[KeyboardInterrupt()])
    assert "Cancelled." in capsys.readouterr().out
    assert repair.file.read_text() == before


def test_without_a_server(repair, capsys):
    repair(*START, TOTAL, "Go back", "Quit")
    assert "Could not reach it" in capsys.readouterr().out


def test_another_python(repair, tmp_path, capsys):
    wrong = tmp_path / "python"
    wrong.write_text("#!/bin/sh\necho No module named pytest\nexit 1\n")
    wrong.chmod(0o755)
    repair(
        "Fix a failing", str(wrong), "Run the tests with another", "missing",
        "Run the tests with another", sys.executable, "Run the tests again", "Go back", "Quit",
    )  # fmt: skip
    output = capsys.readouterr().out
    assert "pytest is not installed" in output and "Not a Python program: missing" in output
    assert output.count("3 tests, 2 failing") == 2  # the choice was remembered


def test_nothing_to_fix_and_many_failures(repair, capsys):
    test = repair.root / "tests/test_shop.py"
    test.write_text("def test_a(): pass\n")
    repair(*START, "Quit")
    assert "nothing to fix" in capsys.readouterr().out
    test.write_text("".join(f"def test_{number}(): assert 0\n" for number in range(20)))
    offered, _ = repair(
        "Fix a failing", "Choose one", "", "Choose one", "tests/test_shop.py::test_7",
        "Go back", "Quit", model=[],
    )  # fmt: skip
    assert len(offered[2]) == 20
