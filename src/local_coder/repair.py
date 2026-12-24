"""The part of the interview that fixes failing tests."""

from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from local_coder import edits
from local_coder.console import Workspace
from local_coder.fixing import (
    PROBLEMS,
    make_tester,
    run_and_count,
    show_result,
    start_case,
)
from local_coder.prompts import Prompts
from local_coder.report import printable
from local_coder.testing import Result, Run
from local_coder.workflows.debug import Attempt, Case, Remark, Tester
from local_coder.workspace_copy import ChangeError, SavedChange, apply, undo

T = TypeVar("T")
MAX_MENU = 15  # failing tests to list; more are chosen by typing


def undo_change(saved: SavedChange, workspace: Workspace) -> None:
    try:
        undo(saved)
        print("Undone.\n")
    except ChangeError as exc:
        print(f"{exc}\n")
    workspace.refresh()


class Repair:
    """Run the tests, choose a failure, and work on it until the user is satisfied.

    Ctrl-C during the work goes back to the last menu. At a menu, it leaves the interview.
    """

    def __init__(self, prompts: Prompts, workspace: Workspace, home: Path):
        self.prompts = prompts
        self.workspace = workspace
        self.home = home

    def run(self) -> None:
        python: str | None = None
        while True:
            tester = before = None
            try:
                tester = make_tester(self.workspace, python, self.home, self.prompts.text)
                if tester is None:
                    return
                before = self._working(lambda tester=tester: run_and_count(tester))
            except PROBLEMS as exc:
                print(f"{printable(str(exc))}\n")
            if before and not before.failures:
                print("There is nothing to fix.\n")
                return
            action = self._work_through(tester, before) if before else self._after_problem()
            if action == "back":
                return
            python = None
            if action == "python" and not (python := self.prompts.text("Path of the Python:")):
                return

    def _after_problem(self) -> str:
        return self.prompts.select(
            "What next?",
            [
                ("Run the tests with another Python", "python"),
                ("Run the tests again", "again"),
                ("Go back", "back"),
            ],
        )

    @staticmethod
    def _working(work: Callable[[], T]) -> T | None:
        """Do something that takes a while. None if it is cancelled."""
        try:
            return work()
        except KeyboardInterrupt:
            print("\nCancelled.\n")
            return None

    def _work_through(self, tester: Tester, before: Run) -> str:
        """Fix one failure after another, until the tests have to run again."""
        while True:
            test = self._choose_test(before)
            if isinstance(test, str):
                return test
            try:
                self.workspace.refresh()  # the user may have edited files in the meantime
                case = self._working(
                    lambda test=test: start_case(
                        tester, before, test, self.workspace, self.prompts.text
                    )
                )
                found = self._working(case.solve) if case else None
            except PROBLEMS as exc:
                print(f"\n{printable(str(exc))}\n")
                continue
            if found and (action := self._discuss(case, found)):
                return action

    def _choose_test(self, before: Run) -> Result | str:
        failures = {item.id: item for item in before.failures}
        options: list[tuple[str, str]] = [(name, name) for name in failures]
        if len(options) > MAX_MENU:
            options = [("Choose one of them", "choose")]
        options += [
            ("Run the tests again", "again"),
            ("Run the tests with another Python", "python"),
            ("Go back", "back"),
        ]
        choice = self.prompts.select("Which failing test?", options)
        if choice == "choose":
            choice = self.prompts.pick("Which failing test?", list(failures))
            return failures[choice] if choice else self._choose_test(before)
        return failures.get(choice, choice)

    def _discuss(self, case: Case, found: Attempt) -> str | None:
        """Show a proposed fix until the user is done with it. Returns what to do next, if known."""
        show_result(found)
        remark = None
        while True:
            action = self._choose_action(case, found)
            if action == "apply":
                return self._apply(found)
            if action == "discard":
                print("Nothing was changed.\n")
                return None
            if action == "sent":
                print(f"\n{printable(case.prompt.messages[-1]['content'])}\n")
                continue
            if action == "remark":
                text = self.prompts.text("What is wrong with it, or what should it do?")
                if not text:
                    continue
                said = f"{remark.text}\n{text}" if remark else text
                remark = Remark(said, edits.diff(found.changes))
                work = lambda remark=remark: case.solve(remark)  # noqa: E731
            else:
                work = lambda limit=action, remark=remark: case.attempt(limit, remark)  # noqa: E731
            try:
                result = self._working(work)
            except PROBLEMS as exc:
                print(f"\n{printable(str(exc))}")
                result = None
            if result is None:
                print("The proposal before this one is kept.\n")
                continue
            show_result(result)
            if result.problem and found.problem is None:
                print("The proposal before this one, which works, is kept.")
            else:
                found = result

    def _choose_action(self, case: Case, found: Attempt) -> str | int:
        options: list[tuple[str, str | int]] = []
        if found.problem is None:
            names = ", ".join(change.path for change in found.changes)
            options.append((f"Apply it to {names}", "apply"))
        if found.thinking:  # 0 is no limit
            more = next((limit for limit in case.limits if limit > found.thinking), 0)
            time = "can take a minute" if more else "without a limit, can take minutes"
            options.append((f"Try again with more thinking ({time})", more))
        options += [
            ("Tell the model what is wrong", "remark"),
            ("Show what the model was sent", "sent"),
            ("Discard it", "discard"),
        ]
        print()
        return self.prompts.select("What next?", options)

    def _apply(self, found: Attempt) -> str | None:
        try:
            saved = apply(self.workspace.project, found.changes, self.home / "changes")
        except ChangeError as exc:
            print(f"{exc}\n")
            return "again"
        self.workspace.refresh()
        print("Applied.\n")
        choice = self.prompts.select(
            "What next?",
            [
                ("Fix another failing test", "again"),
                ("Undo it", "undo"),
                ("Done", "back"),
            ],
        )
        if choice == "undo":
            undo_change(saved, self.workspace)
            return "again"
        return choice
