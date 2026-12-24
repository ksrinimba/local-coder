"""Fix a failing test from the terminal: ask, show progress and results, apply and undo."""

import json
import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

from rich.console import Console
from rich.syntax import Syntax

from local_coder import edits
from local_coder.console import Workspace, show_note, show_status
from local_coder.model import ModelError
from local_coder.project import Project
from local_coder.report import printable
from local_coder.testing import Result, Run, RunError, can_confine, find_python
from local_coder.workflows.debug import Attempt, Case, DebugError, Tester, open_case, run_all
from local_coder.workspace_copy import (
    ChangeError,
    SavedChange,
    apply,
    is_applied,
    saved_changes,
    undo,
)

MAX_LISTED = 20

# Shows a question and returns what was typed, or None if there is no terminal.
Ask = Callable[[str], str | None]


class FixError(Exception):
    """Something the user has to change first."""


# Everything that can go wrong while fixing, with a message for the user.
PROBLEMS = (FixError, DebugError, RunError, ChangeError, ModelError, OSError)


def ask_in_terminal(question: str) -> str | None:
    return input(question).strip() if sys.stdin.isatty() else None


def _yes(question: str, ask: Ask) -> bool:
    return (ask(f"{question} [y/N]: ") or "").lower() in ("y", "yes")


# Which Python runs the tests. It is saved outside the project, which could otherwise choose what
# runs on this computer.


def _saved_pythons(file: Path) -> dict[str, str]:
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
        return {str(key): str(value) for key, value in data.items()}
    except (OSError, ValueError, AttributeError):
        return {}


def _save_python(project: Project, python: Path, file: Path) -> None:
    data = {**_saved_pythons(file), str(project.root): str(python)}
    file.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=file.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=1)
        os.replace(temporary, file)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _usable(text: str) -> Path:
    # Not resolved: the python in an environment is a link, and following it leaves the environment.
    python = Path(os.path.abspath(Path(text).expanduser()))
    if not python.is_file() or not os.access(python, os.X_OK):
        raise FixError(f"Not a Python program: {text}")
    return python


def choose_python(project: Project, given: str | None, file: Path, ask: Ask) -> Path:
    """The Python to run the tests with. Asks once for each project."""
    if given:
        python = _usable(given)
    else:
        saved = _saved_pythons(file).get(str(project.root))
        if saved and os.access(saved, os.X_OK):
            return Path(saved)
        suggested = find_python(project) or Path(sys.executable)
        kind = "the project's environment" if find_python(project) else "local-coder's own"
        print(
            f"The tests will be run in a temporary copy of the project, with this Python "
            f"({kind}):\n\n  {suggested} -m pytest\n"
        )
        typed = ask("Press Enter to use it, or type the path of another Python: ")
        if typed is None:
            raise FixError(
                "There is no terminal to confirm this in. Add --test-python with the path of the "
                "Python to use."
            )
        python = _usable(typed) if typed else suggested
    _save_python(project, python, file)
    return python


# Fixing


def fix_test(
    name: str, workspace: Workspace, python: str | None, home: Path, ask: Ask = ask_in_terminal
) -> int:
    """Find a fix for a failing test, and apply it if the user agrees. Returns an exit status."""
    try:
        return _fix_test(name, workspace, python, home, ask)
    except PROBLEMS as exc:
        print(printable(str(exc)), file=sys.stderr)
        return 1


def make_tester(workspace: Workspace, python: str | None, home: Path, ask: Ask) -> Tester | None:
    """Settle how to run the project's tests. None if the user does not agree."""
    chosen = choose_python(workspace.project, python, home / "test-pythons.json", ask)
    confined = can_confine()
    if not confined:
        print(
            "WARNING: the tests cannot be confined here, so they can change any of your files and "
            "use the network. You will be asked before any code from the model runs."
        )
        if not _yes("Run the project's tests like this?", ask):
            return None
    return Tester(
        workspace.project, chosen, workspace.config.changes.test_timeout_seconds, confined
    )


def run_and_count(tester: Tester) -> Run:
    show_note("Running all tests in a copy of the project")
    run = run_all(tester)
    if run.problem:
        print(printable(run.output[-3000:]))
        raise FixError(run.problem)
    print(f"{len(run.results):,} tests, {len(run.failures):,} failing\n")
    return run


def start_case(tester: Tester, before: Run, test: Result, workspace: Workspace, ask: Ask) -> Case:
    def approve(proposed: Attempt) -> bool:
        show_change(proposed)
        return _yes("\nRun the tests with this change?", ask)

    print(f"Fixing {printable(test.id)}")
    return open_case(
        tester, before, test, workspace.queries, workspace.client, workspace.config,
        show_note, show_status, approve,
    )  # fmt: skip


def _fix_test(name: str, workspace: Workspace, python: str | None, home: Path, ask: Ask) -> int:
    tester = make_tester(workspace, python, home, ask)
    if tester is None:
        return 1
    before = run_and_count(tester)
    test = _pick(name, before, ask)
    if test is None:
        return 0 if not before.failures else 1
    found = start_case(tester, before, test, workspace, ask).solve()
    show_result(found)
    if found.problem:
        return 1
    names = ", ".join(change.path for change in found.changes)
    if not _yes(f"\nChange {printable(names)} in your project?", ask):
        print("Nothing was changed.")
        return 0
    apply(workspace.project, found.changes, home / "changes")
    print("Applied. To go back: local-coder --undo")
    return 0


def _pick(name: str, run: Run, ask: Ask) -> Result | None:
    """The failing test to fix. None if there is none, or the user chooses none."""
    failures = run.failures
    if not failures:
        print("There is nothing to fix.")
        return None
    if name in run.results and run.results[name] not in failures:
        raise FixError(f"This test does not fail: {name} ({run.results[name].outcome})")
    matches = [item for item in failures if item.id == name] or [
        item for item in failures if name.lower() in item.id.lower()
    ]
    if not matches:
        ids = _listed([item.id for item in failures])
        raise FixError(f"No failing test has {name!r} in its name. Failing: {ids}")
    if len(matches) == 1:
        return matches[0]
    for number, item in enumerate(matches[:MAX_LISTED], 1):
        print(f"  {number:2}  {printable(item.id)}")
    if len(matches) > MAX_LISTED:
        print(f"      and {len(matches) - MAX_LISTED} more: give a part of the name to find them")
    while True:
        typed = ask(f"Which one? [1-{min(len(matches), MAX_LISTED)}, or Enter to stop]: ")
        if typed is None:
            raise FixError("\nSeveral tests fail. Add the name of one of them after --fix.")
        if not typed:
            return None
        if typed in map(str, range(1, min(len(matches), MAX_LISTED) + 1)):
            print()
            return matches[int(typed) - 1]


def _listed(names: list[str]) -> str:
    more = f" and {len(names) - MAX_LISTED} more" if len(names) > MAX_LISTED else ""
    return printable("".join(f"\n  {name}" for name in names[:MAX_LISTED]) + more)


def show_result(found: Attempt) -> None:
    print()
    show_change(found)
    if found.problem:
        print(f"\nNOT WORKING, so it cannot be applied. {printable(found.problem)}")
        return
    if not found.still_failing:
        print("\nThis works: all tests pass.")
        return
    count = len(found.still_failing)
    print(
        f"\nThis fixes the chosen test and breaks no other, but {count:,} other "
        f"{'test still fails' if count == 1 else 'tests still fail'}. If they have the same cause, "
        "the fix is wrong or incomplete, so read it carefully."
        f"{_listed(found.still_failing)}"
    )


def show_change(found: Attempt) -> None:
    if found.cause:
        print(f"Cause, according to the model:\n{printable(found.cause)}\n")
    if not found.changes:
        return
    text = printable(edits.diff(found.changes))
    if sys.stdout.isatty():
        Console().print(Syntax(text, "diff", background_color="default", word_wrap=True))
    else:
        print(text)


def last_change(project: Project, home: Path) -> SavedChange | None:
    """The latest change that is still in the project."""
    return next(
        (item for item in saved_changes(home / "changes", project) if is_applied(item)), None
    )


def undo_last(folder: Path, home: Path, ask: Ask = ask_in_terminal) -> int:
    """Undo the latest change that is still in the project."""
    saved = last_change(Project(folder), home)
    if saved is None:
        print("There is no change to undo.")
        return 0
    names = ", ".join(file.path for file in saved.files)
    if not _yes(f"Undo the change of {saved.created:%Y-%m-%d %H:%M} to {names}?", ask):
        print("Nothing was changed.")
        return 1
    try:
        undo(saved)
    except ChangeError as exc:
        print(exc, file=sys.stderr)
        return 1
    print("Undone.")
    return 0
