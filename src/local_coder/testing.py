"""Run a project's tests in its temporary copy, without network access or writing elsewhere."""

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import IO, Literal

from local_coder.graph.modules import ModuleIndex
from local_coder.graph.queries import CodeQueries
from local_coder.graph.store import Node
from local_coder.project import Project
from local_coder.workspace_copy import ProjectCopy

PLUGIN_FOLDER = Path(__file__).parent / "trace_plugin"
SANDBOX = "/usr/bin/sandbox-exec"
MAX_OUTPUT = 100_000  # bytes to keep from the start, and from the end
DEFAULT_TIMEOUT = 120

# Reading is allowed. Asking other programs to do something is not, because those are not confined.
PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write*
    (subpath (param "COPY")) (subpath (param "TEMPORARY"))
    (literal "/dev/null") (literal "/dev/zero") (literal "/dev/dtracehelper"))
(deny signal)
(allow signal (target same-sandbox))
(deny appleevent-send)
(deny job-creation)
(deny lsopen)
(deny mach-lookup
    (global-name-prefix "com.apple.coreservices.launchservicesd")
    (global-name-prefix "com.apple.lsd")
    (global-name-prefix "com.apple.pasteboard"))
(deny process-exec
    (literal "/usr/bin/open") (literal "/usr/bin/osascript") (literal "/bin/launchctl"))
"""

Outcome = Literal["passed", "failed", "error", "skipped"]
_WORST_FIRST: tuple[Outcome, ...] = ("error", "failed", "skipped", "passed")


class RunError(Exception):
    """The tests could not be run."""


@dataclass(frozen=True)
class Place:
    """A function, by its first line including decorators, or a line in a traceback."""

    file: str
    line: int
    name: str


@dataclass
class Result:
    id: str  # as pytest writes it. The file, if it could not be imported.
    outcome: Outcome
    text: str = ""  # the failure, with captured output
    frames: list[Place] = field(default_factory=list)  # the traceback, innermost last


@dataclass
class Run:
    results: dict[str, Result]
    problem: str | None  # why the run is incomplete
    output: str
    seconds: float
    ran: list[Place]  # functions, in the order of their first call; only if traced
    original_files: list[str]  # imported from the project instead of the copy

    @property
    def failures(self) -> list[Result]:
        return [item for item in self.results.values() if item.outcome in ("failed", "error")]


def find_python(project: Project) -> Path | None:
    """The project's own Python. The path is not resolved, as that would leave the environment."""
    for name in (".venv", "venv"):
        python = project.root / name / "bin" / "python"
        if (project.root / name / "pyvenv.cfg").is_file() and os.access(python, os.X_OK):
            return python
    return None


def _confine(command: Sequence[str], copy: Path, temporary: Path) -> list[str]:
    values = [f"COPY={copy}", f"TEMPORARY={temporary}"]
    return [SANDBOX, "-p", PROFILE, *(f"-D{value}" for value in values), *command]


_CHECK = """
import socket, sys
def refused(action):
    try:
        action()
    except PermissionError:
        return True
    return False
open(sys.argv[1] + "/copy/allowed", "w").close()
open(sys.argv[1] + "/temporary/allowed", "w").close()
write = refused(lambda: open(sys.argv[1] + "/refused", "w"))
connect = refused(lambda: socket.create_connection(("127.0.0.1", int(sys.argv[2])), 5))
print("confined" if write and connect else "not confined")
"""


@cache
def can_confine() -> bool:
    """Try out whether macOS really stops a program from writing elsewhere and connecting."""
    try:
        with (
            tempfile.TemporaryDirectory(prefix="local-coder-") as name,
            socket.create_server(("127.0.0.1", 0)) as server,
        ):
            folder = Path(name).resolve()
            for inner in ("copy", "temporary"):
                (folder / inner).mkdir()
            port = str(server.getsockname()[1])
            check = [sys.executable, "-I", "-c", _CHECK, str(folder), port]
            command = _confine(check, folder / "copy", folder / "temporary")
            result = subprocess.run(command, capture_output=True, text=True, timeout=30)
            return result.stdout.strip() == "confined" and not (folder / "refused").exists()
    except (OSError, subprocess.SubprocessError):
        return False


def run_tests(
    copy: ProjectCopy,
    python: Path,
    tests: Iterable[str] = (),
    *,
    trace: bool = False,
    timeout: float = DEFAULT_TIMEOUT,
    confined: bool = True,
) -> Run:
    """Run the given tests, or all. `trace` also records which project functions they run.

    Passing `confined=False` needs the user's approval of the code that will run.
    """
    if confined and not can_confine():
        raise RunError("The tests cannot be kept from changing other files on this computer.")
    with tempfile.TemporaryDirectory(prefix="local-coder-", ignore_cleanup_errors=True) as name:
        temporary = Path(name).resolve()
        report = temporary / "report"
        for folder in (report, temporary / "tmp"):
            folder.mkdir()
        command = [
            str(python), "-m", "pytest", "-p", "local_coder_trace", "--tb=short", "-q",
            f"--rootdir={copy.root}",  # test ids are relative to it
            "--maxfail=0", "--continue-on-collection-errors",
            "-o", f"cache_dir={temporary / 'cache'}",
            *tests,
        ]  # fmt: skip
        if confined:
            command = _confine(command, copy.root, temporary)
        started = time.monotonic()
        try:
            output, status = _run(
                command, copy.root, _environment(copy, report, temporary, trace), timeout
            )
        except OSError as exc:
            raise RunError(f"Could not start {python}: {exc.strerror}") from exc
        return _read_report(copy, report, output, status, time.monotonic() - started, timeout)


def _environment(copy: ProjectCopy, report: Path, temporary: Path, trace: bool) -> dict[str, str]:
    # Without this, an installed project (`pip install -e`) is imported from its original folder.
    roots = ModuleIndex(copy.project.python_files()).import_roots()
    folders = [str(copy.root / root) for root in roots]
    ours = {
        "PYTHONPATH": os.pathsep.join(
            [*folders, str(PLUGIN_FOLDER), *filter(None, [os.environ.get("PYTHONPATH")])]
        ),
        "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": str(temporary / "tmp"),
        "LOCAL_CODER_REPORT": str(report),
        "LOCAL_CODER_COPY": str(copy.root),
        "LOCAL_CODER_ORIGINAL": str(copy.project.root),
        "LOCAL_CODER_TRACE": "1" if trace else "0",
    }
    return {
        name: value
        for name, value in {**os.environ, **ours}.items()
        if name not in ("PYTEST_ADDOPTS", "PYTHONHOME")
    }


def _run(
    command: list[str], folder: Path, environment: dict[str, str], timeout: float
) -> tuple[str, int | None]:
    """Return the output and exit status, which is None after a timeout."""
    process = subprocess.Popen(
        command,
        cwd=folder,
        env=environment,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,  # a group of its own, so that everything it starts can be stopped
    )
    kept = _Output(process.stdout)
    try:
        status = process.wait(timeout)
    except subprocess.TimeoutExpired:
        status = None
    finally:
        # Also after a normal end: tests can leave programs running.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        kept.join(5)
    return kept.text(), status


class _Output(threading.Thread):
    """Reads everything, so that the program never has to wait, but keeps only a part."""

    def __init__(self, stream: IO[bytes]):
        super().__init__(daemon=True)
        self._stream = stream
        self._start = b""
        self._end = b""
        self._dropped = False
        self.start()

    def run(self) -> None:
        with self._stream:
            while data := self._stream.read1(65536):
                space = MAX_OUTPUT - len(self._start)
                self._start += data[:space]
                self._end += data[space:]
                if len(self._end) > MAX_OUTPUT:
                    self._end = self._end[-MAX_OUTPUT:]
                    self._dropped = True

    def text(self) -> str:
        gap = b"\n[...]\n" if self._dropped else b""
        return (self._start + gap + self._end).decode("utf-8", "replace")


def _load(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _read_report(
    copy: ProjectCopy, report: Path, output: str, status: int | None, seconds: float, timeout: float
) -> Run:
    data = _load(report / "results.json")
    results: dict[str, Result] = {}
    for item in data["results"] if data else ():
        outcome: Outcome = item["outcome"]
        if outcome not in ("passed", "failed", "skipped"):
            continue  # e.g. "rerun", from a plugin that tries again
        if outcome == "failed" and item["when"] != "call":
            outcome = "error"  # as pytest calls it: in a fixture, or while importing
        before = results.get(item["id"])
        if before is None or _WORST_FIRST.index(outcome) < _WORST_FIRST.index(before.outcome):
            frames = [Place(*frame) for frame in item["frames"]]
            results[item["id"]] = Result(item["id"], outcome, item["text"], frames)

    ran: dict[Place, None] = {}
    original: set[str] = set()
    for path in sorted(report.glob("process-*.json")):
        if part := _load(path):
            ran.update(dict.fromkeys(Place(*item) for item in part["ran"]))
            original.update(part["original"])

    current = _load(report / "current.json")
    during = f" during {current}" if current else ""
    problem = None
    if status is None:
        problem = f"The tests were stopped after {timeout:g} seconds{during}."
    elif data is None:
        if "No module named pytest" in output:
            problem = "pytest is not installed in this Python."
        else:
            problem = f"The tests stopped unexpectedly{during} (exit status {status})."
    elif data["exit"] == 5:
        problem = "No tests were found."
    elif data["exit"] not in (0, 1):
        problem = f"pytest could not run all the tests (exit status {data['exit']})."
    return Run(
        results,
        problem,
        output,
        seconds,
        list(ran),
        # An environment inside the project folder is not project code.
        sorted(original.intersection(copy.project.python_files())),
    )


def works(test: str, before: Run, after: Run) -> bool:
    """Whether a fix works: the test passes, and so do all tests that passed before."""
    return (
        after.problem is None
        and not after.original_files
        and test in after.results
        and after.results[test].outcome == "passed"
        and not broken(before, after)
    )


def broken(before: Run, after: Run) -> list[str]:
    """Tests that passed before and do not pass now, including ones that are gone."""
    return [
        item.id
        for item in before.results.values()
        if item.outcome == "passed"
        and (item.id not in after.results or after.results[item.id].outcome != "passed")
    ]


def functions(places: Iterable[Place], queries: CodeQueries) -> list[Node]:
    """The functions and methods that ran, as nodes of the code graph."""
    known = {
        (node.file, node.start_line, node.name): node
        for node in queries.nodes.values()
        if node.kind in ("function", "method")
    }
    found = (known.get((place.file, place.line, place.name)) for place in places)
    return list(dict.fromkeys(node for node in found if node))
