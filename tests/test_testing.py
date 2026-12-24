import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from local_coder import testing
from local_coder.graph.indexer import refresh
from local_coder.graph.queries import CodeQueries
from local_coder.graph.store import CodeGraph
from local_coder.project import Project
from local_coder.testing import can_confine, find_python, functions, run_tests, works
from local_coder.workspace_copy import ProjectCopy

PYTHON = Path(sys.executable)
# macOS does not allow confining a program from inside another confined one.
needs_confinement = pytest.mark.skipif(not can_confine(), reason="cannot confine programs here")

PROJECT = {
    "src/shop/__init__.py": "",
    "src/shop/cart.py": """
        import functools

        def twice(function):
            @functools.wraps(function)
            def inner(*args): return function(*args)
            return inner

        @twice
        def total(prices):
            return add(prices)

        def add(prices): return sum(prices) + 1

        def unused(): ...
        """,
    "tests/test_cart.py": """
        import pytest
        from shop.cart import add, total

        @pytest.fixture
        def prices(): return [1, 2]

        @pytest.fixture
        def broken(): raise ValueError("no fixture")

        def test_total(prices):
            print("captured text")
            assert total(prices) == 3

        def test_passes(): pass
        def test_error(broken): pass
        @pytest.mark.skip
        def test_skipped(): pass
        @pytest.mark.parametrize("text", ["a b", "c::d"])
        def test_each(text): assert text == "a b"
        """,
    "tests/test_import.py": "import missing_module",
}
TOTAL = "tests/test_cart.py::test_total"


def run(root, *tests, **options):
    options.setdefault("confined", can_confine())
    with ProjectCopy(Project(root)) as copy:
        return run_tests(copy, PYTHON, tests, **options)


def test_results(make_project):
    result = run(make_project(PROJECT))
    assert {name.rpartition("/")[2]: item.outcome for name, item in result.results.items()} == {
        "test_import.py": "error",
        "test_cart.py::test_total": "failed",
        "test_cart.py::test_passes": "passed",
        "test_cart.py::test_error": "error",
        "test_cart.py::test_skipped": "skipped",
        "test_cart.py::test_each[a b]": "passed",
        "test_cart.py::test_each[c::d]": "failed",
    }
    assert result.problem is None and not result.original_files
    failed = result.results[TOTAL]
    assert "assert 4 == 3" in failed.text and "captured text" in failed.text
    assert [(place.file, place.name) for place in failed.frames] == [
        ("tests/test_cart.py", "test_total")
    ]
    assert "missing_module" in result.results["tests/test_import.py"].text
    assert not result.ran


def test_recorded_functions_match_the_code_graph(make_project):
    project = Project(make_project(PROJECT))
    graph = CodeGraph()
    refresh(project, graph)
    result = run(project.root, TOTAL, trace=True)
    assert list(result.results) == [TOTAL]
    found = functions(result.ran, CodeQueries(graph, project))
    assert [node.qualified_name for node in found] == [
        "prices", "test_total", "twice.inner", "total", "add",
    ]  # fmt: skip


def test_whether_a_fix_works(make_project):
    root = make_project(PROJECT)
    source = (root / "src/shop/cart.py").read_text()
    before = run(root)

    def after(old, new):
        with ProjectCopy(Project(root)) as copy:
            copy.write("src/shop/cart.py", source.replace(old, new).encode())
            return run_tests(copy, PYTHON, confined=can_confine())

    good = after("+ 1", "")
    assert works(TOTAL, before, good) and not works(TOTAL, good, before)
    assert testing.broken(good, before) == [TOTAL]
    unimportable = after("import functools", "import nothing")
    assert not works(TOTAL, before, unimportable)
    assert "tests/test_cart.py::test_passes" in testing.broken(before, unimportable)


def test_an_installed_project_is_tested_in_the_copy(make_project, monkeypatch):
    root = make_project(PROJECT)
    monkeypatch.setenv("PYTHONPATH", str(root / "src"))  # as `pip install -e` does
    assert not run(root, TOTAL).original_files
    monkeypatch.setattr(testing.ModuleIndex, "import_roots", lambda index: [])
    result = run(root, TOTAL)
    assert result.original_files == ["src/shop/__init__.py", "src/shop/cart.py"]
    assert not works(TOTAL, result, result)


def test_project_settings_do_not_get_in_the_way(make_project, monkeypatch):
    monkeypatch.setenv("PYTEST_ADDOPTS", "--unknown-option")
    files = {**PROJECT, "pytest.ini": "[pytest]\naddopts = -x --tb=no -v\ntestpaths = tests"}
    assert len(run(make_project(files)).results) == 7


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_timeout_stops_everything(make_project, tmp_path):
    source = """
        import subprocess, sys, time
        def test_slow():
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            print("child", child.pid, file=sys.__stdout__, flush=True)
            time.sleep(60)
        """
    started = time.monotonic()
    result = run(make_project({"test_slow.py": source}), "-s", timeout=2)
    assert time.monotonic() - started < 20
    assert (
        result.problem == "The tests were stopped after 2 seconds during test_slow.py::test_slow."
    )
    child = int(result.output.split("child ")[1].split()[0])
    for _ in range(50):
        if not alive(child):
            break
        time.sleep(0.1)
    assert not alive(child)


@pytest.mark.parametrize(
    ("source", "tests", "problem"),
    [
        ("import os\ndef test_exit(): os._exit(0)", (), "unexpectedly during test_a.py::test_exit"),
        ("", (), "No tests were found"),
        ("def test_a(): pass", ("test_a.py::test_b",), "could not run all the tests"),
    ],
)
def test_incomplete_runs(make_project, source, tests, problem):
    result = run(make_project({"test_a.py": source}), *tests)
    assert problem in result.problem
    assert not works("test_a.py::test_exit", result, result)


def test_python_without_pytest(make_project, tmp_path):
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", tmp_path / "env"], check=True)
    with ProjectCopy(Project(make_project(PROJECT))) as copy:
        result = run_tests(copy, tmp_path / "env/bin/python", confined=can_confine())
        assert result.problem == "pytest is not installed in this Python."
        with pytest.raises(testing.RunError, match="Could not start"):
            run_tests(copy, tmp_path / "missing", confined=False)


def test_output_is_limited(make_project, monkeypatch):
    monkeypatch.setattr(testing, "MAX_OUTPUT", 1000)
    source = "def test_a():\n    for i in range(100000): print(i)\n    print('the end')"
    result = run(make_project({"test_a.py": source}), "-s")
    assert len(result.output) < 2100 and "the end" in result.output
    assert result.results["test_a.py::test_a"].outcome == "passed"


def test_find_python(make_project):
    project = Project(make_project(PROJECT))
    assert find_python(project) is None
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", project.root / "venv"])
    assert find_python(project) == project.root / "venv/bin/python"


def test_nothing_runs_if_it_cannot_be_confined(make_project, monkeypatch):
    monkeypatch.setattr(testing, "can_confine", lambda: False)
    monkeypatch.setattr(testing, "_run", None)
    with pytest.raises(testing.RunError, match="cannot be kept"):
        run(make_project(PROJECT), confined=True)


@needs_confinement
def test_tests_cannot_write_elsewhere_or_connect(make_project, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("mine")
    with socket.create_server(("127.0.0.1", 0)) as server:
        source = f"""
            import ctypes, os, socket, subprocess, tempfile, pytest
            OUTSIDE = {str(outside)!r}

            def test_allowed(tmp_path):
                (tmp_path / "a").write_text("a")
                open("in_the_copy", "w").close()
                tempfile.NamedTemporaryFile().close()
                child = subprocess.Popen(["/bin/sleep", "9"])
                child.kill(); child.wait()

            def in_a_child():
                result = subprocess.run(["/bin/rm", OUTSIDE], capture_output=True, text=True)
                raise PermissionError if "not permitted" in result.stderr else AssertionError

            def launch():
                # Apps start outside the confinement, so asking macOS to open anything must fail.
                load = "/System/Library/Frameworks/{{0}}.framework/{{0}}".format
                url = ctypes.CDLL(load("CoreFoundation")).CFURLCreateFromFileSystemRepresentation
                url.restype = ctypes.c_void_p
                url.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_bool]
                start = ctypes.CDLL(load("CoreServices")).LSOpenCFURLRef
                start.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
                open("a.no-app-opens-this", "w").close()
                path = os.path.abspath("a.no-app-opens-this").encode()
                status = start(url(None, path, len(path), False), None)
                raise PermissionError if status == -54 else AssertionError(status)

            @pytest.mark.parametrize("action", [
                launch,
                lambda: open(OUTSIDE, "w"),
                lambda: os.remove(OUTSIDE),
                lambda: os.chmod(OUTSIDE, 0),
                lambda: os.symlink("x", OUTSIDE + "2"),
                in_a_child,
                lambda: socket.create_connection(("127.0.0.1", {server.getsockname()[1]}), 5),
                lambda: os.kill({os.getpid()}, 0),
                lambda: subprocess.run(["/usr/bin/open", "nothing-uses-this:x"], check=True),
                lambda: subprocess.run(["/bin/launchctl", "list"], check=True),
            ])
            def test_refused(action):
                with pytest.raises(PermissionError):
                    action()
            """
        result = run(make_project({"test_a.py": source}), confined=True)
    assert len(result.results) == 11 and not result.failures, result.output
    assert outside.read_text() == "mine"
    assert list(tmp_path.glob("outside*")) == [outside]
