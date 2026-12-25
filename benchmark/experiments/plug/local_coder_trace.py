"""A pytest plugin that reports results, and which functions of the project the tests ran.

It runs in the project's own Python, which may be old, so it uses only the standard library and
plain syntax. It is not imported by local-coder. See testing.py, which reads what it writes.
"""

import json
import os
import sys
import threading

import pytest

MAX_TEXT = 20000

_folder = os.environ["LOCAL_CODER_REPORT"]
_copy = os.environ["LOCAL_CODER_COPY"] + os.sep
_original = os.environ["LOCAL_CODER_ORIGINAL"] + os.sep
_trace = os.environ.get("LOCAL_CODER_TRACE") == "1"

_results = []
_per = {}
_now = [None]
_ran = {}  # code object -> None, in the order of the first call


def _short(text):
    half = MAX_TEXT // 2
    return text if len(text) <= MAX_TEXT else text[:half] + "\n[...]\n" + text[-half:]


def _write(name, data):
    with open(os.path.join(_folder, name), "w", encoding="utf-8", errors="replace") as file:
        json.dump(data, file)


def _profile(frame, event, arg):
    if event == "call":
        _now[0].add(frame.f_code)


def _start():
    if _trace:
        threading.setprofile(_profile)
        sys.setprofile(_profile)


def _stop():
    if _trace:
        sys.setprofile(None)
        threading.setprofile(None)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_setup(item):
    _now[0] = _per.setdefault(item.nodeid, set())
    _start()
    yield
    _stop()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    _start()
    yield
    _stop()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    if call.excinfo is not None:
        frames = [
            [str(entry.path)[len(_copy) :], entry.lineno + 1, entry.name]
            for entry in call.excinfo.traceback
            if str(entry.path).startswith(_copy)
        ]
        # user_properties also survive the way from a pytest-xdist worker.
        outcome.get_result().user_properties.append(("local_coder_frames", frames))


def pytest_runtest_logstart(nodeid):
    _write("current.json", nodeid)


def _add(report, when):
    captured = "".join("\n--- {} ---\n{}".format(*section) for section in report.sections)
    failed = report.outcome == "failed"
    _results.append(
        {
            "id": report.nodeid,
            "when": when,
            "outcome": report.outcome,
            "text": _short(str(report.longrepr) + captured) if failed else "",
            "frames": dict(getattr(report, "user_properties", ())).get("local_coder_frames", [])
            if failed
            else [],
        }
    )


def pytest_runtest_logreport(report):
    _add(report, report.when)


def pytest_collectreport(report):
    if report.failed:
        _add(report, "collect")


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    files = [getattr(module, "__file__", None) for module in list(sys.modules.values())]
    _write(
        f"process-{os.getpid()}.json",
        {
            "ran": [
                [code.co_filename[len(_copy) :], code.co_firstlineno, code.co_name]
                for code in _ran
                if code.co_filename.startswith(_copy)
            ],
            "original": sorted(
                name[len(_original) :]
                for name in files
                if isinstance(name, str) and name.startswith(_original) and name != __file__
            ),
        },
    )
    _write("spectrum.json", {t: [[c.co_filename[len(_copy):], c.co_firstlineno, c.co_name] for c in cs if c.co_filename.startswith(_copy)] for t, cs in _per.items()})
    if not hasattr(session.config, "workerinput"):  # not in a pytest-xdist worker
        _write("results.json", {"exit": int(exitstatus), "results": _results})
