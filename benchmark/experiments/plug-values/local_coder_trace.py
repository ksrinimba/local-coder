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
_ran = {}  # code object -> None, in the order of the first call


def _short(text):
    half = MAX_TEXT // 2
    return text if len(text) <= MAX_TEXT else text[:half] + "\n[...]\n" + text[-half:]


def _write(name, data):
    with open(os.path.join(_folder, name), "w", encoding="utf-8", errors="replace") as file:
        json.dump(data, file)


def _profile(frame, event, arg):
    if event == "call":
        _ran.setdefault(frame.f_code)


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
    if not hasattr(session.config, "workerinput"):  # not in a pytest-xdist worker
        _write("results.json", {"exit": int(exitstatus), "results": _results})


# ---- experiment: record values
_vfile = _copy + "lc_values_wanted.json"
_wanted = {}
_calls = {}
_count = {}
_busy = [False]
if os.path.exists(_vfile):
    with open(_vfile) as _f:
        _wanted = {(_copy + a, b, c): None for a, b, c in json.load(_f)}


def _say(o, depth=2):
    """Describe a value without running any code of the project."""
    t = type(o)
    if o is None or t in (bool, int, float, complex):
        s = repr(o)
        return s if len(s) < 60 else s[:50] + "..."
    if t in (str, bytes):
        return repr(o) if len(o) <= 90 else repr(o[:60]) + "...(length %d)" % len(o)
    if isinstance(o, type):
        return o.__name__
    if depth <= 0:
        return "..."
    name = "" if t in (list, tuple, dict, set, frozenset) else t.__name__
    try:
        if isinstance(o, dict):
            items = list(dict.items(o))
            s = "{" + ", ".join(_say(k, depth - 1) + ": " + _say(v, depth - 1) for k, v in items[:8]) + (", ...%d in all" % len(items) if len(items) > 8 else "") + "}"
        elif isinstance(o, (list, tuple, set, frozenset)):
            base = list if isinstance(o, list) else tuple if isinstance(o, tuple) else set if isinstance(o, set) else frozenset
            items = list(base.__iter__(o))
            a, b = ("[", "]") if base is list else ("(", ")") if base is tuple else ("{", "}")
            s = a + ", ".join(_say(v, depth - 1) for v in items[:10]) + (", ...%d in all" % len(items) if len(items) > 10 else "") + b
        else:
            if t.__module__ in ("builtins", "re", "functools", "types"):
                return "<%s %s>" % (t.__name__, getattr(o, "__name__", "")) if hasattr(t, "__name__") else "<?>"
            try:
                d = object.__getattribute__(o, "__dict__")
            except AttributeError:
                d = {k: object.__getattribute__(o, k) for k in getattr(t, "__slots__", ()) if isinstance(k, str) and k in ("value", "ttype", "name", "count")}
            return t.__name__ + "(" + ", ".join("%s=%s" % (k, _say(v, 0 if not isinstance(v, (str, int, bool, type(None))) else 1)) for k, v in list(d.items())[:5]) + ")"
    except Exception:
        return "<%s>" % t.__name__
    return name + "(" + s + ")" if name else s


def _state(frame):
    out = {}
    for k, v in list(frame.f_locals.items()):
        if k == "self":
            try:
                for a, x in list(object.__getattribute__(v, "__dict__").items())[:14]:
                    out["self." + a] = _say(x)
            except AttributeError:
                pass
            if isinstance(v, (dict, list, set)):
                out["self"] = _say(v)
        elif not k.startswith("@") and k != "__class__":
            out[k] = _say(v)
    return out


def _vtrace(frame, event, arg):
    code = frame.f_code
    key = (code.co_filename, code.co_firstlineno, code.co_name)
    if event != "call" or key not in _wanted or _busy[0]:
        return None
    n = _count[key] = _count.get(key, 0) + 1
    kept = _calls.setdefault(key, [])
    if n > 400:
        return None
    before = _state(frame)
    call = {"n": n, "args": before, "lines": [], "end": None}
    kept.append(call)
    if len(kept) > 8:
        del kept[2]  # keep the first two and the last ones
    last = [None, before]

    def note():
        now = _state(frame)
        if last[0] is not None:
            changed = {k: v for k, v in now.items() if last[1].get(k) != v}
            call["lines"].append([last[0], changed])
            if len(call["lines"]) > 80:
                del call["lines"][40]
        last[1] = now

    def local(frame, event, arg):
        try:
            if event == "line":
                note()
                last[0] = frame.f_lineno
            elif event == "return":
                note()
                if call["end"] is None or arg is not None:
                    call["end"] = "returned " + _say(arg)
            elif event == "exception":
                call["end"] = "raised %s: %s" % (arg[0].__name__, str(arg[1])[:100])
                call["raised"] = True
        except Exception:
            pass
        return local

    return local


_old_start, _old_stop = _start, _stop


def _start():
    _old_start()
    if _wanted:
        sys.settrace(_vtrace)


def _stop():
    if _wanted:
        sys.settrace(None)
        with open(_copy + "lc_values.json", "w", encoding="utf-8", errors="replace") as f:
            json.dump([[k[0][len(_copy):], k[1], k[2], _count[k], v] for k, v in _calls.items()], f)
    _old_stop()
