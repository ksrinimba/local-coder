"""Measure how many planted bugs the configured model fixes with the Debug workflow.

    python benchmark/run.py --check       only check that every bug makes a test fail
    python benchmark/run.py               run the model on every bug, one after another
    python benchmark/run.py NAME ...      only on these

Projects are downloaded to a cache and bugs planted in copies, so nothing else is changed.
"""

import argparse
import ast
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from bugs import BUGS, PACKAGES, REPOSITORIES, Bug

from local_coder import edits
from local_coder.config import DEFAULT_CONFIG_PATH, load
from local_coder.console import open_workspace
from local_coder.project import Project
from local_coder.testing import Result, Run, can_confine
from local_coder.workflows.debug import Tester, open_case, run_all

REPOSITORY = Path(__file__).resolve().parent.parent
SHORT = 60  # seconds that all tests of a project may take


def download(name: str, cache: Path) -> bytes:
    version, expected = PACKAGES[name]
    file = cache / f"{name}-{version}.tar.gz"
    if not file.exists():
        with httpx.Client(follow_redirects=True, timeout=60) as client:
            data = client.get(f"https://pypi.org/pypi/{name}/{version}/json").json()
            [url] = [item["url"] for item in data["urls"] if item["packagetype"] == "sdist"]
            file.write_bytes(client.get(url).content)
    content = file.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise SystemExit(f"{file} is not the expected file. Delete it and try again.")
    return content


def plant(bug: Bug, cache: Path, only: int | None = None) -> Path:
    """Make a folder with the project and the bug, or only one of its edits."""
    folder = cache / "work" / (bug.name + ("" if only is None else f"-{only}"))
    subprocess.run(["rm", "-rf", str(folder)], check=True)
    folder.mkdir(parents=True)
    if bug.project in PACKAGES:
        archive, slow = download(bug.project, cache), ()
    else:
        commit, slow = REPOSITORIES[bug.project]
        source = REPOSITORY.parent / bug.project
        command = ["git", "-C", str(source), "archive", "--prefix=project/", commit]
        archive = subprocess.run(command, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(folder, filter="data")
    [root] = [item for item in folder.iterdir() if item.is_dir()]
    for name in slow:
        (root / "tests" / name).unlink()
    path = root / bug.file
    text = path.read_text(encoding="utf-8")
    for number, (right, wrong) in enumerate(bug.edits):
        if text.count(right) != 1:
            raise SystemExit(f"{bug.name}: edit {number} matches {text.count(right)} places")
        if only in (None, number):
            text = text.replace(right, wrong)
    path.write_text(text, encoding="utf-8")
    return root


def tester(root: Path) -> Tester:
    return Tester(Project(root), Path(sys.executable), SHORT, True)


def choose_test(bug: Bug, before: Run, normal: set[str], cache: Path) -> Result | None:
    """The first test that the bug breaks and that needs all of its edits undone."""
    broken = [item for item in before.failures if item.id not in normal and "::" in item.id]
    if len(bug.edits) > 1:
        for number in range(len(bug.edits)):
            half = {item.id for item in run_all(tester(plant(bug, cache, number))).failures}
            broken = [item for item in broken if item.id in half]
    return broken[0] if broken else None


def usual_failures(bug: Bug, cache: Path) -> set[str]:
    """Tests that fail without the bug, such as ones that need the network."""
    right = Bug(f"{bug.name}-right", bug.project, bug.kind, bug.file, ())
    return {item.id for item in run_all(tester(plant(right, cache))).failures}


def check(bug: Bug, cache: Path) -> str:
    before = run_all(tester(plant(bug, cache)))
    normal = usual_failures(bug, cache)
    test = choose_test(bug, before, normal, cache)
    new = len({item.id for item in before.failures} - normal)
    state = "ok     " if test else "NO TEST"
    detail = before.problem or (test.id if test else "")
    return f"{state} {bug.name:24} {bug.project:18} {bug.kind:8} breaks {new:3}  {detail}"


def same_code(bug: Bug, root: Path, found, cache: Path) -> bool:
    """Whether the fix restores the original code, apart from comments and layout."""
    right = plant(Bug(f"{bug.name}-right", bug.project, bug.kind, bug.file, ()), cache)
    if [change.path for change in found.changes] != [bug.file]:
        return False
    fixed = ast.dump(ast.parse(found.changes[0].after))
    return fixed == ast.dump(ast.parse((right / bug.file).read_bytes()))


def _landmark(right: str, wrong: str, bug: Bug, root: Path) -> str:
    """A line that must be in the prompt to see the bug: the wrong one, or the one before a gap."""
    if wrong.strip():
        return wrong.strip().splitlines()[0]
    original = plant(Bug(f"{bug.name}-right", bug.project, bug.kind, bug.file, ()), root.parents[2])
    before = (original / bug.file).read_text(encoding="utf-8").partition(right)[0]
    return [line for line in before.splitlines() if line.strip()][-1].strip()


def measure(bug: Bug, cache: Path, config) -> dict:
    root = plant(bug, cache)
    how = tester(root)
    before = run_all(how)
    test = choose_test(bug, before, usual_failures(bug, cache), cache)
    notes: list[str] = []
    with open_workspace(root, config, cache / "graphs") as workspace:
        started = time.monotonic()
        try:
            case = open_case(
                how, before, test, workspace.queries, workspace.client, config,
                notes.append, lambda _: None, lambda _: False,
            )  # fmt: skip
            code = [workspace.queries.source(node) for node in case.prompt.shown]
            shown = all(
                any(_landmark(right, wrong, bug, root) in text for text in code)
                for right, wrong in bug.edits
            )
            found = case.solve()
        except Exception as exc:  # noqa: BLE001
            return {"bug": bug.name, "works": False, "problem": f"{type(exc).__name__}: {exc}"}
        seconds = time.monotonic() - started
    return {
        "bug": bug.name,
        "project": bug.project,
        "kind": bug.kind,
        "works": found.problem is None,
        "original": found.problem is None and same_code(bug, root, found, cache),
        "tries": 1 + sum("Starting again" in note for note in notes),
        "seconds": round(seconds, 1),
        "tokens": case.prompt.tokens,
        "left_out": len(case.prompt.left_out),
        "shown": shown,
        "test": test.id,
        "problem": found.problem,
        "still_failing": len(found.still_failing),
        "cause": found.cause,
        "diff": edits.diff(found.changes),
        "notes": notes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="bugs to run, instead of all")
    parser.add_argument("--check", action="store_true", help="do not use the model")
    parser.add_argument("--cache", type=Path, default=REPOSITORY / ".benchmark")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    args = parser.parse_args()
    chosen = [bug for bug in BUGS if not args.names or bug.name in args.names]
    cache = args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    if not can_confine():
        raise SystemExit("The tests cannot be confined here.")
    if args.check:
        for name in {bug.project for bug in chosen} & PACKAGES.keys():
            download(name, cache)
        with ThreadPoolExecutor(4) as pool:
            for line in pool.map(lambda bug: check(bug, cache), chosen):
                print(line, flush=True)
        return
    config = load(args.config)
    output = cache / f"results-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    results = []
    for bug in chosen:
        result = measure(bug, cache, config)
        results.append(result)
        with output.open("a", encoding="utf-8") as file:
            file.write(json.dumps(result) + "\n")
        state = "original code" if result.get("original") else "works" if result["works"] else "NO"
        print(
            f"{state:14} {bug.name:24} {bug.kind:8} {result.get('tries', '-')} tries "
            f"{result.get('seconds', 0):5.0f} s  {result.get('tokens', 0):6,} tokens  "
            f"{result['problem'] or ''}"[:200],
            flush=True,
        )
    fixed = sum(result["works"] for result in results)
    print(f"\n{fixed} of {len(results)} fixed. Details: {output}")


if __name__ == "__main__":
    main()
