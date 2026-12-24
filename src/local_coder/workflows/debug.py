"""Find the cause of a failing test, and a fix that passes all tests in a copy of the project."""

import time
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

from local_coder import edits
from local_coder.config import Config
from local_coder.context import estimate_tokens, outline, output_limit, prompt_budget
from local_coder.graph.derived import in_test_file
from local_coder.graph.queries import CodeQueries
from local_coder.graph.store import Node
from local_coder.model import BaseModelClient, Message, ModelError
from local_coder.project import Project
from local_coder.testing import Result, Run, broken, functions, run_tests, works
from local_coder.workspace_copy import Change, ChangeError, ProjectCopy

SYSTEM = """\
You fix bugs in Python code. A test fails. Find the cause in the code shown and fix it with the \
smallest change. Do not change the tests.
Reply with one sentence that explains the cause, then one or more edits in exactly this form:

<<<<<<< SEARCH
lines copied exactly from the code
=======
the new lines
>>>>>>> REPLACE

Each SEARCH part must appear exactly once in the file, so include enough lines."""

MAX_FAILURE = 4000  # characters

Note = Callable[[str], None]


class DebugError(Exception):
    """The test cannot be debugged. The message says why."""


@dataclass(frozen=True)
class Tester:
    """How to run the tests of a project."""

    project: Project
    python: Path
    timeout: float
    confined: bool

    def run(self, copy: ProjectCopy, tests: Sequence[str] = (), trace: bool = False) -> Run:
        return run_tests(
            copy, self.python, tests, trace=trace, timeout=self.timeout, confined=self.confined
        )


@dataclass
class DebugPrompt:
    messages: list[Message]
    tokens: int
    shown: list[Node]  # with their code, not counting the tests
    left_out: list[Node]  # as an outline, or not at all


@dataclass
class Attempt:
    cause: str = ""
    changes: list[Change] = field(default_factory=list)
    problem: str | None = None  # why it does not work; None if it does
    still_failing: list[str] = field(default_factory=list)  # other tests, after a fix that works


def run_all(tester: Tester) -> Run:
    """Run all tests in a copy of the project as it is now."""
    with ProjectCopy(tester.project) as copy:
        run = tester.run(copy)
    if run.original_files:
        raise DebugError(
            "The tests import the original project instead of the copy, so a fix cannot be "
            f"tested: {', '.join(run.original_files[:3])}"
        )
    return run


def investigate(tester: Tester, test: Result, queries: CodeQueries) -> tuple[Result, list[Node]]:
    """Run a failing test by itself, and return how it fails and which functions it ran."""
    if "::" not in test.id:  # a file, which could not be imported
        raise DebugError(
            f"{test.id} could not be imported, so no test in it ran. This cannot be fixed "
            f"automatically yet.\n\n{test.text}"
        )
    with ProjectCopy(tester.project) as copy:
        run = tester.run(copy, [test.id], trace=True)
    if run.problem:
        raise DebugError(run.problem)
    result = run.results.get(test.id)
    if result is None or result.outcome not in ("failed", "error"):
        raise DebugError(
            "This test only fails together with other tests, not by itself. Such tests cannot be "
            "fixed automatically yet."
        )
    # Closest to the failure first: the traceback from the inside out, then the latest calls.
    ran = functions(run.ran, queries)[::-1]
    nearby = [
        node
        for place in reversed(result.frames)
        for node in ran
        if (node.file, node.name) == (place.file, place.name)
        and node.start_line <= place.line <= node.end_line
    ]
    return result, list(dict.fromkeys([*nearby, *ran]))


def _inside(inner: Node, others: Iterable[Node]) -> bool:
    return any(
        other != inner
        and other.file == inner.file
        and other.start_line <= inner.start_line
        and inner.end_line <= other.end_line
        for other in others
    )


def _with_definitions(ran: Sequence[Node], queries: CodeQueries) -> list[Node]:
    """Add what the trace cannot see: constants, and classes whose fields are the arguments."""
    extra = []
    for node in ran:
        for link in queries.calls([node], 1).links:
            fields_only = link.node.kind == "class" and not any(
                item.name == "__init__" for item in queries.contents(link.node)
            )
            if link.sure and (link.node.kind == "constant" or fields_only):
                extra.append(link.node)
    return list(dict.fromkeys([*ran, *extra]))


def prepare(failure: Result, ran: Sequence[Node], queries: CodeQueries, budget: int) -> DebugPrompt:
    """Build the prompt. `ran` must be ordered by importance, for when not everything fits."""
    everything = _with_definitions(ran, queries)
    tests = [node for node in everything if in_test_file(node.file)]
    code = [node for node in everything if not in_test_file(node.file)]
    if not code:
        raise DebugError("The test ran no code of the project, so there is nothing to fix.")
    text = failure.text
    if len(text) > MAX_FAILURE:
        text = f"{text[: MAX_FAILURE // 3]}\n[...]\n{text[-2 * MAX_FAILURE // 3 :]}"

    room = budget - estimate_tokens(SYSTEM + text) - 100  # headings

    def choose(nodes: list[Node]) -> tuple[list[tuple[Node, str]], list[Node]]:
        nonlocal room
        parts, left_out = [], []
        for node in nodes:
            if _inside(node, nodes):
                continue  # shown as part of the other one
            heading = f"### {node.qualified_name} ({node.file})\n"
            source = heading + queries.source(node)
            if (cost := estimate_tokens(source) + 1) > room:
                left_out.append(node)
                source = outline(node, queries)
                if (cost := estimate_tokens(source) + 1) > room:
                    continue
            room -= cost
            parts.append((node, source))
        return sorted(parts, key=lambda part: (part[0].file, part[0].start_line)), left_out

    test_parts, _ = choose(tests)
    code_parts, left_out = choose(code)
    shown = [node for node, _ in code_parts if node not in left_out]
    if not shown:
        raise DebugError("The code is too large for the model's context.")

    def join(parts: list[tuple[Node, str]]) -> str:
        return "\n\n".join(source for _, source in parts)

    user = (
        f"# Failing test: {failure.id}\n{join(test_parts)}\n\n# Test output\n{text}\n\n"
        f"# Code that the test ran\n{join(code_parts)}\n\n# Task\nFix the bug."
    )
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    return DebugPrompt(messages, estimate_tokens(SYSTEM + user), shown, left_out)


def attempt(
    tester: Tester,
    before: Run,
    test: str,
    prompt: DebugPrompt,
    client: BaseModelClient,
    output_tokens: int,
    thinking: int,
    note: Note,
    status: Note,
    approve: Callable[[Attempt], bool],
) -> Attempt:
    """Let the model propose a fix, and test it in a new copy.

    `approve` is asked before the changed code runs, if the tests cannot be confined.
    """
    reply, cut_off = _ask(client, prompt, output_tokens, thinking, status)
    cause, proposed = edits.parse(reply)
    result = Attempt(cause)
    if cut_off:
        result.problem = "The model's reply was cut off. Increase model.max_output_tokens."
        return result
    with ProjectCopy(tester.project) as copy:
        try:
            files = {node.file for node in prompt.shown}
            current = {path: (copy.root / path).read_bytes() for path in sorted(files)}
            for path, content in edits.make(proposed, current).items():
                copy.write(path, content)
        except (edits.EditError, ChangeError, OSError) as exc:
            result.problem = str(exc)
            return result
        result.changes = copy.changes
        if not tester.confined and not approve(result):
            result.problem = "It was not tested, because you did not approve it."
            return result
        note("Testing the proposed change")
        run = tester.run(copy, [test])
        if run.problem or run.results.get(test) is None:
            result.problem = run.problem or "The test is gone after the change."
        elif run.results[test].outcome != "passed":
            result.problem = "The test still fails."
        if result.problem:
            return result
        note("The test passes now. Running all tests")
        after = tester.run(copy)
    if worse := broken(before, after):
        result.problem = f"Tests that passed before now fail: {', '.join(worse[:5])}" + (
            f" and {len(worse) - 5} more" if len(worse) > 5 else ""
        )
    elif not works(test, before, after):
        result.problem = after.problem or "The test still fails together with the other tests."
    else:
        result.still_failing = [item.id for item in after.failures]
    return result


def _ask(
    client: BaseModelClient, prompt: DebugPrompt, output_tokens: int, thinking: int, status: Note
) -> tuple[str, bool]:
    started, parts, reason = time.monotonic(), [], None
    try:
        chunks = client.chat(prompt.messages, output_tokens, max_thinking=thinking)
        # Closing the stream makes LM Studio stop working after Ctrl-C.
        with closing(chunks):
            for chunk in chunks:
                if chunk.kind == "end":
                    reason = chunk.finish_reason
                elif chunk.kind == "text":
                    parts.append(chunk.text)
                doing = "Writing a fix" if parts else "Thinking"
                status(f"{doing}, {int(time.monotonic() - started)} s (Ctrl-C to cancel)")
    finally:
        status("")
    return "".join(parts), reason == "length"


def fix(
    tester: Tester,
    before: Run,
    test: Result,
    queries: CodeQueries,
    client: BaseModelClient,
    config: Config,
    note: Note,
    status: Note,
    approve: Callable[[Attempt], bool],
) -> Attempt:
    """Look for a fix, and try once more with more thinking if the first one does not work."""
    context = client.context_tokens()
    failure, ran = investigate(tester, test, queries)
    output = output_limit(context, config.model.max_output_tokens)
    most = config.changes.max_prompt_tokens
    prompt = prepare(
        failure, ran, queries, prompt_budget(context, config.model.max_output_tokens, most)
    )
    left_out = f", {len(prompt.left_out)} did not fit" if prompt.left_out else ""
    note(
        f"Sending {len(prompt.shown)} pieces of code that the test ran{left_out} "
        f"(about {prompt.tokens:,} tokens) to {config.model.name}"
    )
    limits = (config.changes.first_thinking_tokens, config.changes.second_thinking_tokens)
    attempts: list[Attempt] = []
    for thinking in dict.fromkeys(limits):
        if attempts:
            note(f"This did not work: {attempts[-1].problem}")
            note("Starting again, with more thinking. This can take a minute")
        try:
            result = attempt(
                tester, before, test.id, prompt, client, output, thinking, note, status, approve
            )
        except ModelError:
            if not attempts:
                raise
            break  # keep what the first attempt found
        attempts.append(result)
        if result.problem is None:
            return result
    # One that could at least be tested says more than one that could not.
    return next((item for item in reversed(attempts) if item.changes), attempts[-1])
