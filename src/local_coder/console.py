"""Answer questions about a project and print the answers. Shared by the flags and interview."""

import re
import sqlite3
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown

from local_coder import guess, meaning, report
from local_coder.config import Config
from local_coder.context import PromptTooLarge, check_citations, output_limit
from local_coder.graph.indexer import refresh
from local_coder.graph.queries import CodeQueries, NameNotFound
from local_coder.graph.store import CodeGraph, Node, graph_path
from local_coder.intent import Reading, asks_about_tests, match_rules, needs_model
from local_coder.meaning import Embedder
from local_coder.model import ModelClient, ModelError
from local_coder.project import Project, ProjectError
from local_coder.workflows import understand

# Called with a message, the options, whether the first is clearly what was asked, and whether the
# wording is one for the model. Returns the number of an option, "model", or None if there is nobody
# to choose.
Chooser = Callable[[str, Sequence[str], bool, bool], int | str | None]
ASK_MODEL = "Ask the model instead (slower)"
FOR_MODEL = re.compile(r"\s*(?:ask )?(?:the )?(?:model|llm)\s*:", re.IGNORECASE)


class WorkspaceError(Exception):
    """A project could not be opened or indexed."""


@dataclass
class Workspace:
    """Everything needed to answer questions about one project."""

    project: Project
    queries: CodeQueries
    client: ModelClient
    config: Config
    embedder: Embedder | None
    graph: CodeGraph

    def refresh(self) -> None:
        """Bring the code graph up to date after files changed."""
        refresh(self.project, self.graph)
        self.queries = CodeQueries(self.graph, self.project)


@dataclass
class Answer:
    text: str = ""
    main_code: list[Node] = field(default_factory=list)
    complete: bool = False
    cancelled: bool = False
    failed: bool = False


@contextmanager
def open_workspace(folder: Path, config: Config, graph_dir: Path) -> Iterator[Workspace]:
    """Refresh a project's graph and connect to the model server."""
    try:
        project = Project(folder)
        graph = CodeGraph(graph_path(graph_dir, project.root))
    except (ProjectError, OSError, sqlite3.Error) as exc:
        raise WorkspaceError(f"Could not index {folder}: {exc}") from exc
    with graph, ModelClient(config) as client:
        try:
            result = refresh(project, graph, show_progress)
            queries = CodeQueries(graph, project)
        except (ProjectError, OSError, sqlite3.Error) as exc:
            raise WorkspaceError(f"Could not index {folder}: {exc}") from exc
        if result.failed_lookups or result.unparsed:
            print(
                f"Note: {len(result.unparsed)} files could not be parsed and "
                f"{result.failed_lookups} names could not be looked up, so answers may be "
                "incomplete.\n",
                file=sys.stderr,
            )
        model = config.understand.intent_model
        embedder = Embedder(client, model, graph, show_progress) if model else None
        yield Workspace(project, queries, client, config, embedder, graph)


def show_progress(stage: str, done: int, total: int, unit: str = "files") -> None:
    if sys.stderr.isatty():
        end = "\n" if done == total else ""
        print(f"\r{stage} {done:,}/{total:,} {unit}", end=end, file=sys.stderr, flush=True)


def show_note(text: str) -> None:
    print(f"- {text}", file=sys.stderr)


def show_status(text: str) -> None:
    """Show a temporary message on the current line, replacing the one before."""
    if sys.stderr.isatty():
        print(f"\r{text:<40}" + ("" if text else "\r"), end="", file=sys.stderr, flush=True)


# Answers from the graph


def answer_from_graph(reading: Reading, workspace: Workspace) -> str:
    queries, settings = workspace.queries, workspace.config.understand
    targets = [list(group) for group in reading.targets]
    depth = settings.max_graph_depth
    tests = settings.show_tests or asks_about_tests(reading.text)
    if reading.intent == "overview":
        text = report.overview(queries.overview())
    elif reading.intent == "uses":
        text = report.uses(queries, targets[0], queries.uses(targets[0], depth), tests)
    elif reading.intent == "calls":
        text = report.calls(queries, targets[0], queries.calls(targets[0], depth))
    elif reading.intent == "path":
        text = report.path(queries, *targets)
    elif reading.intent == "methods":
        text = report.methods(queries, targets[0])
    elif reading.intent == "show":
        text = report.show(queries, targets[0])
    elif targets:
        text = report.location(targets[0])
    else:
        text = _search(reading.text, workspace, tests)
    return report.printable(text)


def _search(text: str, workspace: Workspace, tests: bool) -> str:
    queries = workspace.queries
    if workspace.embedder:
        try:
            matches = meaning.search(text, queries, workspace.embedder, with_tests=tests)
            return report.search(queries, matches)
        except ModelError as exc:
            print(f"Note: searching by words only. {exc}\n", file=sys.stderr)
    return report.search(queries, queries.search(text, with_tests=tests))


# Typed questions


def read_question(
    text: str,
    workspace: Workspace,
    choose: Chooser,
    *,
    follow_up: bool = False,
    topic: tuple[Node, ...] | None = None,
) -> Reading | None:
    """Work out what a typed question asks. None if there is nobody to choose a suggestion.

    The model takes a while, so it only gets a question (with the intent "open") that names no code
    and matches nothing else, or that the user wants it to answer. In a follow-up question, "it" is
    the topic: the code that the conversation is about.
    """
    queries, embedder = workspace.queries, workspace.embedder
    if asked := FOR_MODEL.match(text):
        return Reading("open", text[asked.end() :].strip())
    problem = reading = None
    for_model = needs_model(text)
    clear = guess.replace_pronoun(text, topic, queries) if topic else None
    try:
        reading = match_rules(clear or text, queries)
    except NameNotFound as exc:
        problem = exc
    if reading and not workspace.config.understand.confirm_match:
        print(f"{reading.question(queries)}\n")
        return reading
    readings = [reading] if reading else guess.suggest(text, queries)
    if clear and not readings and not for_model and guess.asks_about_code(clear, queries):
        readings = guess.suggest(clear, queries)
    if problem and not readings:
        raise problem
    # Follow-up questions such as "and is that good?" are too short to compare by meaning.
    if not readings and not follow_up and embedder and text.strip() and not for_model:
        try:
            readings = meaning.suggest(text, queries, embedder)
        except ModelError as exc:
            print(f"Note: only checked for known wordings. {exc}\n", file=sys.stderr)
    if not readings:
        print("This matches no question about the code graph, so the model will answer it.")
        return Reading("open", text)
    message = "Is this your question?" if reading else "Did you mean one of these?"
    options = [item.question(queries) for item in readings]
    choice = choose(message, options, reading is not None, for_model)
    if choice is None:
        return None
    return Reading("open", text) if choice == "model" else readings[choice]


# Answers from the model


class MarkdownPrinter:
    """Prints Markdown as it arrives: formatted one paragraph at a time, or as is for a file."""

    def __init__(self) -> None:
        self._console = Console() if sys.stdout.isatty() else None
        self._waiting = ""

    def feed(self, text: str) -> None:
        if not self._console:
            print(text, end="", flush=True)
            return
        self._waiting += text
        while (end := self._paragraph_end()) is not None:
            self._show(self._waiting[:end])
            self._waiting = self._waiting[end:]

    def _paragraph_end(self) -> int | None:
        """The end of the first paragraph. Blank lines inside a code block do not end it."""
        fenced, position = False, 0
        for line in self._waiting.splitlines(keepends=True):
            position += len(line)
            if line.lstrip().startswith(("```", "~~~")):
                fenced = not fenced
            elif not line.strip() and line.endswith("\n") and not fenced:
                return position
        return None

    def _show(self, text: str) -> None:
        if text.strip():
            self._console.print(Markdown(text, hyperlinks=False))
            self._console.print()

    def close(self) -> None:
        if self._console:
            self._show(self._waiting)
            self._waiting = ""
        else:
            print()


def explain(
    reading: Reading,
    workspace: Workspace,
    earlier: Sequence[tuple[str, str]] = (),
    keep: Sequence[Node] = (),
    think_longer: bool = False,
) -> Answer:
    """Stream an explanation by the model, then check the code it cites.

    Follow-up questions pass the earlier questions and answers, and the code they were about.
    think_longer removes the limit on thinking.
    """
    client, config, queries = workspace.client, workspace.config, workspace.queries
    print()
    answer = Answer()
    printer = MarkdownPrinter()
    parts: list[str] = []
    finish_reason = None
    try:
        context = client.context_size(client.resolve()).tokens
        prompt = understand.prepare(
            reading, queries, client, config, workspace.embedder, context, show_note, earlier, keep
        )
        answer.main_code = prompt.main
        show_note(
            f"Sending {len(prompt.shown)} pieces of code and {len(prompt.outlined)} outlines "
            f"(about {prompt.tokens:,} tokens) to {config.model.name}\n"
        )
        output = output_limit(context, config.model.max_output_tokens)
        thinking = 0 if think_longer else config.model.max_thinking_tokens
        started = time.monotonic()
        # Closing the stream makes LM Studio stop working on an answer that was cancelled.
        with closing(client.chat(prompt.messages, output, max_thinking=thinking)) as chunks:
            for chunk in chunks:
                if chunk.kind == "thinking" and not parts:
                    seconds = int(time.monotonic() - started)
                    show_status(f"Thinking for {seconds} s (Ctrl-C to cancel)")
                elif chunk.kind == "text":
                    if not parts:
                        show_status("")
                    parts.append(report.printable(chunk.text))
                    printer.feed(parts[-1])
                elif chunk.kind == "end":
                    finish_reason = chunk.finish_reason
    except (ModelError, PromptTooLarge, KeyboardInterrupt) as exc:
        show_status("")
        answer.text = "".join(parts)
        answer.cancelled = isinstance(exc, KeyboardInterrupt)
        answer.failed = not answer.cancelled
        if parts:
            printer.close()
            print("\n[This answer is incomplete.]")
        print("Cancelled." if answer.cancelled else exc, file=sys.stderr)
        return answer
    printer.close()
    answer.text = "".join(parts)
    answer.complete = finish_reason != "length"
    if not answer.complete:
        print("\n[This answer was cut off. Increase model.max_output_tokens.]")
    if problems := check_citations(answer.text, prompt, queries):
        print("\nCheck these references, which may be wrong:")
        for problem in problems:
            print(f"  {problem}")
    return answer
