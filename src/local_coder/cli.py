"""Command-line entry point."""

import argparse
import sqlite3
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from local_coder import __version__
from local_coder.config import DEFAULT_CONFIG_PATH, Config, ConfigError, create_if_missing, load
from local_coder.console import (
    ASK_MODEL,
    WorkspaceError,
    answer_from_graph,
    explain,
    open_workspace,
    read_question,
    show_progress,
)
from local_coder.context import output_limit
from local_coder.fixing import fix_test, undo_last
from local_coder.graph.indexer import refresh
from local_coder.graph.queries import CodeQueries, NameNotFound
from local_coder.graph.store import CodeGraph, graph_path
from local_coder.intent import Reading
from local_coder.interview import Interview
from local_coder.model import ModelClient, ModelError, ModelInfo, ModelNotReady
from local_coder.project import Project, ProjectError
from local_coder.prompts import TerminalPrompts

HOME = DEFAULT_CONFIG_PATH.parent
GRAPH_DIR = DEFAULT_CONFIG_PATH.parent / "graphs"
SESSION_DIR = DEFAULT_CONFIG_PATH.parent / "sessions"

FLAG_SETTINGS = {
    "base_url": "server.base_url",
    "model": "model.name",
    "max_output_tokens": "model.max_output_tokens",
    "max_thinking_tokens": "model.max_thinking_tokens",
    "context_tokens": "model.context_tokens",
    "depth": "understand.max_graph_depth",
}


def _context_value(text: str) -> int | str:
    return text if text == "auto" else int(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-coder",
        description="Understand a Python project, using its code graph and a small local model. "
        "Without a question or command, starts an interview.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--check", action="store_true", help="check the config, server and model")
    parser.add_argument(
        "--index", type=Path, metavar="FOLDER", help="build or refresh a project's code graph"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="config file (default: %(default)s)",
    )
    group = parser.add_argument_group("questions about a project")
    group.add_argument(
        "--project", type=Path, help="project folder (default: current; asked for in the interview)"
    )
    question = group.add_mutually_exclusive_group()
    question.add_argument("--ask", metavar="QUESTION", help="ask in your own words")
    question.add_argument("--overview", action="store_true", help="entry points and structure")
    question.add_argument("--uses", metavar="NAME", help="who uses it, and what might break?")
    question.add_argument("--calls", metavar="NAME", help="what does it call and use?")
    question.add_argument(
        "--path", nargs=2, metavar=("FROM", "TO"), help="how does one function reach another?"
    )
    question.add_argument("--show", metavar="NAME", help="show its code")
    question.add_argument("--search", metavar="TEXT", help="find code by name or description")
    group.add_argument(
        "--explain", action="store_true", help="also let the model explain the answer"
    )
    group.add_argument("--depth", type=int, help="understand.max_graph_depth for this run")
    group = parser.add_argument_group("changing a project")
    change = group.add_mutually_exclusive_group()
    change.add_argument(
        "--fix", nargs="?", const="", metavar="TEST",
        help="find a fix for a failing test, given by its name or a part of it",
    )  # fmt: skip
    change.add_argument("--undo", action="store_true", help="undo the last change to the project")
    group.add_argument(
        "--test-python",
        metavar="PATH",
        help="the Python to run this project's tests with, from now on",
    )
    group = parser.add_argument_group("overrides for this run")
    group.add_argument("--base-url", help="server.base_url")
    group.add_argument("--model", help="model.name")
    group.add_argument("--max-output-tokens", type=int, help="model.max_output_tokens")
    group.add_argument(
        "--max-thinking-tokens", type=int, help="model.max_thinking_tokens, or 0 for no limit"
    )
    group.add_argument(
        "--context-tokens", type=_context_value, help='model.context_tokens: a number or "auto"'
    )
    return parser


def _describe(model: ModelInfo) -> str:
    state = {True: "loaded", False: "not loaded", None: "load state unknown"}[model.loaded]
    if model.context_tokens:
        state += f", {model.context_tokens:,} token context"
    return f"{model.id} ({state})"


def check(config: Config, client: ModelClient) -> int:
    """Report whether the configured server and model are usable. Never loads a model."""
    try:
        models = client.list_models()
    except ModelError as exc:
        print(f"Server   FAILED\n{exc}")
        return 1
    print(f"Server   ok      {config.server.base_url}")

    try:
        model = client.resolve(models)
    except ModelNotReady as exc:
        print(f"Model    FAILED\n{exc}\n\nAvailable models:")
        for item in sorted(models, key=lambda item: not item.loaded):
            print(f"  {_describe(item)}")
        if not models:
            print("  none")
        return 1
    status = "ok     " if model.loaded else "unknown"
    print(f"Model    {status} {model.id}")
    if model.loaded is None:
        print("         LM Studio did not say whether this model is loaded.")

    context = client.context_size(model)
    output = output_limit(context.tokens, config.model.max_output_tokens)
    note = "" if output == config.model.max_output_tokens else ", half of the context"
    print(f"Context  {context.tokens:,} tokens ({context.note})")
    print(f"Output   {output:,} tokens at most{note}")
    if limit := config.model.max_thinking_tokens:
        try:
            works = client.limits_thinking() if model.loaded else None
        except ModelError as exc:
            print(f"Thinking FAILED\n{exc}")
            return 1
        notes = {
            True: "",
            False: "\n         WARNING: the model ignores this limit, so answers can take longer.",
            None: " (not tested, because the model did not think)",
        }
        if not model.loaded:
            notes[None] = " (not tested)"
        print(f"Thinking {limit:,} tokens at most{notes[works]}")
    else:
        print("Thinking no limit")
    return 0


def _counts(items: Sequence[str]) -> str:
    return ", ".join(f"{count:,} {name}" for name, count in Counter(items).most_common()) or "none"


def index(folder: Path) -> int:
    """Refresh a project's code graph and summarise it."""
    try:
        project = Project(folder)
        path = graph_path(GRAPH_DIR, project.root)
        started = time.perf_counter()
        with CodeGraph(path) as graph:
            result = refresh(project, graph, show_progress)
            elapsed = time.perf_counter() - started
            nodes, edges = graph.nodes(), graph.edges()
    except (ProjectError, OSError, sqlite3.Error) as exc:
        print(f"Could not index {folder}: {exc}", file=sys.stderr)
        return 1

    print(f"Project  {project.root}")
    print(f"Graph    {path}")
    print(
        f"Files    {result.added} added, {result.changed} changed, {result.removed} removed, "
        f"{result.unchanged} unchanged; {result.linked} linked ({elapsed:.2f}s)"
    )
    print(f"Nodes    {_counts([node.kind for node in nodes])}")
    print(f"Edges    {_counts([edge.kind for edge in edges])}")
    print(f"Calls    {_counts([edge.confidence for edge in edges if edge.kind == 'calls'])}")
    if result.failed_lookups:
        print(f"Warning  jedi failed on {result.failed_lookups:,} names; some links may be missing")
    for record in result.unparsed:
        print(f"Unparsed {record.path}: {record.error}")
    if not any(node.kind == "module" for node in nodes):
        print("\nNo Python files found.")
        return 1
    return 0


def answer(args: argparse.Namespace, config: Config) -> int:
    """Answer one question given by flags."""
    try:
        with open_workspace(args.project or Path("."), config, GRAPH_DIR) as workspace:
            if args.ask:
                reading = read_question(args.ask, workspace, choose_by_number)
            else:
                reading = _reading_from_flags(args, workspace.queries)
            if reading is None:
                return 1
            if reading.intent != "open":
                print(answer_from_graph(reading, workspace))
            if reading.intent == "open" or args.explain:
                result = explain(reading, workspace)
                return 130 if result.cancelled else int(result.failed)
    except (WorkspaceError, NameNotFound) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


def choose_by_number(
    message: str, options: Sequence[str], certain: bool, for_model: bool
) -> int | str | None:
    """Let the user choose. Without a terminal, only a clear question is accepted."""
    print(message)
    for number, option in enumerate(options, 1):
        print(f"  {number}  {option}")
    print(f"  m  {ASK_MODEL}")
    if not sys.stdin.isatty():
        if certain:
            print()
            return 0
        if for_model:
            print()
            return "model"
        print(
            "\nThere is no terminal to choose in. Ask again using one of the wordings above, "
            'or start with "model:" to ask the model.'
        )
        return None
    default = "m" if for_model else "1"
    while True:
        choice = input(f"Choose [{default}]: ").strip().lower() or default
        if choice == "m":
            return "model"
        if choice in map(str, range(1, len(options) + 1)):
            print()
            return int(choice) - 1


def _reading_from_flags(args: argparse.Namespace, queries: CodeQueries) -> Reading:
    if args.overview:
        return Reading("overview", "")
    if args.search:
        return Reading("search", args.search)
    intent, names = next(
        (intent, names)
        for intent, names in (
            ("uses", [args.uses]),
            ("calls", [args.calls]),
            ("show", [args.show]),
            ("path", args.path or [None]),
        )
        if names[0]
    )
    return Reading(intent, "", tuple(tuple(queries.find(name)) for name in names))


def change(args: argparse.Namespace, config: Config) -> int:
    """Fix a test, or undo the last fix."""
    folder = args.project or Path(".")
    try:
        if args.undo:
            return undo_last(folder, HOME)
        with open_workspace(folder, config, GRAPH_DIR) as workspace:
            return fix_test(args.fix, workspace, args.test_python, HOME)
    except (WorkspaceError, ProjectError) as exc:
        print(exc, file=sys.stderr)
        return 1


def interview(folder: Path | None, config: Config) -> int:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("The interview needs a terminal. See --help for questions as flags.", file=sys.stderr)
        return 2
    try:
        Interview(TerminalPrompts(), config, GRAPH_DIR, SESSION_DIR, HOME).run(folder)
    except (KeyboardInterrupt, EOFError):
        return 130
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    path = args.config.expanduser()
    overrides = {
        setting: getattr(args, flag)
        for flag, setting in FLAG_SETTINGS.items()
        if getattr(args, flag) is not None
    }
    try:
        created = create_if_missing(path)
        config = load(path, overrides)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2

    if created or args.check or args.index:
        print(f"Config   {'created' if created else 'ok     '} {path}")
    if args.index:
        return index(args.index)
    if args.fix is not None or args.undo:
        try:
            return change(args, config)
        except (KeyboardInterrupt, EOFError):
            print("\nCancelled." + ("" if args.undo else " Nothing was changed."), file=sys.stderr)
            return 130
    if any((args.ask, args.overview, args.uses, args.calls, args.path, args.show, args.search)):
        try:
            return answer(args, config)
        except (KeyboardInterrupt, EOFError):
            print()
            return 130
    if not args.check:
        return interview(args.project, config)
    with ModelClient(config) as client:
        try:
            return check(config, client)
        except KeyboardInterrupt:
            return 130
