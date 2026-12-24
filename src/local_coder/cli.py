"""Command-line entry point."""

import argparse
import sqlite3
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from local_coder import __version__, meaning, report
from local_coder.config import (
    DEFAULT_CONFIG_PATH,
    Config,
    ConfigError,
    UnderstandConfig,
    create_if_missing,
    load,
)
from local_coder.context import MARGIN, PromptTooLarge, check_citations, output_limit
from local_coder.graph.indexer import refresh
from local_coder.graph.queries import CodeQueries, NameNotFound
from local_coder.graph.store import CodeGraph, graph_path
from local_coder.intent import Reading, asks_about_tests, match_rules, needs_model
from local_coder.meaning import Embedder
from local_coder.model import ModelClient, ModelError, ModelInfo, ModelNotReady
from local_coder.project import Project, ProjectError
from local_coder.workflows import understand

GRAPH_DIR = DEFAULT_CONFIG_PATH.parent / "graphs"

FLAG_SETTINGS = {
    "base_url": "server.base_url",
    "model": "model.name",
    "max_output_tokens": "model.max_output_tokens",
    "context_tokens": "model.context_tokens",
    "depth": "understand.max_graph_depth",
}


def _context_value(text: str) -> int | str:
    return text if text == "auto" else int(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-coder",
        description="Interview-driven Python coding agent for small local models.",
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
        "--project", type=Path, default=Path("."), help="project folder (default: current)"
    )
    question = group.add_mutually_exclusive_group()
    question.add_argument("--ask", metavar="QUESTION", help="ask in your own words")
    question.add_argument("--overview", action="store_true", help="entry points and structure")
    question.add_argument("--uses", metavar="NAME", help="who uses it, and what might break?")
    question.add_argument("--calls", metavar="NAME", help="what does it call and use?")
    question.add_argument(
        "--path", nargs=2, metavar=("FROM", "TO"), help="how does one function reach another?"
    )
    question.add_argument("--search", metavar="TEXT", help="find code by name or description")
    group.add_argument(
        "--explain", action="store_true", help="also let the model explain the answer"
    )
    group.add_argument("--depth", type=int, help="understand.max_graph_depth for this run")
    group = parser.add_argument_group("overrides for this run")
    group.add_argument("--base-url", help="server.base_url")
    group.add_argument("--model", help="model.name")
    group.add_argument("--max-output-tokens", type=int, help="model.max_output_tokens")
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
    return 0


def _counts(items: Sequence[str]) -> str:
    return ", ".join(f"{count:,} {name}" for name, count in Counter(items).most_common()) or "none"


def _show_progress(stage: str, done: int, total: int, unit: str = "files") -> None:
    if sys.stderr.isatty():
        end = "\n" if done == total else ""
        print(f"\r{stage} {done:,}/{total:,} {unit}", end=end, file=sys.stderr, flush=True)


def index(folder: Path) -> int:
    """Refresh a project's code graph and summarise it."""
    try:
        project = Project(folder)
        path = graph_path(GRAPH_DIR, project.root)
        started = time.perf_counter()
        with CodeGraph(path) as graph:
            result = refresh(project, graph, _show_progress)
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
    """Refresh the graph, then answer one question from it."""
    try:
        project = Project(args.project)
        graph = CodeGraph(graph_path(GRAPH_DIR, project.root))
    except (ProjectError, OSError, sqlite3.Error) as exc:
        print(f"Could not index {args.project}: {exc}", file=sys.stderr)
        return 1
    with graph, ModelClient(config) as client:
        try:
            result = refresh(project, graph, _show_progress)
            queries = CodeQueries(graph, project)
        except (ProjectError, OSError, sqlite3.Error) as exc:
            print(f"Could not index {args.project}: {exc}", file=sys.stderr)
            return 1
        if result.failed_lookups or result.unparsed:
            print(
                f"Note: {len(result.unparsed)} files could not be parsed and "
                f"{result.failed_lookups} names could not be looked up, so answers may be "
                "incomplete.\n",
                file=sys.stderr,
            )
        model = config.understand.intent_model
        embedder = Embedder(client, model, graph, _show_progress) if model else None
        try:
            if args.ask:
                confirm = config.understand.confirm_match
                reading = read_question(args.ask, queries, embedder, confirm)
            else:
                reading = _reading_from_flags(args, queries)
            if reading is None:
                return 1
            if reading.intent != "open":
                print(report.printable(_result(reading, queries, embedder, config.understand)))
            if reading.intent == "open" or args.explain:
                return explain(reading, queries, embedder, client, config)
        except NameNotFound as exc:
            print(exc, file=sys.stderr)
            return 1
    return 0


def _note(text: str) -> None:
    print(f"- {text}", file=sys.stderr)


def _show_status(text: str) -> None:
    """Show a temporary message on the current line, replacing the one before."""
    if sys.stderr.isatty():
        print(f"\r{text:<20}" + ("" if text else "\r"), end="", file=sys.stderr, flush=True)


def explain(
    reading: Reading,
    queries: CodeQueries,
    embedder: Embedder | None,
    client: ModelClient,
    config: Config,
) -> int:
    """Stream an explanation by the model, then check the code it cites."""
    print()
    parts: list[str] = []
    finish_reason = None
    try:
        context = client.context_size(client.resolve()).tokens
        prompt = understand.prepare(reading, queries, client, config, embedder, context, _note)
        _note(
            f"Sending {len(prompt.shown)} pieces of code and {len(prompt.outlined)} outlines "
            f"(about {prompt.tokens:,} tokens) to {config.model.name}\n"
        )
        room = int(context * (1 - MARGIN)) - prompt.tokens
        output = output_limit(context, config.model.max_output_tokens)
        for chunk in client.chat(prompt.messages, output, most_tokens=room):
            if chunk.kind == "thinking" and not parts:
                _show_status("Thinking...")
            elif chunk.kind == "text":
                if not parts:
                    _show_status("")
                parts.append(report.printable(chunk.text))
                print(parts[-1], end="", flush=True)
            elif chunk.kind == "end":
                finish_reason = chunk.finish_reason
    except (ModelError, PromptTooLarge) as exc:
        _show_status("")
        if parts:
            print("\n\n[This answer is incomplete.]")
        print(exc, file=sys.stderr)
        return 1
    print()
    if finish_reason == "length":
        print("\n[This answer was cut off. Increase model.max_output_tokens.]")
    if problems := check_citations("".join(parts), prompt, queries):
        print("\nCheck these references, which may be wrong:")
        for problem in problems:
            print(f"  {problem}")
    return 0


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
            ("path", args.path or [None]),
        )
        if names[0]
    )
    return Reading(intent, "", tuple(tuple(queries.find(name)) for name in names))


def _result(
    reading: Reading, queries: CodeQueries, embedder: Embedder | None, settings: UnderstandConfig
) -> str:
    targets = [list(group) for group in reading.targets]
    depth = settings.max_graph_depth
    tests = settings.show_tests or asks_about_tests(reading.text)
    if reading.intent == "overview":
        return report.overview(queries.overview())
    if reading.intent == "uses":
        return report.uses(queries, targets[0], queries.uses(targets[0], depth), tests)
    if reading.intent == "calls":
        return report.calls(queries, targets[0], queries.calls(targets[0], depth))
    if reading.intent == "path":
        return report.path(queries, *targets)
    if targets:
        return report.location(targets[0])
    if embedder:
        try:
            matches = meaning.search(reading.text, queries, embedder, with_tests=tests)
            return report.search(queries, matches)
        except ModelError as exc:
            print(f"Note: searching by words only. {exc}\n", file=sys.stderr)
    return report.search(queries, queries.search(reading.text, with_tests=tests))


def read_question(
    text: str, queries: CodeQueries, embedder: Embedder | None, confirm: bool
) -> Reading | None:
    """Work out what a typed question asks. None if there is nobody to choose a suggestion.

    A question for the model is returned with the intent "open".
    """
    reading = match_rules(text, queries)
    if reading and not confirm:
        print(f"{reading.question(queries)}\n")
        return reading
    readings = [reading] if reading else []
    if not reading and embedder and text.strip() and not needs_model(text):
        try:
            readings = meaning.suggest(text, queries, embedder)
        except ModelError as exc:
            print(f"Note: only checked for known wordings. {exc}\n", file=sys.stderr)
    if not readings:
        print("The code graph alone cannot answer this question, so the model will.")
        return Reading("open", text)

    options = [item.question(queries) for item in readings]
    print("Is this your question?" if reading else "Did you mean one of these?")
    for number, option in enumerate(options, 1):
        print(f"  {number}  {option}")
    print("  m  No, ask the model instead")
    if not sys.stdin.isatty():
        if reading:
            print()
            return reading
        print("\nThere is no terminal to choose in. Ask again using one of the wordings above.")
        return None
    while True:
        choice = input("Choose [1]: ").strip().lower() or "1"
        if choice == "m":
            return Reading("open", text)
        if choice in map(str, range(1, len(options) + 1)):
            print()
            return readings[int(choice) - 1]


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
    if args.ask or args.overview or args.uses or args.calls or args.path or args.search:
        try:
            return answer(args, config)
        except (KeyboardInterrupt, EOFError):
            print()
            return 130
    if not args.check:
        print("The interview is not built yet. See --help for what works.")
        return 0
    with ModelClient(config) as client:
        try:
            return check(config, client)
        except KeyboardInterrupt:
            return 130
