"""Command-line entry point."""

import argparse
import sqlite3
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from local_coder import __version__, report
from local_coder.config import DEFAULT_CONFIG_PATH, Config, ConfigError, create_if_missing, load
from local_coder.graph.indexer import refresh
from local_coder.graph.queries import CodeQueries, NameNotFound
from local_coder.graph.store import CodeGraph, graph_path
from local_coder.model import ModelClient, ModelError, ModelInfo, ModelNotReady
from local_coder.project import Project, ProjectError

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
    group = parser.add_argument_group("questions answered without a model")
    group.add_argument(
        "--project", type=Path, default=Path("."), help="project folder (default: current)"
    )
    question = group.add_mutually_exclusive_group()
    question.add_argument("--overview", action="store_true", help="entry points and structure")
    question.add_argument("--uses", metavar="NAME", help="who uses it, and what might break?")
    question.add_argument("--calls", metavar="NAME", help="what does it call and use?")
    question.add_argument(
        "--path", nargs=2, metavar=("FROM", "TO"), help="how does one function reach another?"
    )
    question.add_argument("--search", metavar="TEXT", help="find code by name or description")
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
    output = config.model.max_output_tokens
    print(f"Context  {context.tokens:,} tokens ({context.note})")
    print(f"Output   {output:,} tokens at most")
    if output >= context.tokens:
        print("\nmodel.max_output_tokens leaves no room for a prompt. Lower it.")
        return 1
    return 0


def _counts(items: Sequence[str]) -> str:
    return ", ".join(f"{count:,} {name}" for name, count in Counter(items).most_common()) or "none"


def _show_progress(stage: str, done: int, total: int) -> None:
    if sys.stderr.isatty():
        end = "\n" if done == total else ""
        print(f"\r{stage} {done:,}/{total:,} files", end=end, file=sys.stderr, flush=True)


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


def ask(args: argparse.Namespace, depth: int) -> int:
    """Refresh the graph, then answer one question from it."""
    try:
        project = Project(args.project)
        with CodeGraph(graph_path(GRAPH_DIR, project.root)) as graph:
            result = refresh(project, graph, _show_progress)
            queries = CodeQueries(graph, project)
    except (ProjectError, OSError, sqlite3.Error) as exc:
        print(f"Could not index {args.project}: {exc}", file=sys.stderr)
        return 1
    if result.failed_lookups or result.unparsed:
        print(
            f"Note: {len(result.unparsed)} files could not be parsed and {result.failed_lookups} "
            "names could not be looked up, so answers may be incomplete.\n",
            file=sys.stderr,
        )
    try:
        if args.overview:
            print(report.overview(queries.overview()))
        elif args.uses:
            target = queries.find(args.uses)
            print(report.uses(queries, target, queries.uses(target, depth)))
        elif args.calls:
            target = queries.find(args.calls)
            print(report.calls(queries, target, queries.calls(target, depth)))
        elif args.path:
            start, end = (queries.find(name) for name in args.path)
            print(report.path(queries, start, end))
        else:
            print(report.search(queries, queries.search(args.search)))
    except NameNotFound as exc:
        print(exc, file=sys.stderr)
        return 1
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
    if args.overview or args.uses or args.calls or args.path or args.search:
        return ask(args, config.understand.max_graph_depth)
    if not args.check:
        print("The interview is not built yet. See --help for what works.")
        return 0
    with ModelClient(config) as client:
        try:
            return check(config, client)
        except KeyboardInterrupt:
            return 130
