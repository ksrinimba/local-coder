"""Turn query results into plain text."""

import unicodedata
from collections.abc import Iterable, Sequence

from local_coder.graph.queries import Calls, CodeQueries, Link, Match, Overview, Uses
from local_coder.graph.store import Edge, Node

MAX_ROWS = 40
MAX_SOURCE_LINES = 300
USED_BY = {
    "calls": "calls it",
    "inherits": "inherits from it",
    "decorated_by": "decorated by it",
    "references": "refers to it",
    "overrides": "overrides it",
    "imports": "imports it",
    "sets": "sets it",
    "reads": "reads it",
}
USING = {
    "calls": "calls",
    "inherits": "inherits from",
    "decorated_by": "decorated by",
    "references": "refers to",
}


def printable(text: str) -> str:
    """Remove control characters, which could change the terminal, from project or model text."""
    return "".join(char for char in text if char in "\n\t" or unicodedata.category(char) != "Cc")


def _place(node: Node) -> str:
    if node.kind == "module":
        return node.id
    lines = f"{node.start_line}"
    if node.end_line != node.start_line:
        lines += f"-{node.end_line}"
    return f"{node.file}:{lines}"


def _name(node: Node) -> str:
    return f"module {node.qualified_name}" if node.kind == "module" else node.qualified_name


def _plural(count: int, word: str) -> str:
    return f"{count:,} {word}{'' if count == 1 else 's'}"


def _table(rows: Sequence[Sequence[str]]) -> list[str]:
    shown = rows[:MAX_ROWS]
    widths = [min(max(map(len, column)), 60) for column in zip(*shown, strict=True)]
    lines = [
        "  "
        + "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in shown
    ]
    if len(rows) > MAX_ROWS:
        lines.append(f"  ... and {len(rows) - MAX_ROWS:,} more")
    return lines


def _section(title: str, rows: Sequence[Sequence[str]]) -> list[str]:
    return ["", title, *_table(rows)] if rows else []


def _heading(targets: Iterable[Node]) -> list[str]:
    lines = []
    for node in targets:
        lines.append(f"{_name(node)}  ({_place(node)})")
        if node.docstring:
            lines.append(f"  {node.docstring.splitlines()[0]}")
    return lines


def _untraced(title: str, edges: Sequence[Edge], queries: CodeQueries) -> list[str]:
    rows = [
        (edge.target_name, f"{queries.nodes[edge.source_id].file}:{edge.line}") for edge in edges
    ]
    return _section(title, rows)


def uses(queries: CodeQueries, targets: list[Node], result: Uses, show_tests: bool) -> str:
    def row(link: Link) -> tuple[str, ...]:
        how = USED_BY[link.kind] if link.depth == 1 else f"through {link.via.qualified_name}"
        return (
            _name(link.node),
            how + ("" if link.sure else " (possibly)"),
            f"{link.node.file}:{link.line}",
        )

    links = result.direct_and_indirect
    lines = _heading(targets)
    lines += _section("Used directly by", [row(link) for link in links if link.depth == 1])
    lines += _section("Used indirectly by", [row(link) for link in links if link.depth > 1])
    if not links:
        lines += ["", "No uses found outside tests." if result.tests else "No uses found."]
    if show_tests:
        lines += _section("Tests that reach it", [row(link) for link in result.tests])
    elif result.tests:
        count = _plural(len(result.tests), "place")
        hint = f'ask "which tests cover {targets[0].qualified_name}?" to list them'
        lines += ["", f"Tests: reached from {count} in test files ({hint})"]
    if not result.tests:
        lines += ["", "Tests: not reached from any test file"]
    lines += _untraced("Calls with this name that could not be traced", result.possible, queries)
    lines += ["", "Uses through fixtures, plugins or getattr() may be missing."]
    return "\n".join(lines)


def methods(queries: CodeQueries, targets: list[Node]) -> str:
    """Who uses each method of a class, or each function of a module, outside of tests."""
    rows, unused = [], []
    inside = queries.methods(targets)
    for method in inside:
        links = queries.uses([method], 1).direct_and_indirect
        for number, link in enumerate(links):
            how = USED_BY[link.kind] + ("" if link.sure else " (possibly)")
            place = f"{link.node.file}:{link.line}"
            rows.append(("" if number else method.name, _name(link.node), how, place))
        if not links:
            unused.append(method.name)
    lines = _heading(targets) + _section("Its methods are used directly by", rows)
    if not inside:
        lines += ["", "It defines no functions or methods."]
    if unused:
        lines += ["", f"No uses found outside tests: {', '.join(unused)}"]
    return "\n".join([*lines, "", "Uses through fixtures, plugins or getattr() may be missing."])


def show(queries: CodeQueries, targets: list[Node]) -> str:
    """The source, or the contents of a file."""
    lines = []
    for node in targets:
        if node.kind == "module":
            rows = [
                (_place(child), child.signature or child.name) for child in queries.contents(node)
            ]
            lines += [*_heading([node]), *_section("Contents", rows), ""]
            continue
        source = queries.source(node).split("\n")
        lines += [f"{_name(node)}  ({_place(node)})", ""]
        lines += [
            f"{number:5}  {line}".rstrip()
            for number, line in enumerate(source[:MAX_SOURCE_LINES], node.start_line)
        ]
        if len(source) > MAX_SOURCE_LINES:
            lines.append(f"  ... and {len(source) - MAX_SOURCE_LINES:,} more lines")
        lines.append("")
    return "\n".join(lines).rstrip()


def calls(queries: CodeQueries, targets: list[Node], result: Calls) -> str:
    def row(link: Link) -> tuple[str, ...]:
        how = USING[link.kind] if link.depth == 1 else f"through {link.via.qualified_name}"
        return _name(link.node), how + ("" if link.sure else " (possibly)"), _place(link.node)

    lines = _heading(targets)
    lines += _section("Uses directly", [row(link) for link in result.links if link.depth == 1])
    lines += _section("Uses indirectly", [row(link) for link in result.links if link.depth > 1])
    if not result.links:
        lines += ["", "It uses no other code in this project."]
    if result.libraries:
        lines += ["", f"Libraries: {', '.join(result.libraries)}"]
    lines += _untraced("Calls that could not be traced", result.untraced, queries)
    return "\n".join(lines)


def path(queries: CodeQueries, start: list[Node], end: list[Node]) -> str:
    steps = queries.path(start, end)
    first, last = _name(start[0]), _name(end[0])
    if steps == []:
        return f"{first} and {last} are the same code, or one contains the other."
    if steps is None:
        lines = [f"No path found from {first} to {last}."]
        if queries.path(end, start):
            lines.append(f"There is one the other way: --path {end[0].id} {start[0].id}")
        else:
            lines.append("They may still be connected in ways that cannot be traced.")
        return "\n".join(lines)
    lines = [f"{_name(steps[0].via)}  ({_place(steps[0].via)})"]
    for step in steps:
        note = "" if step.sure else ", possibly"
        lines.append(
            f"  {'  ' * (step.depth - 1)}{USING[step.kind]} {_name(step.node)}  "
            f"(line {step.line}{note}; {_place(step.node)})"
        )
    return "\n".join(lines)


def location(targets: list[Node]) -> str:
    return "\n".join(_heading(targets))


def search(queries: CodeQueries, matches: list[Match]) -> str:
    if not matches:
        return "Nothing matches."
    rows = []
    for match in matches:
        summary = (match.node.docstring or "").partition("\n")[0]
        rows.append((_name(match.node), _place(match.node), summary[:60]))
    return "\n".join(_table(rows))


def overview(result: Overview) -> str:
    lines = [f"{_plural(result.files, 'Python file')}, {_plural(result.test_files, 'test file')}"]
    rows = [
        (item.label, f"{_name(item.node)}  ({_place(item.node)})" if item.node else "not found")
        for item in result.entry_points
    ]
    lines += _section("Entry points", rows)
    lines += _section(
        "Modules most others depend on",
        [(node.qualified_name, _plural(count, "file"), node.id) for node, count in result.central],
    )
    lines += _section(
        "Most used code",
        [(_name(node), _plural(count, "use"), _place(node)) for node, count in result.key_code],
    )
    if len(result.layers) > 1:
        lines += ["", "Layers (each imports only from those below it, or within a cycle)"]
        for layer in result.layers:
            names = [node.qualified_name for node in layer]
            more = f", and {len(names) - 12} more" if len(names) > 12 else ""
            lines.append(f"  {', '.join(names[:12])}{more}")
    lines += _section(
        "Import cycles",
        [(", ".join(node.qualified_name for node in cycle),) for cycle in result.cycles],
    )
    if result.libraries:
        lines += ["", f"Third-party libraries: {', '.join(result.libraries[:20])}"]
    lines += _section(
        "Could not be parsed", [(record.path, record.error or "") for record in result.unparsed]
    )
    return "\n".join(lines)
