"""Edges worked out from other edges: `overrides` and `tests`."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import PurePosixPath

from local_coder.graph.store import Edge, Node


def override_edges(nodes: Iterable[Node], edges: Sequence[Edge]) -> list[Edge]:
    """Link each method to the nearest inherited method it replaces."""
    by_id = {node.id: node for node in nodes}
    bases: dict[str, list[Edge]] = defaultdict(list)
    for edge in edges:
        if edge.kind == "inherits" and edge.target_id in by_id:
            bases[edge.source_id].append(edge)

    def inherited(owner: str, name: str) -> tuple[Node, bool] | None:
        queue, seen = [(owner, True)], {owner}
        while queue:
            current, sure = queue.pop(0)
            for base in bases[current]:
                if base.target_id in seen:
                    continue
                seen.add(base.target_id)
                certain = sure and base.confidence == "resolved"
                method = by_id.get(f"{base.target_id}.{name}")
                if method and method.kind == "method":
                    return method, certain
                queue.append((base.target_id, certain))
        return None

    result = []
    for edge in edges:
        node = by_id.get(edge.target_id or "")
        if edge.kind != "contains" or node is None or node.kind != "method":
            continue
        if found := inherited(edge.source_id, node.name):
            method, certain = found
            confidence = "resolved" if certain else "inferred"
            result.append(
                Edge(
                    node.id,
                    method.id,
                    method.qualified_name,
                    "overrides",
                    node.start_line,
                    confidence,
                )
            )
    return result


def _in_test_file(path: str) -> bool:
    file = PurePosixPath(path)
    name = file.stem
    return (
        name.startswith("test_")
        or name.endswith("_test")
        or name == "conftest"
        or bool({"test", "tests"} & set(file.parts[:-1]))
    )


def test_edges(nodes: Iterable[Node], edges: Sequence[Edge]) -> list[Edge]:
    """Link test functions to the project code they call directly."""
    by_id = {node.id: node for node in nodes}
    parents = {edge.target_id: edge.source_id for edge in edges if edge.kind == "contains"}

    def test_for(node_id: str | None) -> str | None:
        """The test function that contains this code, if any."""
        while node_id in by_id:
            node = by_id[node_id]
            if node.kind in ("function", "method") and node.name.startswith("test"):
                return node_id if _in_test_file(node.file) else None
            node_id = parents.get(node_id)
        return None

    first: dict[tuple[str, str], Edge] = {}
    calls = (edge for edge in edges if edge.kind == "calls" and edge.target_id in by_id)
    for edge in sorted(calls, key=lambda edge: (edge.confidence != "resolved", edge.line)):
        target = by_id[edge.target_id]
        if target.file is None or _in_test_file(target.file):
            continue
        if test := test_for(edge.source_id):
            first.setdefault(
                (test, target.id),
                Edge(test, target.id, target.qualified_name, "tests", edge.line, edge.confidence),
            )
    return list(first.values())
