"""Answer questions about a project from its code graph, without a model."""

import difflib
import math
import re
import sys
import tomllib
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache, cached_property
from itertools import pairwise

from local_coder.graph.derived import in_test_file
from local_coder.graph.modules import EXTERNAL
from local_coder.graph.store import USAGE_KINDS, Access, CodeGraph, Edge, EdgeKind, FileRecord, Node
from local_coder.project import Project, ProjectError

# When code uses something in several ways, the most telling one is shown.
KIND_ORDER = (
    "calls", "inherits", "decorated_by", "overrides", "references", "imports", "sets", "reads"
)  # fmt: skip
ATTRIBUTE_KINDS = ("reads", "sets")
CONSTRUCTORS = ("__init__", "__new__")
STOP_WORDS = frozenset(
    "a an and are as at be but by can do does for from get gets how i in into is it its me my of "
    "on or that the there this to was what when where which who why will with work works you "
    "code function class method project".split()
)


class NameNotFound(Exception):
    """A name matches nothing, or several unrelated things."""


class AmbiguousName(NameNotFound):
    """A name matches several unrelated things."""


@dataclass(frozen=True)
class Link:
    """One step from a piece of code to something related to it."""

    node: Node
    kind: EdgeKind
    line: int | None  # where the use is written, in the file of the code doing the using
    depth: int
    via: Node  # the node one step closer to what was asked about
    sure: bool  # False if any step was inferred or depends on an override


@dataclass(frozen=True)
class Uses:
    direct_and_indirect: list[Link]
    tests: list[Link]
    possible: list[Edge]  # calls to something with this name that could not be traced


@dataclass(frozen=True)
class Calls:
    links: list[Link]
    libraries: list[str]
    untraced: list[Edge]


@dataclass(frozen=True)
class EntryPoint:
    label: str
    node: Node | None


@dataclass(frozen=True)
class Overview:
    files: int
    test_files: int
    entry_points: list[EntryPoint]
    layers: list[list[Node]]  # modules; each layer only imports from the ones after it
    cycles: list[list[Node]]
    central: list[tuple[Node, int]]  # modules, with how many files depend on them
    key_code: list[tuple[Node, int]]  # functions and classes, with how many uses outside tests
    libraries: list[str]
    unparsed: list[FileRecord]


@dataclass(frozen=True)
class Match:
    node: Node
    score: float


def words(text: str, joined: bool = True) -> list[str]:
    """Split text and identifiers into lowercase word stems: "readFile_paths" -> read file path.

    With joined, neighbouring parts of an identifier are also added as one word, because people
    write "gzip" for GZip and "timeout" for time_out.
    """
    found = []
    for identifier in re.findall(r"\w+", text):
        parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[^\W\d_A-Za-z]+", identifier)
        found += parts
        if joined:
            found += [first + second for first, second in pairwise(parts)]
    return [_stem(part.lower()) for part in found]


def _stem(word: str) -> str:
    for ending, least in (("ies", 5), ("ing", 6), ("ed", 5), ("es", 5), ("s", 4), ("e", 4)):
        if word.endswith(ending) and len(word) >= least and not word.endswith("ss"):
            word = word[: -len(ending)] + ("y" if ending == "ies" else "")
            break
    # limitting -> limit, stopped -> stop
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "sl":
        word = word[:-1]
    return word


class CodeQueries:
    def __init__(self, graph: CodeGraph, project: Project):
        self.project = project
        self.nodes = {node.id: node for node in graph.nodes()}
        self.files = graph.files()
        self._lines: dict[str, list[str]] = {}  # source of the files read so far
        self._out: dict[str, list[Edge]] = defaultdict(list)
        self._in: dict[str, list[Edge]] = defaultdict(list)
        self._children: dict[str, list[str]] = defaultdict(list)
        self._parent: dict[str, str] = {}
        self._replaces: dict[str, list[str]] = defaultdict(list)  # method -> inherited method
        self._replaced_by: dict[str, list[str]] = defaultdict(list)
        self._untraced: dict[str, list[Edge]] = defaultdict(list)
        for edge in graph.edges():
            if edge.kind == "contains":
                self._children[edge.source_id].append(edge.target_id)
                self._parent[edge.target_id] = edge.source_id
            elif edge.kind == "overrides":
                self._replaces[edge.source_id].append(edge.target_id)
                self._replaced_by[edge.target_id].append(edge.source_id)
            elif edge.target_id is None:
                if edge.kind == "calls":
                    self._untraced[edge.target_name.rpartition(".")[2]].append(edge)
                self._out[edge.source_id].append(edge)
            elif edge.kind != "tests":  # the same information as calls
                self._out[edge.source_id].append(edge)
                self._in[edge.target_id].append(edge)
        self._add_attributes(graph.accesses())

    def _add_attributes(self, accesses: list[Access]) -> None:
        """Add a node for each attribute of the project's classes, and links from its uses."""
        setters: dict[tuple[str, str], list[Access]] = defaultdict(list)
        for item in accesses:
            if item.owner_id and item.access == "set":
                setters[item.owner_id, item.name].append(item)

        @cache
        def home(owner: str, name: str) -> str | None:
            """The class that an attribute belongs to: the furthest base class that sets it."""
            family = [owner, *self._closure(owner, bases)]
            if any(f"{item}.{name}" in self.nodes for item in family):
                return None  # a method or property, which has its own links
            return next((item for item in reversed(family) if (item, name) in setters), None)

        bases = defaultdict(list)
        for source_id, edges in list(self._out.items()):
            found = [edge.target_id for edge in edges if edge.kind == "inherits"]
            bases[source_id] = [item for item in found if item in self.nodes]
        owners: dict[str, set[str]] = defaultdict(set)
        for owner, name in list(setters):
            if place := home(owner, name):
                owners[name].add(place)
        added = {}
        for name, places in owners.items():
            for owner in places:
                first = setters[owner, name][0]
                parent = self.nodes[owner]
                added[f"{owner}.{name}"] = Node(
                    f"{owner}.{name}", "attribute", name, f"{parent.qualified_name}.{name}",
                    parent.file, first.line, first.line,
                )  # fmt: skip

        for item in accesses:
            if item.name not in owners:
                continue
            sure, value = True, item.name
            if item.access == "given":
                # Agent(read_only=True) sets Agent.read_only
                called = {
                    edge.target_id
                    for edge in self._out[item.source_id]
                    if edge.kind == "calls" and edge.line == item.line and edge.target_id
                }
                places = {
                    home(class_id, item.name)
                    for class_id in called
                    if self.nodes[class_id].kind == "class" and self._accepts(class_id, item.name)
                }
                value = f"{item.name}={item.value or '...'}"
            elif item.owner_id:
                places = {home(item.owner_id, item.name)}
            else:
                # other.limit: only one class has an attribute with this name
                places = owners[item.name] if len(owners[item.name]) == 1 else set()
                sure = False
            kind = "reads" if item.access == "read" else "sets"
            for place in places - {None}:
                target = f"{place}.{item.name}"
                confidence = "resolved" if sure else "inferred"
                edge = Edge(item.source_id, target, value, kind, item.line, confidence)
                self._in[target].append(edge)
                self._out[item.source_id].append(edge)
        self.nodes |= added

    def _accepts(self, class_id: str, name: str) -> bool:
        """Whether a class takes an argument with this name. Without __init__, it has fields."""
        constructor = self.nodes.get(f"{class_id}.__init__")
        return constructor is None or bool(
            re.search(rf"\b{re.escape(name)}\b", constructor.signature or "")
        )

    # Finding things

    def full_name(self, node: Node) -> str:
        """Dotted name including the module, such as "shop.cart.Cart.pay"."""
        if node.kind in ("module", "external"):
            return node.qualified_name
        return f"{self.nodes[node.file].qualified_name}.{node.qualified_name}"

    @cached_property
    def names(self) -> frozenset[str]:
        """Names of code, with attributes only if they cannot be everyday words."""
        return frozenset(
            node.name
            for node in self.nodes.values()
            if node.kind != "external" and (node.kind != "attribute" or "_" in node.name.strip("_"))
        )

    def is_test(self, node: Node) -> bool:
        return node.file is not None and in_test_file(node.file)

    def find(self, name: str) -> list[Node]:
        """Find what a typed name refers to.

        Returns several nodes only when one name is defined more than once in a file, such as a
        property's getter and setter.
        """
        groups = self.matches(name)
        if len(groups) == 1:
            return groups[0]
        name = name.strip().removesuffix("()")
        if groups:
            keys = sorted(self._without_numbers(group[0].id) for group in groups)
            listing = "\n".join(f"  {key}" for key in keys[:20])
            more = f"\n  and {len(groups) - 20} more" if len(groups) > 20 else ""
            raise AmbiguousName(f"{name!r} matches several things. Use one of:\n{listing}{more}")
        candidates = [node for node in self.nodes.values() if node.kind != "external"]
        known = {node.name: node for node in candidates} | {
            node.qualified_name: node for node in candidates
        }
        close = difflib.get_close_matches(name, known, n=5)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise NameNotFound(f"Nothing in the project is named {name!r}.{hint}")

    def matches(self, name: str) -> list[list[Node]]:
        """Everything that a typed name can refer to, from the closest kind of match.

        Attributes come last, and need a name such as read_only, self.limit or Agent.limit.
        """
        name = name.strip().removesuffix("()")
        nodes = [node for node in self.nodes.values() if node.kind != "external"]
        found = self._matching(name, [node for node in nodes if node.kind != "attribute"])
        if not found and re.search(r"\w[._]\w", name):
            attributes = [node for node in nodes if node.kind == "attribute"]
            found = self._matching(name.removeprefix("self."), attributes)
        return found

    def _matching(self, name: str, candidates: list[Node]) -> list[list[Node]]:
        tests: list[Callable[[Node], bool]] = [
            lambda node: node.id == name,
            lambda node: self.full_name(node) == name,
            lambda node: node.qualified_name == name,
            lambda node: f".{self.full_name(node)}".endswith(f".{name}"),
            lambda node: f"/{node.id}".endswith(f"/{name}"),
            lambda node: f".{self.full_name(node)}".lower().endswith(f".{name.lower()}"),
        ]
        for test in tests:
            groups: dict[str, list[Node]] = defaultdict(list)
            for node in candidates:
                if name and test(node):
                    groups[self._without_numbers(node.id)].append(node)
            if len(groups) > 1:
                # Test helpers often repeat real names.
                real = {key: group for key, group in groups.items() if not self.is_test(group[0])}
                groups = real if len(real) == 1 else groups
            if groups:
                return list(groups.values())
        return []

    @staticmethod
    def _without_numbers(node_id: str) -> str:
        return re.sub(r"#\d+", "", node_id)

    def search(self, text: str, limit: int = 10, *, with_tests: bool = True) -> list[Match]:
        """Rank code by how well names, signatures, docstrings and bodies match free text."""
        wanted = {word for word in words(text) if word not in _STOP_STEMS}
        mentioned = set(re.findall(r"\w+", text))
        fields, frequency = self._search_index

        matches = []
        for node_id, weights in fields.items():
            node = self.nodes[node_id]
            if not with_tests and self.is_test(node):
                continue
            hits = wanted & weights.keys()
            score = sum(
                weights[word] * math.log(1 + len(fields) / frequency[word]) for word in hits
            )
            own = set(words(node.name, joined=False))
            if own:
                score *= 1 + len(own & wanted) / len(own)  # prefer names fully covered
            if node.name in mentioned and len(node.name) > 2 and node.name.lower() != "self":
                is_identifier = "_" in node.name or node.name != node.name.lower()
                score += 50 if is_identifier else 5
            if not score:
                continue
            if self.is_test(node) and "test" not in wanted:
                score *= 0.3
            score *= 1 + math.log1p(len(self._in[node_id])) / 10  # widely used code first
            matches.append(Match(node, score))
        matches.sort(key=lambda match: (-match.score, match.node.id))
        return matches[:limit]

    @cached_property
    def _search_index(self) -> tuple[dict[str, dict[str, float]], Counter[str]]:
        """Return the weight of each word for each node, and how many nodes have each word."""
        fields: dict[str, dict[str, float]] = {}
        frequency: Counter[str] = Counter()
        for node in self.nodes.values():
            if node.kind in ("external", "attribute"):
                continue
            body = self.source(node) if node.kind in ("function", "method") else ""
            weights: dict[str, float] = {}
            for weight, content in (
                (0.5, body),
                (1, node.docstring),
                (1.5, node.signature),
                (2, self.full_name(node)),
                (4, node.name),
            ):
                weights.update(dict.fromkeys(words(content or ""), weight))
            fields[node.id] = weights
            frequency.update(weights.keys())
        return fields, frequency

    def source(self, node: Node) -> str:
        """The source of a piece of code, or "" if its file cannot be read."""
        return "\n".join(self._file_lines(node.file)[node.start_line - 1 : node.end_line])

    def _file_lines(self, path: str) -> list[str]:
        if path not in self._lines:
            try:
                text = self.project.read_bytes(path).decode("utf-8", "replace")
            except (OSError, ProjectError):
                text = ""
            self._lines[path] = re.split(r"\r\n|\r|\n", text)
        return self._lines[path]

    @cached_property
    def line_counts(self) -> dict[str, int]:
        lines = {record.path: self._file_lines(record.path) for record in self.files}
        return {path: len(found) - (found[-1] == "") for path, found in lines.items()}

    def use_count(self, node: Node) -> int:
        return sum(edge.kind in USAGE_KINDS for edge in self._in[node.id])

    def contents(self, node: Node) -> list[Node]:
        """What is defined directly inside a module or class, in order."""
        found = [self.nodes[child] for child in self._children[node.id]]
        return sorted(found, key=lambda child: child.start_line)

    def methods(self, targets: Iterable[Node]) -> list[Node]:
        """The functions and methods defined directly inside classes or modules, in order."""
        inside = [child for node in targets for child in self.contents(node)]
        return [child for child in inside if child.kind in ("function", "method")]

    def fixed_settings(self, node: Node) -> list[tuple[str, list[Node]]]:
        """Attributes that code sets to a constant, as in Agent(read_only=True).

        Returns each setting as written, with the code that certainly reads it.
        """
        found = {}
        for edge in self._out[node.id]:
            if edge.kind == "sets" and "=" in edge.target_name and edge.target_name[-3:] != "...":
                readers = {
                    link.source_id
                    for link in self._in[edge.target_id]
                    if link.kind == "reads" and link.confidence == "resolved"
                }
                code = [self.nodes[item] for item in sorted(readers - {node.id})]
                found[edge.target_name] = [item for item in code if not self.is_test(item)]
        return list(found.items())

    def attribute_users(self, attribute: Node) -> list[Node]:
        """The code that reads or sets an attribute, certain links first."""
        links = [edge for edge in self._in[attribute.id] if edge.kind in ATTRIBUTE_KINDS]
        links.sort(key=lambda edge: (edge.confidence != "resolved", edge.kind != "reads"))
        code = dict.fromkeys(self.nodes[edge.source_id] for edge in links)
        return [node for node in code if node.kind != "class" and not self.is_test(node)]

    # Following links

    def _with_contents(self, node_ids: Iterable[str]) -> set[str]:
        found, stack = set(), list(node_ids)
        while stack:
            current = stack.pop()
            if current not in found:
                found.add(current)
                stack.extend(self._children[current])
        return found

    @staticmethod
    def _closure(start: str, links: dict[str, list[str]]) -> list[str]:
        found, queue = [], deque([start])
        while queue:
            for item in links[queue.popleft()]:
                if item not in found:
                    found.append(item)
                    queue.append(item)
        return found

    def _follow(
        self,
        targets: list[Node],
        depth: int,
        step: Callable[[str, bool], Iterable[tuple[str, Edge, bool]]],
    ) -> list[Link]:
        """Breadth-first walk. `step` yields (node id, edge, sure) for one node."""
        seen = self._with_contents(node.id for node in targets)
        frontier = [(node_id, True) for node_id in sorted(seen)]
        links = []
        for level in range(1, depth + 1):
            found = []
            for current, sure in frontier:
                for node_id, edge, certain in step(current, level == 1):
                    if node_id not in seen:
                        link = Link(
                            self.nodes[node_id],
                            edge.kind,
                            edge.line,
                            level,
                            self.nodes[current],
                            sure and certain,
                        )
                        found.append(link)
            found.sort(
                key=lambda link: (
                    not link.sure, KIND_ORDER.index(link.kind), link.node.id, link.line or 0
                )
            )  # fmt: skip
            frontier = []
            for link in found:
                if link.node.id not in seen:
                    seen.add(link.node.id)
                    links.append(link)
                    frontier.append((link.node.id, link.sure))
        return links

    def uses(self, targets: list[Node], depth: int) -> Uses:
        """Who uses this, directly or through other code? Includes the contents of classes."""
        links = self._follow(targets, depth, self._used_by)
        names = {node.name for node in targets}
        own = self._with_contents(node.id for node in targets)
        possible = [
            edge
            for name in sorted(names)
            for edge in self._untraced[name]
            if edge.source_id not in own
        ]
        return Uses(
            [link for link in links if not self.is_test(link.node)],
            [link for link in links if self.is_test(link.node)],
            possible,
        )

    def _used_by(self, node_id: str, first: bool) -> Iterable[tuple[str, Edge, bool]]:
        node = self.nodes[node_id]
        if node.kind == "module" and not first:
            return  # importing a module is not using everything it does
        used_in_files = {
            self.nodes[edge.source_id].file
            for edge in self._in[node_id]
            if edge.kind in USAGE_KINDS
        }
        for edge in self._in[node_id]:
            sure = edge.confidence == "resolved"
            if edge.kind in (*USAGE_KINDS, *ATTRIBUTE_KINDS):
                yield edge.source_id, edge, sure
            elif first and self.nodes[edge.source_id].file not in used_in_files:
                yield edge.source_id, self._as_import(edge), sure  # e.g. re-exported
        # Code that calls the inherited method may be running this one.
        for replaced in self._closure(node_id, self._replaces):
            for edge in self._in[replaced]:
                if edge.kind == "calls":
                    yield edge.source_id, edge, False
        if first:
            for method in self._replaced_by[node_id]:
                line = self.nodes[method].start_line
                yield method, Edge(method, node_id, node.name, "overrides", line, "resolved"), True
        if node.name in CONSTRUCTORS and node.kind == "method":
            for edge in self._in[self._parent[node_id]]:
                if edge.kind == "calls":
                    yield edge.source_id, edge, edge.confidence == "resolved"

    @staticmethod
    def _as_import(edge: Edge) -> Edge:
        return Edge(
            edge.source_id, edge.target_id, edge.target_name, "imports", edge.line, edge.confidence
        )

    def calls(self, targets: list[Node], depth: int) -> Calls:
        """What does this call and use, directly or through other code?"""
        links = self._follow(targets, depth, lambda node_id, first: self._uses_from(node_id))
        libraries, untraced = set(), []
        for node_id in sorted(self._with_contents(node.id for node in targets)):
            for edge in self._out[node_id]:
                if edge.kind == "calls" and edge.target_id is None:
                    untraced.append(edge)
                elif edge.target_id and edge.target_id.startswith(EXTERNAL):
                    if edge.kind in USAGE_KINDS:
                        libraries.add(edge.target_id.removeprefix(EXTERNAL))
        return Calls(links, sorted(libraries), untraced)

    def _runs(self, node_id: str) -> list[str]:
        """The code that runs when a node is called, including functions defined inside it."""
        node = self.nodes[node_id]
        if node.kind == "class":
            return [
                child for child in self._children[node_id] if self.nodes[child].name in CONSTRUCTORS
            ]
        return sorted(self._with_contents([node_id])) if node.kind != "module" else [node_id]

    def _uses_from(
        self, node_id: str, kinds: tuple[EdgeKind, ...] = USAGE_KINDS
    ) -> Iterable[tuple[str, Edge, bool]]:
        for source in {node_id, *self._runs(node_id)}:
            for edge in self._out[source]:
                if edge.kind not in kinds or edge.target_id is None:
                    continue
                if self.nodes[edge.target_id].kind == "external":
                    continue
                if self._parent.get(edge.target_id) == source:
                    continue  # e.g. a class body using its own property for a setter
                yield edge.target_id, edge, edge.confidence == "resolved"
                if edge.kind == "calls":
                    for method in self._closure(edge.target_id, self._replaced_by):
                        yield method, edge, False

    def path(self, start: list[Node], end: list[Node]) -> list[Link] | None:
        """Find how one piece of code reaches another.

        Prefers certain calls, then calls that depend on overrides or inferred links, then
        functions that are only passed along, such as callbacks. An empty list means that one
        contains the other.
        """
        goals = self._with_contents(node.id for node in end)
        sources = self._with_contents(node.id for node in start)
        if goals & sources:
            return []
        for kinds, allow_unsure in (
            (("calls",), False),
            (("calls",), True),
            (("calls", "references", "decorated_by"), True),
        ):
            came: dict[str, Link | None] = dict.fromkeys(sorted(sources))
            queue = deque(came)
            while queue:
                current = queue.popleft()
                steps = sorted(
                    self._uses_from(current, kinds),
                    key=lambda step: (not step[2], step[1].line or 0, step[0]),
                )
                for node_id, edge, sure in steps:
                    if node_id in came or not (sure or allow_unsure):
                        continue
                    previous = came[current]
                    depth = previous.depth + 1 if previous else 1
                    came[node_id] = Link(
                        self.nodes[node_id], edge.kind, edge.line, depth, self.nodes[current], sure
                    )
                    if node_id in goals:
                        steps_back = [came[node_id]]
                        while link := came[steps_back[-1].via.id]:
                            steps_back.append(link)
                        return steps_back[::-1]
                    queue.append(node_id)
        return None

    # Overview

    def overview(self) -> Overview:
        modules = [node for node in self.nodes.values() if node.kind == "module"]
        real = {node.id for node in modules if not self.is_test(node)}
        imports: dict[str, set[str]] = {node_id: set() for node_id in real}
        users: dict[str, set[str]] = defaultdict(set)
        libraries: Counter[str] = Counter()
        for source_id, edges in self._out.items():
            source = self.nodes[source_id]
            if source.file not in real:
                continue
            for edge in edges:
                if edge.target_id is None:
                    continue
                target = self.nodes[edge.target_id]
                if target.kind == "external":
                    if edge.kind == "imports" and target.name not in sys.stdlib_module_names:
                        libraries[target.name] += 1
                elif target.file in real and target.file != source.file:
                    users[target.file].add(source.file)
                    # Imports inside functions run later, so they cannot form a cycle.
                    if edge.kind == "imports" and source.kind == "module":
                        imports[source.file].add(target.file)

        groups = _strongly_connected(imports)
        level: dict[str, int] = {}
        for group in groups:  # dependencies come first
            below = [level[item] for member in group for item in imports[member] if item in level]
            for member in group:
                level[member] = max(below, default=-1) + 1
        layers = defaultdict(list)
        for node_id, number in level.items():
            layers[number].append(self.nodes[node_id])

        counts = [
            (
                node,
                sum(
                    edge.kind in USAGE_KINDS and self.nodes[edge.source_id].file in real
                    for edge in self._in[node.id]
                ),
            )
            for node in self.nodes.values()
            if node.kind in ("function", "class", "method") and node.file in real
        ]
        return Overview(
            files=len(real),
            test_files=len(modules) - len(real),
            entry_points=self._entry_points(real),
            layers=[sorted(layers[n], key=lambda node: node.id) for n in sorted(layers)[::-1]],
            cycles=[[self.nodes[item] for item in sorted(g)] for g in groups if len(g) > 1],
            central=_most((self.nodes[key], len(value)) for key, value in users.items()),
            key_code=_most(counts),
            libraries=[name for name, _ in libraries.most_common()],
            unparsed=[record for record in self.files if record.status != "ok"],
        )

    def _entry_points(self, real: set[str]) -> list[EntryPoint]:
        found = []
        try:
            data = tomllib.loads(self.project.read_bytes("pyproject.toml").decode())
            scripts = [
                *data.get("project", {}).get("scripts", {}).items(),
                *data.get("project", {}).get("gui-scripts", {}).items(),
                *data.get("tool", {}).get("poetry", {}).get("scripts", {}).items(),
            ]
        except (OSError, ProjectError, ValueError, AttributeError):  # missing or malformed
            scripts = []
        for command, target in scripts:
            node = self._script_target(target) if isinstance(target, str) else None
            found.append(EntryPoint(f"command {command}", node))
        for record in self.files:
            if record.path not in real:
                continue
            if record.path.rpartition("/")[2] == "__main__.py":
                found.append(EntryPoint("python -m", self.nodes[record.path]))
            elif record.is_script:
                found.append(EntryPoint("script", self.nodes[record.path]))
        return found

    def _script_target(self, target: str) -> Node | None:
        """Find "package.module:function"."""
        dotted, _, function = target.partition("[")[0].strip().partition(":")
        for node in self.nodes.values():
            if node.kind == "module" and node.qualified_name == dotted:
                if direct := self.nodes.get(f"{node.id}::{function}"):
                    return direct
                for edge in self._out[node.id]:
                    if edge.kind == "imports" and edge.target_name.endswith(f".{function}"):
                        return self.nodes.get(edge.target_id or "")
        return None


_STOP_STEMS = {_stem(word) for word in STOP_WORDS}


def _most(counts: Iterable[tuple[Node, int]], limit: int = 10) -> list[tuple[Node, int]]:
    ranked = sorted((item for item in counts if item[1]), key=lambda item: (-item[1], item[0].id))
    return ranked[:limit]


def _strongly_connected(links: dict[str, set[str]]) -> list[list[str]]:
    """Group items that can all reach each other (Tarjan), dependencies first."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    waiting: set[str] = set()
    groups = []
    for root in sorted(links):
        if root in index:
            continue
        work = [(root, iter(sorted(links[root])))]
        index[root] = low[root] = len(index)
        stack.append(root)
        waiting.add(root)
        while work:
            item, targets = work[-1]
            for target in targets:
                if target not in index:
                    index[target] = low[target] = len(index)
                    stack.append(target)
                    waiting.add(target)
                    work.append((target, iter(sorted(links[target]))))
                    break
                if target in waiting:
                    low[item] = min(low[item], index[target])
            else:
                work.pop()
                if work:
                    low[work[-1][0]] = min(low[work[-1][0]], low[item])
                if low[item] == index[item]:
                    group = []
                    while not group or group[-1] != item:
                        group.append(stack.pop())
                        waiting.remove(group[-1])
                    groups.append(group)
    return groups
