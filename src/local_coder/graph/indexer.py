"""Build and refresh the code graph. Project code is never run."""

import ast
import copy
import hashlib
import re
import warnings
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

from local_coder.graph.attributes import accesses
from local_coder.graph.derived import override_edges, test_edges
from local_coder.graph.modules import EXTERNAL, ModuleIndex
from local_coder.graph.store import Access, CodeGraph, Edge, FileRecord, Node, RawImport
from local_coder.graph.usages import RESOLVER, UsageLinker, linkable_names
from local_coder.project import Project

MAX_CONSTANT_LENGTH = 200

Progress = Callable[[str, int, int], None]  # stage, done, total
Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


@dataclass(frozen=True)
class RefreshResult:
    added: int
    changed: int
    removed: int
    unchanged: int
    linked: int  # files whose calls and references were worked out again
    failed_lookups: int  # names jedi raised an error on
    unparsed: list[FileRecord]


def _text(value: str) -> str:
    """Escape lone surrogates, which are legal in Python strings but not in SQLite."""
    return value.encode("utf-8", "backslashreplace").decode("utf-8")


def _signature(node: Definition) -> str:
    header = copy.copy(node)
    header.decorator_list = []
    header.body = [ast.Pass()]
    return _text(ast.unparse(header).removesuffix(":\n    pass"))


def _docstring(node: Definition | ast.Module) -> str | None:
    text = ast.get_docstring(node)
    return _text(text) if text else None


def _is_type_checking(test: ast.expr) -> bool:
    name = test.attr if isinstance(test, ast.Attribute) else getattr(test, "id", None)
    return name == "TYPE_CHECKING"


def _is_main_check(item: ast.AST) -> bool:
    """Recognise `if __name__ == "__main__":`."""
    if not isinstance(item, ast.If) or not isinstance(item.test, ast.Compare):
        return False
    sides = [item.test.left, *item.test.comparators]
    return any(isinstance(side, ast.Name) and side.id == "__name__" for side in sides) and any(
        isinstance(side, ast.Constant) and side.value == "__main__" for side in sides
    )


class _FileIndexer:
    """Collects the definitions and imports of one file."""

    def __init__(self, path: str, source: bytes):
        self.path = path
        self.source = source
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self.imports: list[RawImport] = []
        self.accesses: list[Access] = []
        self.is_script = False

    def module(self, docstring: str | None = None) -> Node:
        lines = len(self.source.splitlines())  # for bytes: \n, \r\n and \r, the same as ast
        return Node(
            id=self.path,
            kind="module",
            name="",  # names are set once all files are known
            qualified_name="",
            file=self.path,
            start_line=1,
            end_line=max(lines, 1),
            docstring=docstring,
        )

    def run(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # e.g. invalid escapes in project code
            tree = ast.parse(self.source)
        module = self.module(_docstring(tree))
        self.nodes[module.id] = module
        self._visit(tree, module)
        self.accesses = accesses(self.path, tree, self.nodes.values())

    def _add(self, parent: Node, node: Node) -> None:
        self.nodes[node.id] = node
        self.edges.append(
            Edge(parent.id, node.id, node.name, "contains", node.start_line, "resolved")
        )

    def _visit(self, tree: ast.AST, scope: Node, typing_only: bool = False) -> None:
        for child in ast.iter_child_nodes(tree):
            match child:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                    self._definition(child, scope)
                case ast.Import() | ast.ImportFrom():
                    self._import(child, scope, typing_only)
                case ast.If() if _is_type_checking(child.test):
                    self._visit(ast.Module(child.body), scope, True)
                    self._visit(ast.Module(child.orelse), scope, typing_only)
                case ast.stmt() | ast.excepthandler() | ast.match_case():
                    if scope.kind == "module":
                        self._constants(child, scope)
                        self.is_script = self.is_script or _is_main_check(child)
                    self._visit(child, scope, typing_only)

    def _import(self, item: ast.Import | ast.ImportFrom, scope: Node, typing_only: bool) -> None:
        for alias in item.names:
            if isinstance(item, ast.Import):
                level, module, name = 0, alias.name, None
            else:
                level, module, name = item.level, item.module or "", alias.name
            self.imports.append(
                RawImport(self.path, scope.id, level, module, name, item.lineno, typing_only)
            )

    def _definition(self, item: Definition, scope: Node) -> None:
        if isinstance(item, ast.ClassDef):
            kind = "class"
        else:
            kind = "method" if scope.kind == "class" else "function"
        # Built on the parent's id, so members of a redefined class stay with that class.
        separator = "::" if scope.kind == "module" else "."
        base = f"{scope.id}{separator}{item.name}"
        node_id, count = base, 1
        while node_id in self.nodes:
            count += 1
            node_id = f"{base}#{count}"
        prefix = "" if scope.kind == "module" else f"{scope.qualified_name}."
        node = Node(
            id=node_id,
            kind=kind,
            name=item.name,
            qualified_name=prefix + item.name,
            file=self.path,
            start_line=min([item.lineno, *(d.lineno for d in item.decorator_list)]),
            end_line=item.end_lineno,
            signature=_signature(item),
            docstring=_docstring(item),
        )
        self._add(scope, node)
        self._visit(item, node)

    def _constants(self, item: ast.AST, scope: Node) -> None:
        match item:
            case ast.Assign():
                targets = item.targets
            case ast.AnnAssign():
                targets = [item.target]
            case _ if type(item).__name__ == "TypeAlias":  # Python 3.12+
                targets = [item.name]
            case _:
                return
        names = [
            name.id
            for target in targets
            for name in ast.walk(target)
            if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)
        ]
        for name in names:
            node_id = f"{self.path}::{name}"
            if node_id in self.nodes:  # assigned again, not a new definition
                continue
            text = _text(ast.unparse(item))
            if len(text) > MAX_CONSTANT_LENGTH:
                text = text[:MAX_CONSTANT_LENGTH] + "..."
            node = Node(
                id=node_id,
                kind="constant",
                name=name,
                qualified_name=name,
                file=self.path,
                start_line=item.lineno,
                end_line=item.end_lineno,
                signature=text,
            )
            self._add(scope, node)


def _index_file(graph: CodeGraph, path: str, source: bytes, digest: str) -> None:
    indexer = _FileIndexer(path, source)
    try:
        indexer.run()
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        where = f" (line {exc.lineno})" if isinstance(exc, SyntaxError) and exc.lineno else ""
        reason = exc.msg if isinstance(exc, SyntaxError) else str(exc)
        error = _text(f"{type(exc).__name__}: {reason}{where}")
        # Keep the module itself, so imports of it still resolve.
        graph.add_file(FileRecord(path, digest, "unparsed", error), [indexer.module()], [], [])
        return
    graph.add_file(
        FileRecord(path, digest, "ok", is_script=indexer.is_script),
        indexer.nodes.values(),
        indexer.edges,
        indexer.imports,
        indexer.accesses,
    )


def _link_modules(graph: CodeGraph, paths: list[str]) -> ModuleIndex:
    """Name modules and resolve imports. Any file can affect these, so redo them all."""
    index = ModuleIndex(paths)
    for path, dotted in index.names.items():
        graph.rename_module(path, dotted.rpartition(".")[2], dotted)

    graph.clear_import_edges()
    node_ids = {node.id for node in graph.nodes()}
    edges, external = [], set()
    for item in graph.raw_imports():
        target, confidence = index.resolve(item, node_ids)
        written = "." * item.level + ".".join(filter(None, (item.module, item.name)))
        kind = "type_imports" if item.typing_only else "imports"
        edges.append(Edge(item.source_id, target, written, kind, item.line, confidence))
        if target and target.startswith(EXTERNAL):
            external.add(target.removeprefix(EXTERNAL))
    graph.add_nodes(Node(EXTERNAL + name, "external", name, name) for name in sorted(external))
    graph.add_edges(edges)
    return index


def _importers(changed: set[str], dependencies: set[tuple[str, str]]) -> set[str]:
    """Return the changed files and every file that imports them, directly or not."""
    imported_by = defaultdict(set)
    for file, imported in dependencies:
        imported_by[imported].add(file)
    found, queue = set(changed), list(changed)
    while queue:
        new = imported_by[queue.pop()] - found
        found |= new
        queue.extend(new)
    return found


def refresh(project: Project, graph: CodeGraph, progress: Progress | None = None) -> RefreshResult:
    """Bring the graph up to date, redoing only what a change can affect."""
    report = progress or (lambda stage, done, total: None)
    paths = project.python_files()
    with graph.transaction():
        known = {record.path: record.hash for record in graph.files()}
        names_before = linkable_names(graph.nodes())
        dependencies = graph.file_dependencies()
        removed = known.keys() - set(paths)
        for path in removed:
            graph.remove_file(path)

        added, changed, sources = set(), set(), {}
        for done, path in enumerate(paths, start=1):
            try:
                source, error = project.read_bytes(path), None
                digest = hashlib.sha256(source).hexdigest()
            except OSError as exc:
                source, error, digest = b"", f"Could not read: {exc.strerror}", ""
            sources[path] = source
            if known.get(path) != digest or error:
                graph.remove_file(path)
                if error:
                    module = _FileIndexer(path, source).module()
                    graph.add_file(FileRecord(path, digest, "unparsed", error), [module], [], [])
                else:
                    _index_file(graph, path, source, digest)
                (changed if path in known else added).add(path)
            report("Reading", done, len(paths))

        linked: set[str] = set()
        failed_lookups = 0
        new_resolver = graph.meta("resolver") != RESOLVER
        if added or changed or removed or new_resolver:
            modules = _link_modules(graph, paths)
            nodes = graph.nodes()
            if added or removed or new_resolver:
                linked = set(paths)  # a new or missing file can change what any import means
            else:
                linked = _importers(changed, dependencies | graph.file_dependencies())
                # Which names get looked up depends on what the project defines.
                if different := names_before ^ linkable_names(nodes):
                    for path in set(paths) - linked:
                        words = re.findall(r"\w+", sources[path].decode("utf-8", "replace"))
                        if not different.isdisjoint(words):
                            linked.add(path)
            linked -= {record.path for record in graph.files() if record.status != "ok"}
            with UsageLinker(project.root, nodes, modules).session() as linker:
                for done, path in enumerate(sorted(linked), start=1):
                    graph.replace_usages(path, linker.edges(path, sources[path]))
                    report("Linking", done, len(linked))
                failed_lookups = linker.failures
            edges = graph.edges()
            graph.replace_derived([*override_edges(nodes, edges), *test_edges(nodes, edges)])
            graph.set_meta("resolver", RESOLVER)
        unparsed = [record for record in graph.files() if record.status == "unparsed"]
    return RefreshResult(
        added=len(added),
        changed=len(changed),
        removed=len(removed),
        unchanged=len(paths) - len(added) - len(changed),
        linked=len(linked),
        failed_lookups=failed_lookups,
        unparsed=unparsed,
    )
