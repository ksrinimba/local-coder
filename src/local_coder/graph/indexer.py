"""Build and refresh the code graph with `ast`. Project code is never run."""

import ast
import copy
import hashlib
import warnings
from collections.abc import Callable
from dataclasses import dataclass

from local_coder.graph.modules import EXTERNAL, ModuleIndex
from local_coder.graph.store import CodeGraph, Edge, FileRecord, Node, RawImport
from local_coder.project import Project

MAX_CONSTANT_LENGTH = 200

Progress = Callable[[int, int], None]
Definition = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


@dataclass(frozen=True)
class RefreshResult:
    added: int
    changed: int
    removed: int
    unchanged: int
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


class _FileIndexer:
    """Collects the definitions and imports of one file."""

    def __init__(self, path: str, source: bytes):
        self.path = path
        self.source = source
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self.imports: list[RawImport] = []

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

    def _add(self, parent: Node, node: Node) -> None:
        self.nodes[node.id] = node
        self.edges.append(
            Edge(parent.id, node.id, node.name, "contains", node.start_line, "resolved")
        )

    def _visit(self, tree: ast.AST, scope: Node) -> None:
        for child in ast.iter_child_nodes(tree):
            match child:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                    self._definition(child, scope)
                case ast.Import():
                    for alias in child.names:
                        self._import(scope, 0, alias.name, None, child.lineno)
                case ast.ImportFrom():
                    for alias in child.names:
                        self._import(
                            scope, child.level, child.module or "", alias.name, child.lineno
                        )
                case ast.stmt() | ast.excepthandler() | ast.match_case():
                    if scope.kind == "module":
                        self._constants(child, scope)
                    self._visit(child, scope)

    def _import(self, scope: Node, level: int, module: str, name: str | None, line: int) -> None:
        self.imports.append(RawImport(self.path, scope.id, level, module, name, line))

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
        FileRecord(path, digest, "ok"), indexer.nodes.values(), indexer.edges, indexer.imports
    )


def _link_modules(graph: CodeGraph, paths: list[str]) -> None:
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
        edges.append(Edge(item.source_id, target, written, "imports", item.line, confidence))
        if target and target.startswith(EXTERNAL):
            external.add(target.removeprefix(EXTERNAL))
    graph.add_nodes(Node(EXTERNAL + name, "external", name, name) for name in sorted(external))
    graph.add_edges(edges)


def refresh(project: Project, graph: CodeGraph, progress: Progress | None = None) -> RefreshResult:
    """Bring the graph up to date, parsing only files whose content changed."""
    paths = project.python_files()
    with graph.transaction():
        known = {record.path: record.hash for record in graph.files()}
        removed = known.keys() - set(paths)
        for path in removed:
            graph.remove_file(path)

        added = changed = 0
        for done, path in enumerate(paths, start=1):
            try:
                source, error = project.read_bytes(path), None
                digest = hashlib.sha256(source).hexdigest()
            except OSError as exc:
                source, error, digest = b"", f"Could not read: {exc.strerror}", ""
            if known.get(path) != digest or error:
                graph.remove_file(path)
                if error:
                    module = _FileIndexer(path, source).module()
                    graph.add_file(FileRecord(path, digest, "unparsed", error), [module], [], [])
                else:
                    _index_file(graph, path, source, digest)
                if path in known:
                    changed += 1
                else:
                    added += 1
            if progress:
                progress(done, len(paths))
        if added or changed or removed:
            _link_modules(graph, paths)
        unparsed = [record for record in graph.files() if record.status == "unparsed"]
    return RefreshResult(added, changed, len(removed), len(paths) - added - changed, unparsed)
