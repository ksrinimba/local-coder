"""Find what each piece of code calls, inherits from, is decorated by or refers to.

`ast` finds the places to look at and `jedi` works out what each name means there.
"""

import ast
import builtins
import io
import re
import sys
import sysconfig
import tempfile
import tokenize
import warnings
from collections import defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import jedi

from local_coder.graph.modules import EXTERNAL, ModuleIndex
from local_coder.graph.store import Edge, EdgeKind, Node, RawImport

# Results can differ between versions, so a change means every file is linked again.
RESOLVER = f"jedi {jedi.__version__}, python {sys.version_info.major}.{sys.version_info.minor}"

BUILTIN_NAMES = frozenset(dir(builtins))
DEFINITION_KINDS = {"function": ("function", "method"), "class": ("class",)}
DEFINITION_KINDS["property"] = DEFINITION_KINDS["function"]


class _SafeEnvironment(jedi.InterpreterEnvironment):
    """Limits what jedi may import to the standard library.

    Jedi really imports modules it takes for compiled ones, including a project's own
    `pkg/time.py` because `time` is built in. It only looks in this list when it does so.
    """

    def get_sys_path(self) -> list[str]:
        return _standard_library()


def _standard_library() -> list[str]:
    folders = {sysconfig.get_path("stdlib"), sysconfig.get_path("platstdlib")}
    folders |= {f"{folder}/lib-dynload" for folder in folders}
    return [path for path in sys.path if path in folders]


@contextmanager
def _jedi_settings() -> Iterator[None]:
    changes = {
        "auto_import_modules": [],  # modules jedi would import instead of reading
        # Guessing parameters from callers elsewhere would make a file's edges depend on files
        # it does not import, and refreshing could not keep up with that.
        "dynamic_params_for_other_modules": False,
    }
    before = {name: getattr(jedi.settings, name) for name in [*changes, "cache_directory"]}
    # A private cache for each run: a shared one breaks if two runs overlap or one is interrupted.
    with tempfile.TemporaryDirectory(prefix="local-coder-") as folder, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            for name, value in {**changes, "cache_directory": folder}.items():
                setattr(jedi.settings, name, value)
            yield
        finally:
            for name, value in before.items():
                setattr(jedi.settings, name, value)


@dataclass(frozen=True)
class _Site:
    """A place where a name is used."""

    source_id: str
    kind: EdgeKind
    expression: ast.Name | ast.Attribute


def _written(expression: ast.expr) -> tuple[str, str | None]:
    """Return the expression as short text, and the plain name it starts with, if any."""
    parts = []
    while isinstance(expression, ast.Attribute):
        parts.append(expression.attr)
        expression = expression.value
    start = expression.id if isinstance(expression, ast.Name) else None
    return ".".join([start or "(...)", *reversed(parts)]), start


class _Source:
    """One parsed file: its definitions, name uses and imports."""

    def __init__(self, path: str, source: bytes, nodes: Iterable[Node]):
        self.path = path
        encoding, _ = tokenize.detect_encoding(io.BytesIO(source).readline)
        self.text = source.decode(encoding)
        self.lines = [line.encode() for line in re.split(r"\r\n|\r|\n", self.text)]
        self.sites: list[_Site] = []
        self.imports: list[tuple[str, RawImport]] = []  # (local name, import)
        self.assigned: set[str] = set()
        self._ids = {(node.start_line, node.name): node.id for node in nodes}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._collect(ast.parse(source))

    def position(self, expression: ast.Name | ast.Attribute) -> tuple[int, int] | None:
        """Return jedi's (line, column) of the last name in the expression."""
        name = expression.id if isinstance(expression, ast.Name) else expression.attr
        line, end = expression.end_lineno, expression.end_col_offset
        before = self.lines[line - 1][:end].decode("utf-8", "replace")
        # Python 3.11 reports wrong positions inside f-strings.
        return (line, len(before) - len(name)) if before.endswith(name) else None

    def _collect(self, tree: ast.Module) -> None:
        # A stack instead of recursion: generated code can be nested very deeply.
        stack: list[tuple[ast.AST, str]] = [(tree, self.path)]

        def use(kind: EdgeKind, scope: str, expression: ast.expr, outer: str) -> None:
            """Record a use, then look inside the rest of the expression."""
            if kind == "inherits" and isinstance(expression, ast.Subscript):  # Generic[T]
                stack.append((expression.slice, outer))
                expression = expression.value
            if kind == "decorated_by" and isinstance(expression, ast.Call):
                stack.extend((item, outer) for item in (*expression.args, *expression.keywords))
                expression = expression.func
            if isinstance(expression, ast.Name | ast.Attribute):
                self.sites.append(_Site(scope, kind, expression))
                if isinstance(expression, ast.Attribute):
                    stack.append((expression.value, outer))
            else:
                stack.append((expression, outer))

        while stack:
            node, scope = stack.pop()
            match node:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                    first = min([node.lineno, *(item.lineno for item in node.decorator_list)])
                    inner = self._ids.get((first, node.name), scope)
                    for item in node.decorator_list:
                        use("decorated_by", inner, item, scope)
                    skip = node.decorator_list
                    if isinstance(node, ast.ClassDef):
                        for item in node.bases:
                            use("inherits", inner, item, scope)
                        skip = [*skip, *node.bases]
                    seen = {id(item) for item in skip}
                    children = ast.iter_child_nodes(node)
                    stack.extend((child, inner) for child in children if id(child) not in seen)
                case ast.Import():
                    for alias in node.names:
                        item = RawImport(self.path, scope, 0, alias.name, None, node.lineno)
                        self.imports.append((alias.asname or alias.name.split(".")[0], item))
                case ast.ImportFrom():
                    for alias in node.names:
                        item = RawImport(
                            self.path, scope, node.level, node.module or "", alias.name, node.lineno
                        )
                        self.imports.append((alias.asname or alias.name, item))
                case ast.Call():
                    use("calls", scope, node.func, scope)
                    stack.extend((item, scope) for item in (*node.args, *node.keywords))
                case ast.Name(ctx=ast.Load()) | ast.Attribute(ctx=ast.Load()):
                    use("references", scope, node, scope)
                case ast.Name():
                    self.assigned.add(node.id)
                case _:
                    if isinstance(node, ast.arg):
                        self.assigned.add(node.arg)
                    stack.extend((child, scope) for child in ast.iter_child_nodes(node))


class UsageLinker:
    """Creates `calls`, `inherits`, `decorated_by` and `references` edges for a project."""

    def __init__(self, root: Path, nodes: Iterable[Node], modules: ModuleIndex):
        self.root = root
        self.modules = modules
        self.nodes = {node.id: node for node in nodes}
        self._by_file: dict[str, list[Node]] = defaultdict(list)
        self._by_name: dict[tuple[str, str], list[Node]] = defaultdict(list)
        for node in self.nodes.values():
            if node.file and node.kind != "module":
                self._by_file[node.file].append(node)
                self._by_name[node.file, node.name].append(node)
        self.names = linkable_names(self.nodes.values())
        self._environment = _SafeEnvironment()
        self.failures = 0  # lookups where jedi raised an error

    @contextmanager
    def session(self) -> Iterator["UsageLinker"]:
        """`edges` must be called inside this."""
        with _jedi_settings():
            yield self

    def edges(self, path: str, source: bytes) -> set[Edge]:
        file = _Source(path, source, self._by_file[path])
        bindings: dict[str, str] = {}  # local name -> what it was imported from
        for name, item in file.imports:
            target, _ = self.modules.resolve(item, self.nodes)
            if target:
                bindings[name] = target
        aliases = {name for name, target in bindings.items() if not target.startswith(EXTERNAL)}

        script = jedi.Script(
            file.text,
            path=self.root / path,
            environment=self._environment,
            project=jedi.Project(
                self.root,
                sys_path=self._search_path(path),
                smart_sys_path=False,
            ),
        )
        edges = set()
        for site in file.sites:
            edges.update(self._link(site, file, script, bindings, aliases))
        return edges

    def _search_path(self, path: str) -> list[str]:
        folders = [str(self.root / folder) for folder in self.modules.search_roots(path)]
        # Scripts can import files next to them.
        return list(dict.fromkeys([*folders, *_standard_library(), str((self.root / path).parent)]))

    def _link(
        self,
        site: _Site,
        file: _Source,
        script: jedi.Script,
        bindings: dict[str, str],
        aliases: set[str],
    ) -> list[Edge]:
        expression = site.expression
        text, start = _written(expression)
        line = expression.end_lineno

        def edge(target: str | None, confidence: str) -> Edge:
            return Edge(site.source_id, target, text, site.kind, line, confidence)

        name = expression.id if isinstance(expression, ast.Name) else expression.attr
        elsewhere = False
        # Looking up a name that nothing in the project has cannot find project code.
        if name in self.names or name in aliases:
            found = self._lookup(script, file.position(expression))
            if found:
                targets, elsewhere = found
            else:
                targets = self._exact_match(site, file.path, bindings)
            if targets:
                sure = len(targets) == 1 and not elsewhere
                return [edge(target, "resolved" if sure else "inferred") for target in targets]
        if site.kind == "references":
            return []
        external = bindings.get(start or "", "")
        if external.startswith(EXTERNAL) and start not in file.assigned:
            return [edge(external, "resolved")]
        possible = name in self.names or name in aliases or site.kind != "calls"
        if elsewhere or not possible or (text == name and name in BUILTIN_NAMES):
            return []
        return [edge(None, "unresolved")]

    def _lookup(
        self, script: jedi.Script, position: tuple[int, int] | None
    ) -> tuple[list[str], bool] | None:
        """Ask jedi. Returns project node ids and whether it found anything outside the project.

        None means jedi has no answer. An empty list means it found something that is not a
        node, such as a local variable.
        """
        if position is None:
            return None
        try:
            found = script.goto(*position, follow_imports=True)
            targets, elsewhere = [], False
            for definition in found:
                if target := self._node_for(definition):
                    targets.append(target)
                else:
                    elsewhere = elsewhere or self._is_outside(definition)
        except Exception:  # jedi can fail in many ways on unusual code
            self.failures += 1
            return None
        return (sorted(set(targets)), elsewhere) if found else None

    def _is_outside(self, definition: jedi.api.classes.Name) -> bool:
        path = definition.module_path
        return path is None or not path.is_relative_to(self.root)

    def _node_for(self, definition: jedi.api.classes.Name) -> str | None:
        if self._is_outside(definition) or not definition.line:
            return None
        file = definition.module_path.relative_to(self.root).as_posix()
        candidates = self._by_name.get((file, definition.name), [])
        if definition.type == "statement":  # possibly assigned again later in the module
            if any(node.kind == "constant" for node in candidates):
                if definition.parent().type == "module":
                    return f"{file}::{definition.name}"
            return None
        kinds = DEFINITION_KINDS.get(definition.type, ())
        matches = [
            node
            for node in candidates
            if node.kind in kinds and node.start_line <= definition.line <= node.end_line
        ]
        return max(matches, key=lambda node: node.start_line).id if matches else None

    def _exact_match(self, site: _Site, path: str, bindings: dict[str, str]) -> list[str]:
        """Handle clear cases that jedi misses: `name`, `module.name` and `Class.method`."""
        expression = site.expression

        def named(name: str) -> str | None:
            local = f"{path}::{name}"
            return local if local in self.nodes else bindings.get(name)

        if isinstance(expression, ast.Name):
            target = named(expression.id)
        elif isinstance(expression.value, ast.Name):
            owner = named(expression.value.id)
            if owner is None or owner not in self.nodes:
                return []
            kind = self.nodes[owner].kind
            if kind not in ("module", "class"):
                return []
            target = f"{owner}{'::' if kind == 'module' else '.'}{expression.attr}"
        else:
            return []
        node = self.nodes.get(target or "")
        return [node.id] if node and node.kind not in ("module", "external") else []


def linkable_names(nodes: Iterable[Node]) -> set[str]:
    """Names that could refer to code in the project."""
    return {node.name for node in nodes if node.kind not in ("module", "external")} - {"_"}
