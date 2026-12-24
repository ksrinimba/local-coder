"""Work out module names and what each import statement refers to."""

import sys
from collections import defaultdict
from collections.abc import Container, Iterable
from pathlib import PurePosixPath

from local_coder.graph.store import Confidence, RawImport

EXTERNAL = "ext:"
Target = tuple[str | None, Confidence]
UNRESOLVED: Target = (None, "unresolved")


class ModuleIndex:
    def __init__(self, paths: Iterable[str]):
        self.paths = set(paths)
        # The folder each file is imported from, such as "src". "" is the project folder.
        self.roots = {path: "/".join(self._root(path)) for path in self.paths}
        self._all_roots = sorted({"", *self.roots.values()})
        self.names = {path: self._name(path) for path in self.paths}
        self._by_name: dict[str, list[str]] = defaultdict(list)
        self._packages: set[str] = set()  # every leading part of a known module name
        for path in sorted(self.paths):
            location = ".".join(self._module_parts(path))
            self._by_name[self.names[path]].append(path)
            for dotted in (self.names[path], location):
                parts = dotted.split(".")
                self._packages.update(".".join(parts[:end]) for end in range(1, len(parts) + 1))

    @staticmethod
    def _module_parts(path: str) -> tuple[str, ...]:
        parts = PurePosixPath(path).with_suffix("").parts
        return parts[:-1] if parts[-1] == "__init__" else parts

    def _root(self, path: str) -> tuple[str, ...]:
        """Judge from the folder layout which folder a file is imported from."""
        folders = PurePosixPath(path).parent.parts
        start = len(folders)
        while start and "/".join((*folders[:start], "__init__.py")) in self.paths:
            start -= 1
        above = folders[:start]
        if "src" in above:  # also covers packages inside a folder without an __init__.py
            start = len(above) - above[::-1].index("src")
        elif start == len(folders):  # not in a package
            start = 0
        return folders[:start]

    def _name(self, path: str) -> str:
        """Dotted name used to import the file."""
        parts = self._module_parts(path)
        depth = len(PurePosixPath(self.roots[path]).parts)
        return ".".join(parts[depth:]) or "__init__"

    def import_roots(self) -> list[str]:
        """All folders that code is imported from. "" is the project folder."""
        return self._all_roots

    def search_roots(self, importer: str) -> list[str]:
        """Folders that absolute imports in a file are looked up in, nearest first."""
        own = self.roots[importer]
        return list(dict.fromkeys([own, *self._all_roots]))

    def _file(self, parts: Iterable[str]) -> str | None:
        base = "/".join(parts)
        for path in (f"{base}/__init__.py" if base else "__init__.py", f"{base}.py"):
            if path in self.paths:
                return path
        return None

    def _find_absolute(self, dotted: str, importer: str) -> tuple[str | None, Confidence]:
        matches = self._by_name.get(dotted, [])
        if len(matches) == 1:
            return matches[0], "resolved"
        if matches:  # same name twice, e.g. two services in one repository: prefer the nearest
            here = PurePosixPath(importer).parts

            def shared(path: str) -> int:
                pairs = zip(PurePosixPath(path).parts, here, strict=False)
                return next((i for i, (a, b) in enumerate(pairs) if a != b), len(here))

            return max(matches, key=shared), "inferred"
        for root in self.search_roots(importer):
            if path := self._file((*PurePosixPath(root).parts, *dotted.split("."))):
                return path, "resolved"
        if dotted.split(".")[0] not in sys.stdlib_module_names:
            # Scripts can import files next to them.
            folder = PurePosixPath(importer).parent.parts
            if path := self._file((*folder, *dotted.split("."))):
                return path, "inferred"
        return UNRESOLVED

    def _find(self, item: RawImport, dotted: str) -> tuple[str | None, Confidence]:
        if not item.level:
            return self._find_absolute(dotted, item.file)
        folder = PurePosixPath(item.file).parent.parts
        up = item.level - 1
        if up > len(folder):
            return UNRESOLVED
        path = self._file((*folder[: len(folder) - up], *filter(None, dotted.split("."))))
        return (path, "resolved") if path else UNRESOLVED

    def resolve(self, item: RawImport, node_ids: Container[str]) -> Target:
        """Return the node an import refers to, and how sure that is."""
        module, confidence = self._find(item, item.module)
        if item.name is not None and item.name != "*":
            symbol = f"{module}::{item.name}"
            if module and symbol in node_ids:
                return symbol, "inferred" if f"{symbol}#2" in node_ids else confidence
            submodule = self._find(item, f"{item.module}.{item.name}".strip("."))
            if submodule[0]:
                return submodule
            if module:  # the name is probably re-exported or created at runtime
                return module, "inferred"
        if module:
            return module, confidence
        top = item.module.split(".")[0]
        if item.level or top in self._packages:
            return UNRESOLVED
        return EXTERNAL + top, "resolved"
