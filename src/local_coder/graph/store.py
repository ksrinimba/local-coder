"""SQLite storage for the code graph. It is a cache and can always be rebuilt."""

import hashlib
import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import Literal

# Increase when the tables or the indexer's output change. Older graphs are then rebuilt.
SCHEMA_VERSION = 5

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE files (
    path TEXT PRIMARY KEY, hash TEXT NOT NULL, status TEXT NOT NULL, error TEXT,
    is_script INTEGER NOT NULL
);
CREATE TABLE nodes (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, qualified_name TEXT NOT NULL,
    file TEXT, start_line INTEGER, end_line INTEGER, signature TEXT, docstring TEXT
);
CREATE INDEX nodes_file ON nodes (file);
CREATE INDEX nodes_name ON nodes (name);
CREATE TABLE edges (
    source_id TEXT NOT NULL, target_id TEXT, target_name TEXT NOT NULL, kind TEXT NOT NULL,
    line INTEGER, confidence TEXT NOT NULL
);
CREATE INDEX edges_source ON edges (source_id, kind);
CREATE INDEX edges_target ON edges (target_id, kind);
-- Import statements as written. `imports` and `type_imports` edges are worked out from these.
CREATE TABLE raw_imports (
    file TEXT NOT NULL, source_id TEXT NOT NULL, level INTEGER NOT NULL, module TEXT NOT NULL,
    name TEXT, line INTEGER NOT NULL, typing_only INTEGER NOT NULL
);
CREATE INDEX raw_imports_file ON raw_imports (file);
-- Uses of attributes. The class is only known for `self.name`.
CREATE TABLE accesses (
    file TEXT NOT NULL, source_id TEXT NOT NULL, owner_id TEXT, name TEXT NOT NULL,
    access TEXT NOT NULL, line INTEGER NOT NULL, value TEXT NOT NULL
);
CREATE INDEX accesses_file ON accesses (file);
-- Embeddings, keyed by a hash of the model and text, so they can never be out of date.
CREATE TABLE vectors (
    category TEXT NOT NULL, key TEXT NOT NULL, vector BLOB NOT NULL, PRIMARY KEY (category, key)
);
"""

# Attributes are not stored as nodes. CodeQueries adds them.
NodeKind = Literal["module", "class", "function", "method", "constant", "attribute", "external"]
EdgeKind = Literal[
    "contains",
    "imports",
    "type_imports",  # only under `if TYPE_CHECKING:`, so never at runtime
    "calls",
    "inherits",
    "references",
    "decorated_by",
    "overrides",
    "tests",
    "reads",  # these two lead to attributes, and are added by CodeQueries
    "sets",
]
Confidence = Literal["resolved", "inferred", "unresolved"]

USAGE_KINDS: tuple[EdgeKind, ...] = ("calls", "inherits", "references", "decorated_by")
DERIVED_KINDS: tuple[EdgeKind, ...] = ("overrides", "tests")


@dataclass(frozen=True)
class FileRecord:
    path: str
    hash: str  # empty if the file could not be read
    status: Literal["ok", "unparsed"]
    error: str | None = None
    is_script: bool = False  # has an `if __name__ == "__main__"` block


@dataclass(frozen=True)
class Node:
    """A piece of code.

    Ids are readable and survive re-indexing: "src/app.py", "src/app.py::Server.start" or
    "ext:httpx". A name defined again in the same file gets "#2", "#3" and so on.
    """

    id: str
    kind: NodeKind
    name: str
    qualified_name: str  # dotted name for modules, name within the file for everything else
    file: str | None = None
    start_line: int | None = None  # includes decorators
    end_line: int | None = None
    signature: str | None = None
    docstring: str | None = None


@dataclass(frozen=True)
class Edge:
    source_id: str
    target_id: str | None  # None when unresolved
    target_name: str  # as written in the code
    kind: EdgeKind
    line: int | None
    confidence: Confidence


@dataclass(frozen=True)
class Access:
    """A use of an attribute."""

    file: str
    source_id: str
    owner_id: str | None  # the class, if it is certain
    name: str
    access: Literal["read", "set", "given"]  # given: as a keyword argument
    line: int
    value: str = ""  # of a keyword argument, if it is a constant


@dataclass(frozen=True)
class RawImport:
    file: str
    source_id: str
    level: int  # number of leading dots
    module: str
    name: str | None  # None for `import module`
    line: int
    typing_only: bool = False


def graph_path(folder: Path, project_root: Path) -> Path:
    digest = hashlib.sha256(str(project_root).encode("utf-8", "surrogateescape")).hexdigest()
    return folder / f"{project_root.name or 'root'}-{digest[:12]}.sqlite3"


class CodeGraph:
    def __init__(self, path: Path | str = ":memory:"):
        if path == ":memory:":
            self._db = self._connect(path)
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._db = self._connect(path)
        except sqlite3.OperationalError:
            raise  # locked or unwritable: deleting the file would not help
        except sqlite3.DatabaseError:
            path.unlink()  # damaged cache
            self._db = self._connect(path)

    @staticmethod
    def _connect(path: Path | str) -> sqlite3.Connection:
        db = sqlite3.connect(path, isolation_level=None)
        try:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
                tables = db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
                for (name,) in tables.fetchall():
                    db.execute(f'DROP TABLE "{name}"')
                for statement in SCHEMA.split(";"):
                    db.execute(statement)
                db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            db.execute("COMMIT")
        except BaseException:
            db.close()
            raise
        return db

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> "CodeGraph":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Apply all changes made inside the block, or none of them."""
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    # Reading

    def files(self) -> list[FileRecord]:
        rows = self._db.execute("SELECT * FROM files ORDER BY path")
        return [FileRecord(*row[:-1], is_script=bool(row[-1])) for row in rows]

    def nodes(self) -> list[Node]:
        return [Node(*row) for row in self._db.execute("SELECT * FROM nodes ORDER BY id")]

    def node(self, node_id: str) -> Node | None:
        row = self._db.execute("SELECT * FROM nodes WHERE id = ?", (node_id,)).fetchone()
        return Node(*row) if row else None

    def edges(self, kind: EdgeKind | None = None) -> list[Edge]:
        rows = self._db.execute(
            "SELECT * FROM edges WHERE ?1 IS NULL OR kind = ?1 "
            "ORDER BY source_id, kind, line, target_name, target_id",
            (kind,),
        )
        return [Edge(*row) for row in rows]

    def raw_imports(self) -> list[RawImport]:
        rows = self._db.execute("SELECT * FROM raw_imports")
        return [RawImport(*row[:-1], typing_only=bool(row[-1])) for row in rows]

    def accesses(self) -> list[Access]:
        rows = self._db.execute(
            "SELECT * FROM accesses ORDER BY file, line, source_id, name, access"
        )
        return [Access(*row) for row in rows]

    def file_dependencies(self) -> set[tuple[str, str]]:
        """Return (file, other file it uses) pairs."""
        return set(
            self._db.execute(
                "SELECT DISTINCT a.file, b.file FROM edges "
                "JOIN nodes a ON a.id = source_id JOIN nodes b ON b.id = target_id "
                "WHERE a.file <> b.file"
            )
        )

    def meta(self, key: str) -> str | None:
        row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def vectors(self, category: str) -> dict[str, bytes]:
        rows = self._db.execute("SELECT key, vector FROM vectors WHERE category = ?", (category,))
        return dict(rows.fetchall())

    # Writing

    def set_meta(self, key: str, value: str) -> None:
        self._db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))

    def remove_file(self, path: str) -> None:
        """Remove a file, its nodes and the edges that start in it."""
        self._db.execute(
            "DELETE FROM edges WHERE source_id IN (SELECT id FROM nodes WHERE file = ?)", (path,)
        )
        for table, column in (
            ("nodes", "file"),
            ("raw_imports", "file"),
            ("accesses", "file"),
            ("files", "path"),
        ):
            self._db.execute(f"DELETE FROM {table} WHERE {column} = ?", (path,))

    def add_file(
        self,
        record: FileRecord,
        nodes: Iterable[Node],
        edges: Iterable[Edge],
        imports: Iterable[RawImport],
        accesses: Iterable[Access] = (),
    ) -> None:
        self._db.execute("INSERT INTO files VALUES (?, ?, ?, ?, ?)", astuple(record))
        self.add_nodes(nodes)
        self.add_edges(edges)
        self._db.executemany(
            "INSERT INTO raw_imports VALUES (?, ?, ?, ?, ?, ?, ?)", map(astuple, imports)
        )
        self._db.executemany(
            "INSERT INTO accesses VALUES (?, ?, ?, ?, ?, ?, ?)", map(astuple, accesses)
        )

    def add_nodes(self, nodes: Iterable[Node]) -> None:
        self._db.executemany(
            "INSERT INTO nodes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", map(astuple, nodes)
        )

    def add_edges(self, edges: Iterable[Edge]) -> None:
        self._db.executemany("INSERT INTO edges VALUES (?, ?, ?, ?, ?, ?)", map(astuple, edges))

    def clear_import_edges(self) -> None:
        self._db.execute("DELETE FROM edges WHERE kind IN ('imports', 'type_imports')")
        self._db.execute("DELETE FROM nodes WHERE kind = 'external'")

    def replace_usages(self, path: str, edges: Iterable[Edge]) -> None:
        """Replace the edges that say what code in this file uses."""
        marks = ", ".join("?" for _ in USAGE_KINDS)
        self._db.execute(
            f"DELETE FROM edges WHERE kind IN ({marks}) "
            "AND source_id IN (SELECT id FROM nodes WHERE file = ?)",
            (*USAGE_KINDS, path),
        )
        self.add_edges(edges)

    def replace_derived(self, edges: Iterable[Edge]) -> None:
        marks = ", ".join("?" for _ in DERIVED_KINDS)
        self._db.execute(f"DELETE FROM edges WHERE kind IN ({marks})", DERIVED_KINDS)
        self.add_edges(edges)

    def add_vectors(self, category: str, vectors: Mapping[str, bytes]) -> None:
        rows = [(category, key, vector) for key, vector in vectors.items()]
        with self.transaction():
            self._db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?)", rows)

    def remove_vectors(self, category: str, keys: Iterable[str]) -> None:
        with self.transaction():
            self._db.executemany(
                "DELETE FROM vectors WHERE category = ? AND key = ?",
                [(category, key) for key in keys],
            )

    def rename_module(self, path: str, name: str, qualified_name: str) -> None:
        self._db.execute(
            "UPDATE nodes SET name = ?, qualified_name = ? WHERE id = ?",
            (name, qualified_name, path),
        )
