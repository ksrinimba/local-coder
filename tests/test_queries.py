import pytest

from local_coder.graph.indexer import refresh
from local_coder.graph.queries import CodeQueries, NameNotFound, words
from local_coder.graph.store import CodeGraph
from local_coder.project import Project

SHOP = {
    "pyproject.toml": """
        [project.scripts]
        shop = "shop.cli:main"
        broken = "shop.nowhere:main"
        """,
    "shop/__init__.py": "from .store import Store",
    "shop/__main__.py": "from shop.cli import main\nmain()",
    "shop/cli.py": """
        import requests
        from shop.store import SqlStore, run_later

        def main():
            store = SqlStore("x")
            handle(store)
            run_later(on_done)

        def handle(store: "Store"): return process(store)
        def process(store: SqlStore): store.save()
        def on_done(): finish()
        def finish(): unknown.save()
        """,
    "shop/store.py": '''
        from typing import TYPE_CHECKING
        if TYPE_CHECKING:
            from shop.cli import handle
        MAX_ROWS = 10

        class Store:
            """Keeps orders."""
            def save(self): self.write()
            def write(self): ...

        class SqlStore(Store):
            def __init__(self, path): self.path = check_path(path)
            def write(self): return MAX_ROWS
            @property
            def size(self): return 1
            @size.setter
            def size(self, value): ...

        def check_path(path): return path
        def run_later(callback): callback()
        ''',
    "shop/a.py": "from shop import b\ndef loop(n): return b.back(n)",
    "shop/b.py": "from shop import a\ndef back(n): return a.loop(n)",
    "shop/lazy.py": "def go():\n    from shop import lazy_user",
    "shop/lazy_user.py": "import shop.lazy\nif __name__ == '__main__': shop.lazy.go()",
    "tests/test_store.py": """
        from shop.store import SqlStore
        def main(): ...
        def test_save(): SqlStore("y").save()
        """,
}


@pytest.fixture
def project(make_project):
    return Project(make_project(SHOP))


@pytest.fixture
def queries(project):
    graph = CodeGraph()
    refresh(project, graph)
    return CodeQueries(graph, project)


def shown(links):
    return [(x.depth, x.node.qualified_name, x.kind, x.via.qualified_name, x.sure) for x in links]


def test_uses(queries):
    result = queries.uses(queries.find("Store.write"), 2)
    assert shown(result.direct_and_indirect) == [
        (1, "Store.save", "calls", "Store.write", True),
        (1, "SqlStore.write", "overrides", "Store.write", True),
        (2, "process", "calls", "Store.save", True),
    ]
    assert shown(result.tests) == [(2, "test_save", "calls", "Store.save", True)]
    assert result.possible == []


def test_uses_through_an_inherited_method_are_not_certain(queries):
    result = queries.uses(queries.find("SqlStore.write"), 1)
    assert shown(result.direct_and_indirect) == [
        (1, "Store.save", "calls", "SqlStore.write", False)
    ]


def test_uses_of_a_constructor_class_and_constant(queries):
    def direct(name):
        links = queries.uses(queries.find(name), 1).direct_and_indirect
        return [(link.node.qualified_name, link.kind) for link in links]

    assert direct("SqlStore.__init__") == [("main", "calls")]
    assert direct("SqlStore") == [("main", "calls"), ("process", "references"), 
                                  ("Store.save", "calls")]  # fmt: skip
    assert direct("Store") == [
        ("process", "calls"),
        ("SqlStore", "inherits"),
        ("SqlStore.write", "overrides"),
        ("shop", "imports"),
    ]
    assert direct("MAX_ROWS") == [("SqlStore.write", "references")]


def test_uses_lists_calls_that_could_not_be_traced(queries):
    possible = queries.uses(queries.find("Store.save"), 1).possible
    assert [(edge.source_id, edge.target_name) for edge in possible] == [
        ("shop/cli.py::finish", "unknown.save")
    ]


def test_calls(queries):
    result = queries.calls(queries.find("process"), 2)
    assert shown(result.links) == [
        (1, "Store.save", "calls", "process", True),
        (1, "SqlStore", "references", "process", True),
        (2, "Store.write", "calls", "Store.save", True),
        (2, "check_path", "calls", "SqlStore", True),
        (2, "Store", "inherits", "SqlStore", True),
        (2, "SqlStore.write", "calls", "Store.save", False),
    ]
    assert [edge.target_name for edge in queries.calls(queries.find("finish"), 1).untraced] == [
        "unknown.save"
    ]


def test_recursion_and_depth(queries):
    for depth in (1, 2, 50):
        links = queries.calls(queries.find("loop"), depth).links
        assert [link.node.name for link in links] == ["back"]


def test_path(queries):
    def path(start, end):
        steps = queries.path(queries.find(start), queries.find(end))
        return steps and [(x.node.qualified_name, x.kind, x.sure) for x in steps]

    assert path("shop.cli.main", "Store.write") == [
        ("handle", "calls", True),
        ("process", "calls", True),
        ("Store.save", "calls", True),
        ("Store.write", "calls", True),
    ]
    assert path("Store.save", "MAX_ROWS") == [
        ("SqlStore.write", "calls", False),
        ("MAX_ROWS", "references", True),
    ]
    assert path("shop.cli.main", "check_path") == [
        ("SqlStore", "calls", True),
        ("check_path", "calls", True),
    ]
    # Only reachable because on_done is passed along as a callback.
    assert path("shop.cli.main", "finish") == [
        ("on_done", "references", True),
        ("finish", "calls", True),
    ]
    assert path("check_path", "shop.cli.main") is None
    assert path("Store", "Store.save") == []


def test_find(queries):
    def ids(name):
        return [node.id for node in queries.find(name)]

    store = "shop/store.py"
    for name in ("Store.save", "store.Store.save", "shop.store.Store.save", "save", "save()"):
        assert ids(name) == [f"{store}::Store.save"]
    assert ids("shop.store") == ids("store.py") == ids("shop/store.py") == [store]
    assert ids("SqlStore.size") == [f"{store}::SqlStore.size", f"{store}::SqlStore.size#2"]
    assert ids("sqlstore") == [f"{store}::SqlStore"]
    assert ids("main") == ["shop/cli.py::main"]  # not the helper in the test file
    with pytest.raises(NameNotFound, match="several") as error:
        queries.find("write")
    assert "shop/store.py::SqlStore.write" in str(error.value)
    with pytest.raises(NameNotFound, match="Did you mean: .*check_path"):
        queries.find("chek_path")
    with pytest.raises(NameNotFound):
        queries.find("")


def test_overview(queries):
    result = queries.overview()
    assert (result.files, result.test_files) == (8, 1)
    assert [(item.label, item.node and item.node.id) for item in result.entry_points] == [
        ("command shop", "shop/cli.py::main"),
        ("command broken", None),
        ("python -m", "shop/__main__.py"),
        ("script", "shop/lazy_user.py"),
    ]
    # Type-only and in-function imports never cause a cycle at runtime.
    assert [[node.name for node in cycle] for cycle in result.cycles] == [["a", "b"]]
    layers = [[node.name for node in layer] for layer in result.layers]
    assert layers.index(["__main__"]) == 0
    position = {name: number for number, layer in enumerate(layers) for name in layer}
    assert position["__main__"] < position["cli"] < position["store"]
    assert position["a"] == position["b"]
    assert result.libraries == ["requests"]


def test_words():
    assert "gzip" in words("GZipDecoder")
    assert words("getHTTPResponse_code2 Limiting sizes", joined=False) == [
        "get", "http", "respons", "cod", "limit", "siz"
    ]  # fmt: skip


def test_search(queries):
    def first(text):
        return [match.node.qualified_name for match in queries.search(text)][0]

    assert first("where are orders kept?") == "Store"
    assert first("checking the path") == "check_path"
    assert first("what is MAX_ROWS for") == "MAX_ROWS"
    assert first("callback") == "run_later"
    assert "main" in [match.node.name for match in queries.search("done")]  # only in the body
    assert queries.search("the of and") == [] == queries.search("")
    assert len(queries.search("shop store", limit=3)) == 3
