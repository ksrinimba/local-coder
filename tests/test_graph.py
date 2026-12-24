import sqlite3

import pytest

from local_coder.graph import store
from local_coder.graph.indexer import refresh
from local_coder.graph.store import CodeGraph, graph_path
from local_coder.project import Project

SHOP = {
    "src/shop/__init__.py": "from .cart import Cart",
    "src/shop/cart.py": '''
        """Shopping cart."""
        import os.path
        from shop import prices
        from shop.prices import TAX, total as add_up

        LIMIT: int = 10

        class Cart(dict, metaclass=type):
            """Holds items.

            More detail."""

            @property
            def size(self) -> int:
                return len(self)

            @size.setter
            def size(self, value): ...

            async def pay(self, *cards, tip=0.1):
                from . import missing
                def helper(): ...
        ''',
    "src/shop/prices.py": """
        TAX, _ = 0.2, None
        def total(items): return sum(items)
        """,
    "tests/test_cart.py": """
        import httpx
        import shop.nothing
        from shop import Cart
        from helpers import make
        from shop.cart import *
        """,
    "tests/helpers.py": "def make(): ...",
}


def build(root):
    graph = CodeGraph()
    refresh(Project(root), graph)
    return graph


def dump(graph):
    return (
        graph.files(),
        graph.nodes(),
        graph.edges(),
        sorted(map(str, graph.raw_imports())),
        (graph.accesses()),
    )


def test_nodes_match_hand_written_list(make_project):
    nodes = build(make_project(SHOP)).nodes()
    assert [(n.id, n.kind, n.qualified_name, n.start_line, n.end_line) for n in nodes] == [
        ("ext:httpx", "external", "httpx", None, None),
        ("ext:os", "external", "os", None, None),
        ("src/shop/__init__.py", "module", "shop", 1, 1),
        ("src/shop/cart.py", "module", "shop.cart", 1, 22),
        ("src/shop/cart.py::Cart", "class", "Cart", 8, 22),
        ("src/shop/cart.py::Cart.pay", "method", "Cart.pay", 20, 22),
        ("src/shop/cart.py::Cart.pay.helper", "function", "Cart.pay.helper", 22, 22),
        ("src/shop/cart.py::Cart.size", "method", "Cart.size", 13, 15),
        ("src/shop/cart.py::Cart.size#2", "method", "Cart.size", 17, 18),
        ("src/shop/cart.py::LIMIT", "constant", "LIMIT", 6, 6),
        ("src/shop/prices.py", "module", "shop.prices", 1, 2),
        ("src/shop/prices.py::TAX", "constant", "TAX", 1, 1),
        ("src/shop/prices.py::_", "constant", "_", 1, 1),
        ("src/shop/prices.py::total", "function", "total", 2, 2),
        ("tests/helpers.py", "module", "tests.helpers", 1, 1),
        ("tests/helpers.py::make", "function", "make", 1, 1),
        ("tests/test_cart.py", "module", "tests.test_cart", 1, 5),
    ]


def test_import_edges_match_hand_written_list(make_project):
    edges = build(make_project(SHOP)).edges("imports")
    cart, test = "src/shop/cart.py", "tests/test_cart.py"
    assert [(e.source_id, e.line, e.target_name, e.target_id, e.confidence) for e in edges] == [
        ("src/shop/__init__.py", 1, ".cart.Cart", f"{cart}::Cart", "resolved"),
        (cart, 2, "os.path", "ext:os", "resolved"),
        (cart, 3, "shop.prices", "src/shop/prices.py", "resolved"),
        (cart, 4, "shop.prices.TAX", "src/shop/prices.py::TAX", "resolved"),
        (cart, 4, "shop.prices.total", "src/shop/prices.py::total", "resolved"),
        (f"{cart}::Cart.pay", 21, ".missing", "src/shop/__init__.py", "inferred"),
        (test, 1, "httpx", "ext:httpx", "resolved"),
        (test, 2, "shop.nothing", None, "unresolved"),
        (test, 3, "shop.Cart", "src/shop/__init__.py", "inferred"),
        (test, 4, "helpers.make", "tests/helpers.py::make", "inferred"),
        (test, 5, "shop.cart.*", cart, "resolved"),
    ]


def test_contains_edges_signatures_and_docstrings(make_project):
    graph = build(make_project(SHOP))
    cart = "src/shop/cart.py"
    contains = [(e.source_id, e.target_id) for e in graph.edges("contains")]
    assert (cart, f"{cart}::Cart") in contains
    assert (f"{cart}::Cart.pay", f"{cart}::Cart.pay.helper") in contains
    assert len(contains) == sum(n.kind not in ("module", "external") for n in graph.nodes())
    assert graph.node(cart).docstring == "Shopping cart."
    assert graph.node(f"{cart}::Cart").signature == "class Cart(dict, metaclass=type)"
    assert graph.node(f"{cart}::Cart").docstring == "Holds items.\n\nMore detail."
    assert graph.node(f"{cart}::Cart.pay").signature == "async def pay(self, *cards, tip=0.1)"
    assert graph.node(f"{cart}::LIMIT").signature == "LIMIT: int = 10"


def test_definitions_inside_blocks_and_repeated_classes(make_project):
    root = make_project(
        {
            "a.py": """
            try:
                import fast
            except ImportError:
                fast = None
            if fast:
                class A:
                    def run(self): ...
            else:
                class A:
                    def run(self): ...
            """
        }
    )
    graph = build(root)
    assert [n.id for n in graph.nodes() if n.file and n.kind != "module"] == [
        "a.py::A",
        "a.py::A#2",
        "a.py::A#2.run",
        "a.py::A.run",
        "a.py::fast",
    ]
    assert graph.edges("imports")[0].source_id == "a.py"


def test_same_module_name_prefers_the_nearest(make_project):
    files = {f"{s}/app/{f}.py": "" for s in ("one", "two") for f in ("__init__", "db")}
    root = make_project(files | {"two/app/main.py": "import app.db"})
    edge = build(root).edges("imports")[0]
    assert (edge.target_id, edge.confidence) == ("two/app/db.py", "inferred")


@pytest.mark.parametrize("folder", ["", "src/"])
def test_packages_inside_a_folder_without_init(make_project, folder):
    package = f"{folder}company/tools"
    root = make_project(
        {
            f"{package}/__init__.py": "",
            f"{package}/run.py": "def go(): ...",
            "main.py": "from company.tools.run import go\ngo()",
        }
    )
    graph = build(root)
    for kind in ("imports", "calls"):
        assert [e.target_id for e in graph.edges(kind)] == [f"{package}/run.py::go"]
    make_project({f"{package}/run.py": "class go: ..."})
    refresh(Project(root), graph)
    assert dump(graph) == dump(build(root))


@pytest.mark.parametrize(
    "source",
    [b"def (", b"x = '\0'", b"# coding: nope\n", b"\xff", b"(" * 5000, b"-" * 50000 + b"1"],
)
def test_unparsed_files_are_recorded_and_still_importable(make_project, source):
    root = make_project({"good.py": "import bad"})
    (root / "bad.py").write_bytes(source)
    graph = CodeGraph()
    result = refresh(Project(root), graph)
    assert [record.path for record in result.unparsed] == ["bad.py"]
    assert result.unparsed[0].error
    assert graph.edges("imports")[0].target_id == "bad.py"


def test_odd_but_valid_source(make_project):
    root = make_project({"empty.py": ""})
    (root / "odd.py").write_bytes(b"\xef\xbb\xbfX = '\\ud800\\d'\r\n\x0cdef f(): '\\ud800'\r\n")
    graph = CodeGraph()
    assert refresh(Project(root), graph).unparsed == []
    assert graph.node("odd.py::f").start_line == 2


def test_each_refresh_equals_a_full_rebuild(make_project):
    root = make_project(SHOP)
    graph = build(root)

    def step(expected):
        result = refresh(Project(root), graph)
        assert (result.added, result.changed, result.removed) == expected
        assert dump(graph) == dump(build(root))

    step((0, 0, 0))
    make_project({"src/shop/prices.py": "TAX = 1"})  # a symbol imported elsewhere disappears
    step((0, 1, 0))
    make_project(
        {"src/shop/missing.py": "", "src/shop/nothing.py": ""}
    )  # unresolved imports appear
    step((2, 0, 0))
    make_project({"src/shop/cart.py": "class Cart("})
    step((0, 1, 0))
    make_project({"src/shop/cart.py": SHOP["src/shop/cart.py"]})
    step((0, 1, 0))
    (root / "src/shop/__init__.py").unlink()  # renames nothing here, but unlinks the package
    step((0, 0, 1))
    make_project({"tests/__init__.py": "", "httpx.py": ""})  # an external becomes internal
    step((2, 0, 0))
    (root / "tests/test_cart.py").unlink()
    step((0, 0, 1))


def test_unchanged_files_are_not_parsed_again(make_project, monkeypatch):
    root = make_project(SHOP)
    graph = build(root)
    parsed = []
    original = store.CodeGraph.add_file
    monkeypatch.setattr(
        store.CodeGraph, "add_file", lambda s, r, *a: (parsed.append(r.path), original(s, r, *a))
    )
    make_project({"tests/helpers.py": "def other(): ..."})
    refresh(Project(root), graph)
    assert parsed == ["tests/helpers.py"]


def test_failed_refresh_leaves_the_graph_as_it_was(make_project):
    root = make_project(SHOP)
    graph = build(root)
    before = dump(graph)
    make_project({"src/shop/prices.py": "NEW = 1"})

    def stop(stage, done, total):
        if stage == "Linking" and done == total:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        refresh(Project(root), graph, stop)
    assert dump(graph) == before


def test_old_or_damaged_graph_files_are_rebuilt(make_project, tmp_path, monkeypatch):
    project = Project(make_project(SHOP))
    path = graph_path(tmp_path / "graphs", project.root)
    with CodeGraph(path) as graph:
        refresh(project, graph)
    with CodeGraph(path) as graph:
        assert refresh(project, graph).unchanged == 5

    monkeypatch.setattr(store, "SCHEMA_VERSION", 999)
    with CodeGraph(path) as graph:
        assert graph.files() == []

    path.write_bytes(b"not a database" * 100)
    with CodeGraph(path) as graph:
        assert graph.files() == []


def test_locked_graph_is_not_deleted(tmp_path, monkeypatch):
    path = tmp_path / "graph.sqlite3"
    CodeGraph(path).close()
    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: connect(*a, **k, timeout=0))
    other = connect(path, isolation_level=None)
    other.execute("BEGIN EXCLUSIVE")
    with pytest.raises(sqlite3.OperationalError):
        CodeGraph(path)
    other.close()
    assert path.exists()
