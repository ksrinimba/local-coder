import pytest

from local_coder.graph import indexer
from local_coder.graph.indexer import refresh
from local_coder.graph.store import CodeGraph
from local_coder.project import Project

ZOO = {
    "zoo/__init__.py": "from .animals import Dog",
    "zoo/animals.py": """
        import functools
        import json

        LIMIT = 3

        def logged(function): return function

        class Animal:
            def speak(self): return self.sound()
            def sound(self): raise NotImplementedError

        class Dog(Animal):
            @logged
            @functools.cache
            def sound(self): return str(LIMIT)
            @staticmethod
            def make(): return Dog.make()

        class Puppy(Dog, dict):
            def sound(self): return super().sound()

        def load(text, make: Dog = None, callback=None):
            json.loads(text)
            callback()
            "".join(text)
            text.speak()
            return sorted(text, key=logged)
        """,
    "zoo/time.py": "def now(): return 0",
    "app.py": """
        import zoo
        from zoo import animals as pets, time
        from zoo.animals import load as read

        def main():
            zoo.Dog().speak()
            pets.Puppy().sound()
            read(""); time.now()
        """,
    "tests/test_app.py": """
        from app import main
        from zoo.animals import load

        class TestApp:
            def test_main(self):
                def inner(): load("")
                main(); main()

        def helper(): main()
        """,
}


@pytest.fixture
def zoo(make_project):
    graph = CodeGraph()
    assert refresh(Project(make_project(ZOO)), graph).failed_lookups == 0
    return graph


def pairs(graph, kind, source=""):
    return [
        (e.source_id.rpartition("::")[2], e.target_name, e.target_id, e.confidence)
        for e in graph.edges(kind)
        if e.source_id.startswith(source)
    ]


ANIMALS = "zoo/animals.py"


def test_calls_across_modules(zoo):
    assert pairs(zoo, "calls", "app.py") == [
        ("main", "(...).speak", f"{ANIMALS}::Animal.speak", "resolved"),
        ("main", "zoo.Dog", f"{ANIMALS}::Dog", "resolved"),
        ("main", "(...).sound", f"{ANIMALS}::Puppy.sound", "resolved"),
        ("main", "pets.Puppy", f"{ANIMALS}::Puppy", "resolved"),
        ("main", "read", f"{ANIMALS}::load", "resolved"),
        ("main", "time.now", "zoo/time.py::now", "resolved"),
    ]


def test_calls_within_a_module(zoo):
    assert pairs(zoo, "calls", ANIMALS) == [
        ("Animal.speak", "self.sound", f"{ANIMALS}::Animal.sound", "resolved"),
        ("Dog.make", "Dog.make", f"{ANIMALS}::Dog.make", "resolved"),
        ("Puppy.sound", "(...).sound", f"{ANIMALS}::Dog.sound", "resolved"),
        ("load", "json.loads", "ext:json", "resolved"),
        ("load", "text.speak", None, "unresolved"),
    ]


def test_inheritance_decorators_and_references(zoo):
    assert pairs(zoo, "inherits") == [
        ("Dog", "Animal", f"{ANIMALS}::Animal", "resolved"),
        ("Puppy", "Dog", f"{ANIMALS}::Dog", "resolved"),
    ]
    assert pairs(zoo, "decorated_by") == [
        ("Dog.sound", "logged", f"{ANIMALS}::logged", "resolved"),
        ("Dog.sound", "functools.cache", "ext:functools", "resolved"),
    ]
    assert pairs(zoo, "references", ANIMALS) == [
        ("Dog.make", "Dog", f"{ANIMALS}::Dog", "resolved"),
        ("Dog.sound", "LIMIT", f"{ANIMALS}::LIMIT", "resolved"),
        ("load", "Dog", f"{ANIMALS}::Dog", "resolved"),
        ("load", "logged", f"{ANIMALS}::logged", "resolved"),
    ]


def test_overrides_and_tests(zoo):
    assert pairs(zoo, "overrides") == [
        ("Dog.sound", "Animal.sound", f"{ANIMALS}::Animal.sound", "resolved"),
        ("Puppy.sound", "Dog.sound", f"{ANIMALS}::Dog.sound", "resolved"),
    ]
    assert pairs(zoo, "tests") == [
        ("TestApp.test_main", "load", f"{ANIMALS}::load", "resolved"),
        ("TestApp.test_main", "main", "app.py::main", "resolved"),
    ]


def test_every_edge_points_to_a_known_node(zoo):
    ids = {node.id for node in zoo.nodes()}
    for edge in zoo.edges():
        assert edge.source_id in ids
        assert edge.target_id in ids or (edge.target_id is None and edge.confidence == "unresolved")


def test_shadowed_names_are_not_linked(make_project):
    source = """
        import json
        def run(): ...
        def uses_parameter(run, json): run(); json.loads()
        def uses_local():
            run = lambda: 0
            run()
        """
    graph = CodeGraph()
    refresh(Project(make_project({"a.py": source})), graph)
    assert all(e.target_id is None for e in graph.edges("calls"))


def test_non_ascii_and_unusual_line_endings(make_project):
    root = make_project({"b.py": ""})
    text = "def f(x): ...\r\nã = 'é'; f(f'{f(\"ü\")}')\r\n\x0cclass Ünï: ...\r\nÜnï()\r\n"
    (root / "a.py").write_bytes(b"\xef\xbb\xbf" + text.encode())
    (root / "latin.py").write_bytes(
        "# coding: latin-1\nx = 'é'; import a; a.f(1)\n".encode("latin-1")
    )
    graph = CodeGraph()
    refresh(Project(root), graph)
    assert {e.target_id for e in graph.edges("calls")} == {"a.py::f", "a.py::Ünï"}
    assert "latin.py" in {e.source_id for e in graph.edges("calls")}


def test_only_affected_files_are_linked_again(make_project, monkeypatch):
    project = Project(make_project(ZOO | {"other.py": "class Other: ...\nx.brand_new()"}))
    graph = CodeGraph()
    assert refresh(project, graph).linked == 6
    linked = []
    original = indexer.UsageLinker.edges
    monkeypatch.setattr(
        indexer.UsageLinker, "edges", lambda s, p, b: (linked.append(p), original(s, p, b))[1]
    )

    def change(path, source):
        linked.clear()
        make_project({path: source})
        refresh(project, graph)
        fresh = CodeGraph()
        relinked = list(linked)
        refresh(project, fresh)
        assert graph.edges() == fresh.edges() and graph.nodes() == fresh.nodes()
        return relinked

    # app.py imports zoo.time, and test_app.py imports app.py
    assert change("zoo/time.py", "def now(): return 1") == [
        "app.py", "tests/test_app.py", "zoo/time.py"
    ]  # fmt: skip
    assert change("other.py", "class Other: 'changed'\nx.brand_new()") == ["other.py"]
    # A new definition name affects files that mention it, even without an import.
    assert "other.py" in change("zoo/time.py", "def now(): ...\ndef brand_new(): ...")


def test_a_new_jedi_version_links_everything_again(make_project, monkeypatch):
    project, graph = Project(make_project(ZOO)), CodeGraph()
    refresh(project, graph)
    assert refresh(project, graph).linked == 0
    monkeypatch.setattr(indexer, "RESOLVER", "newer")
    assert refresh(project, graph).linked == 5


def test_project_code_is_never_run(make_project, tmp_path, monkeypatch):
    """Jedi imports modules it takes for compiled ones, so tempt it with every kind we know."""
    marker = tmp_path / "ran.txt"
    source = f"open({str(marker)!r}, 'a').write(__name__)\ndef f(): ...\n"
    names = ["pkg", "pkg.time", "pkg._io", "pkg.sub", "pkg.sub._thread", "gi", "plain", "json"]
    packages = {"pkg", "pkg.sub"}
    files = {
        name.replace(".", "/") + ("/__init__.py" if name in packages else ".py"): source
        for name in names
    }
    uses = "".join(f"import {name}\n{name}.f()\n" for name in names)
    uses += "from pkg import time, compiled, _io\ntime.f(); compiled.f(); _io.f()\n"
    root = make_project(
        files | {"main.py": uses, "pkg/compiled.so": "x", "sitecustomize.py": source}
    )
    # The dangerous case: running from inside the project puts it on our own path.
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.chdir(root)
    graph = CodeGraph()
    refresh(Project(root), graph)
    assert not marker.exists()
    found = {e.target_id for e in graph.edges("calls") if e.source_id == "main.py"}
    assert {"pkg/time.py::f", "pkg/_io.py::f", "gi.py::f", "plain.py::f"} <= found
