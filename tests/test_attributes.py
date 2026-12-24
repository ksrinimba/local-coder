import pytest

from local_coder import report
from local_coder.graph.indexer import refresh
from local_coder.graph.queries import CodeQueries, NameNotFound
from local_coder.graph.store import CodeGraph
from local_coder.intent import match_rules
from local_coder.project import Project

PROJECT = {
    "agent.py": """
        from dataclasses import dataclass

        @dataclass
        class Limits:
            max_steps: int = 3
            name: str = ""

        class Base:
            def __init__(self, read_only=False): self.read_only = read_only
            @property
            def is_open(self): return True

        class Agent(Base):
            def approve(self):
                def inner(): return self.read_only
                return inner() and self.is_open
            @staticmethod
            def other(self): return self.read_only

        class Other:
            def __init__(self): self.name = "x"

        def child(): return Agent(read_only=True)
        def limits(): return Limits(max_steps=1, name="a", missing=2)
        def show(thing): return thing.max_steps, thing.name, thing.read_only
        """,
    "test_agent.py": "import agent\ndef test_child(): assert agent.child().read_only",
}


@pytest.fixture
def queries(make_project, tmp_path):
    project = Project(make_project(PROJECT))
    with CodeGraph(tmp_path / "graph.sqlite3") as graph:
        refresh(project, graph)
        return CodeQueries(graph, project)


def users(name, queries):
    result = queries.uses(queries.find(name), 1)
    return {(link.node.qualified_name, link.kind, link.sure) for link in result.direct_and_indirect}


def test_uses_of_an_inherited_attribute(queries):
    assert users("read_only", queries) == {
        ("Base.__init__", "sets", True),
        ("Agent.approve.inner", "reads", True),
        ("child", "sets", True),
        ("show", "reads", False),  # only one class has this attribute, but it may be another object
        ("Agent.other", "reads", False),  # `self` is an ordinary argument here
    }
    assert queries.find("self.read_only") == queries.find("Base.read_only")


def test_fields_of_a_dataclass(queries):
    assert users("max_steps", queries) == {
        ("Limits", "sets", True),
        ("limits", "sets", True),
        ("show", "reads", False),
    }
    # Two classes have a `name`, so `thing.name` says nothing.
    assert users("Limits.name", queries) == {("Limits", "sets", True), ("limits", "sets", True)}


def test_everyday_names_and_properties_are_not_taken_for_attributes(queries):
    with pytest.raises(NameNotFound):
        queries.find("name")
    assert [node.kind for node in queries.find("is_open")] == ["method"]


def test_fixed_settings(queries):
    [child] = queries.find("child")
    [(written, readers)] = queries.fixed_settings(child)
    assert written == "read_only=True"
    assert [node.qualified_name for node in readers] == ["Agent.approve.inner"]


@pytest.mark.parametrize(
    "text", ["who sets self.read_only?", "where is read_only read?", "what reads read_only"]
)
def test_questions(queries, text):
    reading = match_rules(text, queries)
    assert (reading.intent, reading.targets[0][0].qualified_name) == ("uses", "Base.read_only")


def test_report(queries):
    targets = queries.find("read_only")
    text = report.uses(queries, targets, queries.uses(targets, 1), False)
    assert text.startswith("Base.read_only  (agent.py:9)")
    assert "sets it" in text and "reads it (possibly)" in text
