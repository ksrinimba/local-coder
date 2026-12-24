import pytest

from local_coder import guess, report
from local_coder.graph.indexer import refresh
from local_coder.graph.queries import CodeQueries
from local_coder.graph.store import CodeGraph
from local_coder.intent import match_rules
from local_coder.project import Project

PROJECT = {
    "app.py": """
        LIMIT = 3
        class Prompt:
            def text(self): return "x"
            def unused(self): ...
        class Box:
            def save(self): ...
        class Shelf:
            def save(self): ...
        def read(): ...
        def build(prompt: Prompt): return prompt.text()
        def ask(prompt: Prompt): return build(prompt)
        """,
    "test_app.py": "import app\ndef test_ask(): app.ask(helper())\ndef helper(): ...",
}


@pytest.fixture
def queries(make_project, tmp_path):
    project = Project(make_project(PROJECT))
    with CodeGraph(tmp_path / "graph.sqlite3") as graph:
        refresh(project, graph)
        return CodeQueries(graph, project)


def labels(text, queries):
    return [
        " ".join([item.intent, *(group[0].qualified_name for group in item.targets)])
        for item in guess.suggest(text, queries)
    ]


@pytest.mark.parametrize(
    ("text", "first"),
    [
        ("tell me who is calling Prompt these days", "uses Prompt"),
        ("so the Prompt methods then", "methods Prompt"),
        ("the source for Prompt would help", "show Prompt"),
        ("Prompt, what other functions does it call", "calls Prompt"),
        ("is it the promt class", "uses Prompt"),  # misspelt
        ("what does read return", "show read"),
        ("read", "uses read"),
        ("what about build and ask", "path build ask"),
        ("which tests touch helper", "uses helper"),
    ],
)
def test_first_suggestion(queries, text, first):
    assert labels(text, queries)[0] == first


@pytest.mark.parametrize(
    "text",
    [
        "what stops a file from being read?",
        "do people ask questions?",
        "how is the prompt built?",
        "is that good?",
        "where do callers end up?",
        "who made helper()?",  # only in tests
    ],
)
def test_everyday_words_are_not_names(queries, text):
    assert labels(text, queries) == []


def test_offers_each_thing_with_an_unclear_name(queries):
    assert labels("who calls `save` then", queries) == ["uses Box.save", "uses Shelf.save"]


def test_options_fit_the_kind_of_code(queries):
    assert labels("LIMIT", queries) == ["uses LIMIT", "show LIMIT"]
    assert "methods read" not in labels("read", queries)


@pytest.mark.parametrize(
    ("text", "question"),
    [
        ("show Prompt Class", "Show the code of app.Prompt"),
        ("can you show me the code of build?", "Show the code of app.build"),
        ("show build()", "Show the code of app.build"),
        ("who calls Prompt methods?", "Who calls the methods of app.Prompt?"),
        ("who calls the methods of Prompt?", "Who calls the methods of app.Prompt?"),
        ("callers of Prompt's methods", "Who calls the methods of app.Prompt?"),
        ("show me who calls build", "Who uses app.build, and what might break if it changes?"),
    ],
)
def test_clear_wordings(queries, text, question):
    assert match_rules(text, queries).question(queries) == question


def test_callers_of_methods(queries):
    text = report.methods(queries, queries.find("Prompt"))
    assert "text  build  calls it  app.py:10" in text
    assert "No uses found outside tests: unused" in text


def test_show(queries):
    text = report.show(queries, queries.find("Prompt"))
    assert text.startswith(
        "Prompt  (app.py:2-4)\n\n    2  class Prompt:\n    3      def text(self)"
    )
    contents = report.show(queries, queries.find("app.py"))
    assert "Contents" in contents and "app.py:9" in contents and "return" not in contents


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("who calls it?", "who calls app.Prompt?"),
        ("show its code", "show app.Prompt's code"),
        ("what does this class do?", "what does app.Prompt do?"),
        ("who calls build and what does it call?", None),  # "it" is build
        ("it's wrong", None),
        ("who made that's", None),
    ],
)
def test_pronouns(queries, text, expected):
    assert guess.replace_pronoun(text, tuple(queries.find("Prompt")), queries) == expected
