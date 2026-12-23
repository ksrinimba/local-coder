from pathlib import Path

import pytest

from local_coder.graph.indexer import refresh
from local_coder.graph.queries import CodeQueries, NameNotFound
from local_coder.graph.store import CodeGraph
from local_coder.intent import match_rules
from local_coder.project import Project

# Names that are also everyday words are deliberate: search, path, report, main, save.
PROJECT = {
    "shop/__init__.py": "",
    "shop/store.py": """
        MAX_ROWS = 10
        class Session:
            def save(self): ...
        def save_order(order): return MAX_ROWS
        def load_config(file): return path(file)
        def path(name): ...
        """,
    "shop/cart.py": """
        from shop.store import save_order
        class Cart:
            def pay(self): save_order(clip("x"))
            def save(self): ...
        def clip(text): ...
        def search(text): return clip(text)
        def report(): ...
        """,
    "shop/cli.py": """
        from shop.cart import Cart
        from shop.store import load_config
        def main():
            load_config("a")
            Cart().pay()
        """,
}


@pytest.fixture
def queries(make_project, tmp_path):
    project = Project(make_project(PROJECT))
    with CodeGraph(tmp_path / "graph.sqlite3") as graph:
        refresh(project, graph)
        return CodeQueries(graph, project)


def read(text, queries):
    """Describe how a question was read, in the notation of intent_questions.txt."""
    try:
        reading = match_rules(text, queries)
    except NameNotFound:
        return "unknown"
    if reading is None:
        return "model"
    names = [
        group[0].id if group[0].kind == "module" else group[0].qualified_name
        for group in reading.targets
    ]
    return " ".join([reading.intent, *names])


def questions(section):
    text = (Path(__file__).parent / "intent_questions.txt").read_text(encoding="utf-8")
    lines = text.partition(f"[{section}]\n")[2].partition("\n[")[0].splitlines()
    return [tuple(line.split(" | ")) for line in lines if " | " in line]


@pytest.mark.parametrize(("section", "least"), [("dev", 66), ("held", 59), ("casual", 78)])
def test_no_question_is_misread(queries, section, least):
    """Leaving a question to the model is acceptable. Answering a different one is not."""
    results = [(text, wanted, read(text, queries)) for wanted, text in questions(section)]
    right = [
        text
        for text, wanted, got in results
        if got == wanted or (wanted == "search" and got.startswith("search"))
    ]
    misread = [item for item in results if item[2] != "model" and item[0] not in right]
    assert not misread
    assert len(right) >= least


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("who calls clip and what would break if it changed?", "uses clip"),
        ("who calls clip and what does it call?", "model"),
        ("who calls clip? who calls search?", "model"),
    ],
)
def test_two_questions_need_the_same_answer(queries, text, expected):
    assert read(text, queries) == expected


def test_everyday_words_are_not_names(queries):
    assert read("who calls it?", queries) == "model"
    assert read("who calls search?", queries) == "uses search"


def test_ambiguous_and_misspelt_names_are_reported(queries):
    with pytest.raises(NameNotFound, match="Cart.save"):
        match_rules("who calls save?", queries)
    with pytest.raises(NameNotFound, match="Did you mean: load_config"):
        match_rules("what does load_confg call?", queries)


def test_question_to_confirm(queries):
    reading = match_rules("how does main reach clip", queries)
    assert reading.question(queries) == "How does shop.cli.main reach shop.cart.clip?"
    reading = match_rules("where are discounts applied?", queries)
    assert reading.question(queries) == "Which code best matches: where are discounts applied?"


@pytest.mark.parametrize("text", ["", "?", "   ", "who calls", "a" * 20_000, "who " * 5_000])
def test_odd_input(queries, text):
    assert match_rules(text, queries) is None
