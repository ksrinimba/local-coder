import re

import pytest

from local_coder import meaning
from local_coder.graph.indexer import refresh
from local_coder.graph.queries import CodeQueries, NameNotFound
from local_coder.graph.store import CodeGraph
from local_coder.meaning import Embedder
from local_coder.model import BaseModelClient
from local_coder.project import Project

PROJECT = {
    "app.py": """
        LIMIT = 5
        def approve(tool): return input("allow dangerous operations?")
        def clip(text): return text
        def main(): clip(approve("x"))
        class Box:
            def save(self): ...
        class Tin:
            def save(self): ...
        def path(): ...
        """,
    "test_app.py": "def test_approve(): 'dangerous operations'",
}


class WordClient(BaseModelClient):
    """Embeds a text as the set of words in it, so that shared words mean a similar text."""

    def __init__(self):
        self.vocabulary = {}
        self.embedded = []

    def embed(self, model, texts):
        self.embedded += texts
        vectors = []
        for text in texts:
            vector = [0.0] * 2000
            for word in re.findall(r"\w+", text.partition(": ")[2].lower()):
                vector[self.vocabulary.setdefault(word, len(self.vocabulary))] = 1.0
            vectors.append(vector)
        return vectors


@pytest.fixture
def setup(make_project):
    project = Project(make_project(PROJECT))
    graph = CodeGraph()
    refresh(project, graph)
    client = WordClient()
    return CodeQueries(graph, project), Embedder(client, "embed", graph), client, graph


def suggested(text, setup):
    queries, embedder, *_ = setup
    return [
        " ".join([reading.intent, *(group[0].qualified_name for group in reading.targets)])
        for reading in meaning.suggest(text, queries, embedder)
    ]


def test_suggests_at_most_two_readings(setup):
    found = suggested("hmm who then calls clip?", setup)
    assert found[0] == "uses clip" and len(found) == 2


def test_path_direction_follows_the_wording(setup):
    assert suggested("say how does main ever reach clip", setup)[0] == "path main clip"
    assert suggested("say is clip ever reachable from main", setup)[0] == "path main clip"


def test_a_name_used_twice_counts_once(setup):
    assert suggested("hmm who calls clip, who uses clip", setup)[0] == "uses clip"


def test_no_suggestion_when_a_model_question_is_closest(setup):
    assert suggested("so what does clip return, roughly", setup) == []


def test_everyday_words_are_not_taken_for_names(setup):
    assert "path" not in suggested("where do we check the path?", setup)[0]


def test_ambiguous_name_is_reported(setup):
    with pytest.raises(NameNotFound, match="nothing|several"):
        suggested("anything calling save() lately", setup)


def test_search_ranks_by_meaning_and_leaves_out_tests(setup):
    queries, embedder, *_ = setup
    names = [m.node.name for m in meaning.search("dangerous operations", queries, embedder)]
    assert names[0] == "approve" and "test_approve" not in names
    found = meaning.search("dangerous operations", queries, embedder, with_tests=True)
    assert "test_approve" in [match.node.name for match in found]


def test_search_puts_named_code_first(setup):
    queries, embedder, *_ = setup
    assert meaning.search("clip", queries, embedder)[0].node.name == "clip"
    assert meaning.search("LIMIT", queries, embedder)[0].node.name == "LIMIT"


def test_only_changed_code_is_embedded_again(setup):
    queries, embedder, client, graph = setup
    meaning.search("x", queries, embedder)
    stored = len(graph.vectors("code"))
    assert stored == 9  # LIMIT, approve, clip, main, two classes, two methods, path

    path = queries.project.root / "app.py"
    path.write_text(path.read_text().replace("return text", "return text.strip()"))
    refresh(queries.project, graph)
    client.embedded.clear()
    meaning.search("x", CodeQueries(graph, queries.project), embedder)
    assert len(client.embedded) == 2  # the question and clip
    assert len(graph.vectors("code")) == stored  # the outdated vector is gone
