import re
from dataclasses import replace

import pytest

from local_coder.config import Config
from local_coder.context import (
    PromptTooLarge,
    assemble,
    check_citations,
    estimate_tokens,
    prompt_budget,
)
from local_coder.graph.indexer import refresh
from local_coder.graph.queries import CodeQueries
from local_coder.graph.store import CodeGraph
from local_coder.intent import Reading
from local_coder.model import Chunk, FakeModelClient
from local_coder.project import Project
from local_coder.workflows.understand import prepare

PROJECT = {
    "app.py": '''
        MAX_HISTORY = 100

        class Agent:
            """Talks to the model."""
            def prompt(self): return self.history_text()
            def history_text(self):
                """Limit the size of earlier messages."""
                return clip("messages", MAX_HISTORY)

        def clip(text, limit):
            return text[:limit]

        def main():
            Agent().prompt()

        def long_one():
            """Does a lot."""
            BODY
        '''.replace("BODY", "\n            ".join(f"value_{n} = {n}" for n in range(300))),
    "test_app.py": "import app\ndef test_clip(): app.clip('x', 1)",
    "README.md": "A tiny agent.",
}


@pytest.fixture
def queries(make_project):
    project = Project(make_project(PROJECT))
    graph = CodeGraph()
    refresh(project, graph)
    return CodeQueries(graph, project)


def names(nodes):
    return [node.qualified_name for node in nodes]


def build(reading, queries, *replies, context=50_000, lookup=False):
    config = Config()
    config = replace(config, understand=replace(config.understand, allow_model_lookup=lookup))
    client, notes = FakeModelClient(replies), []
    return prepare(reading, queries, client, config, None, context, notes.append), client, notes


def reading(intent, queries, *targets, text=""):
    return Reading(intent, text, tuple(tuple(queries.find(name)) for name in targets))


def test_source_has_its_real_line_numbers(queries):
    prompt, *_ = build(reading("uses", queries, "clip"), queries)
    lines = (queries.project.root / "app.py").read_text().split("\n")
    numbered = re.findall(r"^ *(\d+)\| (.*)$", prompt.text, re.MULTILINE)
    assert numbered and all(lines[int(number) - 1] == line for number, line in numbered)


def test_open_question_includes_found_code_and_what_it_uses(queries):
    question = "How does the agent limit the size of messages?"
    prompt, *_ = build(Reading("open", question), queries)
    assert {"Agent.history_text", "clip"} <= set(names(prompt.shown)) or "Agent" in names(
        prompt.shown
    )
    assert "clip" in names(prompt.shown)
    assert prompt.messages[1]["content"].endswith(question)
    assert "test_clip" not in prompt.text


def test_code_that_reads_a_fixed_setting_is_included(make_project):
    source = """
        class Agent:
            def __init__(self, read_only=False): self.read_only = read_only
            def approve(self): return not self.read_only
        def delegate(): return Agent(read_only=True)
        """
    graph = CodeGraph()
    project = Project(make_project({"agent.py": source}))
    refresh(project, graph)
    prompt, *_ = build(Reading("open", "zzz delegate()?"), CodeQueries(graph, project))
    assert "Agent.approve" in names(prompt.shown)
    assert "passes read_only=True, which is read by Agent.approve (agent.py:3-3)" in prompt.text


def test_lookup_adds_code_the_first_search_missed(queries):
    question = Reading("open", "zzz?")
    assert "clip" not in names(build(question, queries)[0].shown)
    prompt, client, notes = build(question, queries, '{"searches": ["clip"]}', lookup=True)
    assert "clip" in names(prompt.shown)
    assert "Also searching for: clip" in notes
    assert "zzz?" in client.requests[0]["messages"][1]["content"]


def test_a_failed_lookup_does_not_stop_the_answer(queries):
    prompt, _, notes = build(Reading("open", "clip?"), queries, "nonsense", "again", lookup=True)
    assert "clip" in names(prompt.shown)
    assert any("Continuing without" in note for note in notes)
    endless = [Chunk("thinking", "hmm"), Chunk("end", finish_reason="length")]
    prompt, client, _ = build(Reading("open", "clip?"), queries, endless, lookup=True)
    assert "clip" in names(prompt.shown)
    assert [request["max_tokens"] for request in client.requests] == [1000]  # not repeated


@pytest.mark.parametrize(
    ("intent", "targets", "expected", "fact"),
    [
        ("uses", ["clip"], ["clip", "Agent.history_text"], "Used directly by"),
        ("calls", ["Agent.prompt"], ["Agent.prompt", "Agent.history_text"], "Uses directly"),
        ("path", ["main", "clip"], ["main", "Agent.prompt", "clip"], "calls Agent.prompt"),
        ("overview", [], ["Agent"], "A tiny agent."),
    ],
)
def test_each_kind_of_question(queries, intent, targets, expected, fact):
    prompt, *_ = build(reading(intent, queries, *targets), queries)
    assert set(expected) <= set(names(prompt.shown + prompt.outlined))
    assert fact in prompt.text


@pytest.mark.parametrize("budget", [150, 200, 300, 500, 1000, 3000, 20_000])
def test_budget_is_kept_and_code_is_never_cut(queries, budget):
    nodes = [queries.find(name)[0] for name in ("long_one", "clip", "Agent")]
    facts = "\n".join(f"fact {n}" for n in range(100))
    prompt = assemble("system", "question?", facts, nodes[:2], nodes[2:], queries, budget)
    assert estimate_tokens(prompt.text) <= prompt.tokens + 1 <= budget + 1
    for node in prompt.shown:
        body = queries.source(node).split("\n")
        assert all(
            f"{number:4}| {line}" in prompt.text
            for number, line in enumerate(body, node.start_line)
        )
    for node in prompt.outlined:
        assert "outline only, the code is not shown" in prompt.text
        assert node not in prompt.shown
    assert "question?" in prompt.text


def test_target_that_does_not_fit_is_outlined(queries):
    target = queries.find("long_one")
    prompt = assemble("system", "q", "", target, [], queries, 400)
    assert names(prompt.outlined) == ["long_one"]
    assert "Does a lot." in prompt.text and "value_7" not in prompt.text


def test_code_inside_shown_code_is_not_repeated(queries):
    nodes = [queries.find(name)[0] for name in ("Agent", "Agent.prompt")]
    prompt = assemble("system", "q", "", nodes, [], queries, 5000)
    assert names(prompt.shown) == ["Agent"]


def test_question_that_does_not_fit(queries):
    with pytest.raises(PromptTooLarge):
        build(Reading("open", "why? " * 20_000), queries)
    with pytest.raises(PromptTooLarge):
        build(Reading("open", "why?"), queries, context=600)


def test_prompt_budget():
    assert prompt_budget(100_000, 4000, 12_000) == 12_000
    assert prompt_budget(8000, 4000, 12_000) == 3200
    assert prompt_budget(8000, 8192, 12_000) == 3200  # output never takes more than half


@pytest.mark.parametrize(
    ("citation", "problem"),
    [
        ("app.py:10", None),
        ("`app.py:10-11`", None),
        ("(app.py:L10–L11)", None),
        ("./app.py:10", None),
        ("nowhere.py:3", "no such file"),
        ("app.py:9999", "no such lines"),
        ("app.py:11-10", "no such lines"),
        ("app.py:0", "no such lines"),
        ("app.py:100", "not shown"),
        ("app.py:10-100", "not shown"),
    ],
)
def test_citations_are_checked(queries, citation, problem):
    clip = queries.find("clip")
    assert clip[0].start_line == 10
    prompt = assemble("system", "q", "", clip, [], queries, 5000)
    problems = check_citations(f"It cuts text, see {citation}.", prompt, queries)
    assert len(problems) == (problem is not None)
    assert not problem or problem in problems[0]


def test_earlier_turns_give_way_to_code(queries):
    target = queries.find("clip")
    earlier = [("old?", "x" * 3000), ("new?", "It cuts app.py:200.")]
    prompt = assemble("system", "q", "", target, [], queries, 1500, earlier)
    assert "new?" in prompt.text and "old?" not in prompt.text
    assert names(prompt.main) == ["clip"]
    # A line that only an earlier answer mentioned was never shown.
    assert check_citations("See app.py:200.", prompt, queries)


def test_file_that_does_not_fit_brings_its_most_used_code(queries):
    config = Config()
    config = replace(config, understand=replace(config.understand, max_prompt_tokens=2000))
    request = Reading("calls", "How does it work?", (tuple(queries.find("app.py")),))
    prompt = prepare(request, queries, FakeModelClient([]), config, None, 50_000)
    assert names(prompt.outlined)[0] == "app"
    assert {"clip", "Agent.history_text"} <= set(names(prompt.shown))
