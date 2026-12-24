"""Fit instructions, facts and source code into the model's context."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from local_coder.graph.queries import CodeQueries
from local_coder.graph.store import Node

MARGIN = 0.1  # of the context, because token counts are estimates
MAX_SHARE = 1 / 3  # of the prompt for one piece of code, when there are several
EARLIER_SHARE = 1 / 4  # of the prompt for earlier questions and answers


class PromptTooLarge(Exception):
    """The instructions and question alone do not fit."""


def estimate_tokens(text: str) -> int:
    """A deliberately high estimate. Code averages nearly 4 bytes for each token."""
    return len(text.encode("utf-8", "replace")) // 3 + 1


def output_limit(context_tokens: int, configured: int) -> int:
    """How many tokens an answer may have, leaving at least some room for the prompt."""
    return min(configured, context_tokens // 2)


def prompt_budget(context_tokens: int, output_tokens: int, most: int) -> int:
    """How many tokens a prompt may have."""
    output = output_limit(context_tokens, output_tokens)
    return min(most, int(context_tokens * (1 - MARGIN)) - output)


@dataclass
class Prompt:
    messages: list[dict[str, str]]
    tokens: int  # estimated
    shown: list[Node] = field(default_factory=list)  # with full source
    outlined: list[Node] = field(default_factory=list)  # without the body
    main: list[Node] = field(default_factory=list)  # what the question is mostly about
    evidence: str = ""  # the facts and code, without earlier answers

    @property
    def text(self) -> str:
        return "\n".join(message["content"] for message in self.messages)


def _header(node: Node) -> str:
    return f"### {node.file}:{node.start_line}-{node.end_line} {node.kind} {node.qualified_name}"


def full_source(node: Node, queries: CodeQueries) -> str:
    lines = queries.source(node).split("\n")
    numbered = (f"{number:4}| {line}" for number, line in enumerate(lines, node.start_line))
    return "\n".join([_header(node), *numbered])


def outline(node: Node, queries: CodeQueries) -> str:
    """Signature, docstring and contents, saying that the rest was left out."""
    lines = [f"{_header(node)} (outline only, the code is not shown)"]
    if node.signature:
        lines.append(f"{node.start_line:4}| {node.signature}")
    if node.docstring:
        lines.append(f"      {node.docstring.partition(chr(10) * 2)[0]}")
    for child in queries.contents(node):
        lines.append(f"{child.start_line:4}|     {child.signature or child.name}")
    return "\n".join(lines)


def _contains(outer: Node, inner: Node) -> bool:
    return (
        outer.file == inner.file
        and outer.start_line <= inner.start_line
        and inner.end_line <= outer.end_line
    )


def assemble(
    system: str,
    question: str,
    facts: str,
    primary: Sequence[Node],
    related: Iterable[Node],
    queries: CodeQueries,
    budget: int,
    earlier: Sequence[tuple[str, str]] = (),
) -> Prompt:
    """Build a prompt within the budget.

    When space is short, the main code goes first, then the facts, the latest of the earlier
    questions and answers, and last the related code. Code is included as a whole or as an outline
    that says so, and is never cut in the middle.
    """
    template = "{evidence}{earlier}# Question\n{question}"
    used = estimate_tokens(system) + estimate_tokens(template + question) + 60  # headings
    if used > budget:
        raise PromptTooLarge(
            f"The question and instructions need about {used:,} tokens, but there is room for "
            f"{max(budget, 0):,}. Load the model in LM Studio with a larger context."
        )

    shown: list[Node] = []
    outlined: list[Node] = []
    room = budget - used

    def include(node: Node, alone: bool) -> str | None:
        nonlocal room
        if node.file is None or any(_contains(other, node) for other in shown):
            return None
        text = full_source(node, queries)
        cost = estimate_tokens(text) + 1
        if cost <= room and (alone or cost <= budget * MAX_SHARE):
            shown.append(node)
        elif node in outlined:
            return None
        else:
            text = outline(node, queries)
            cost = estimate_tokens(text) + 1
            if cost > room:
                return None
            outlined.append(node)
        room -= cost
        return text

    main = [text for node in primary if (text := include(node, len(primary) == 1))]
    kept = []
    for line in facts.splitlines():
        cost = estimate_tokens(line) + 1
        if cost > room:
            kept.append("(more facts were left out)")
            break
        room -= cost
        kept.append(line)
    turns: list[str] = []
    allowed = min(room, int(budget * EARLIER_SHARE))
    for asked, answer in reversed(earlier):
        text = f"Question: {asked}\nAnswer: {answer}"
        cost = estimate_tokens(text) + 1
        if cost > allowed:
            break
        allowed -= cost
        room -= cost
        turns.insert(0, text)
    extra = [text for node in related if (text := include(node, False))]

    def section(title: str, parts: list[str], gap: str) -> str:
        return f"# {title}\n{gap.join(parts)}\n\n" if parts else ""

    evidence = (
        section("Facts from the code graph", kept, "\n")
        + section("Main code", main, "\n\n")
        + section("Related code", extra, "\n\n")
    )
    user = template.format(
        evidence=evidence,
        earlier=section("Earlier in this conversation", turns, "\n\n"),
        question=question,
    )
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    tokens = estimate_tokens(system) + estimate_tokens(user)
    included = [node for node in primary if node in shown or node in outlined]
    return Prompt(messages, tokens, shown, outlined, included, evidence)


# Checking answers

_CITATION = re.compile(r"([\w./\\-]*\w\.pyi?):L?(\d+)(?:\s?[-–]\s?L?(\d+))?")


def _citations(text: str) -> list[tuple[str, str, int, int]]:
    """Return (as written, file, first line, last line)."""
    return [
        (match[0], match[1].removeprefix("./"), int(match[2]), int(match[3] or match[2]))
        for match in _CITATION.finditer(text)
    ]


def check_citations(answer: str, prompt: Prompt, queries: CodeQueries) -> list[str]:
    """Describe citations of files or lines that do not exist or that the model never saw."""
    seen: dict[str, set[int]] = {}
    for _, file, first, last in _citations(prompt.evidence):
        seen.setdefault(file, set()).update(range(first, min(last, first + 100_000) + 1))
    problems = {}
    for written, file, first, last in _citations(answer):
        paths = [path for path in queries.line_counts if f"/{path}".endswith(f"/{file}")]
        if file in paths:
            paths = [file]
        if not paths:
            problems[written] = "no such file in the project"
        elif first < 1 or last < first or all(last > queries.line_counts[p] for p in paths):
            problems[written] = "no such lines in that file"
        elif not any({first, last} <= seen.get(path, set()) for path in paths):
            problems[written] = "the model was not shown these lines"
    return [f"{written}: {problem}" for written, problem in problems.items()]
