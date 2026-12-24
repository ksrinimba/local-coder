"""Compare texts by meaning, using a small embedding model in LM Studio.

Used to suggest how a question may be read when no rule in intent.py fits, and to rank code for a
search. Nothing here decides alone: suggestions are always shown to the user.
"""

import hashlib
import math
import re
from array import array
from collections.abc import Callable, Sequence
from operator import mul

from local_coder.graph.queries import AmbiguousName, CodeQueries, Match, NameNotFound
from local_coder.graph.store import CodeGraph, Node
from local_coder.intent import Reading, looks_like_code
from local_coder.model import BaseModelClient, ModelError

BATCH = 64
MAX_CODE_CHARACTERS = 1500  # the start of a function says most; the model reads 2,048 tokens
Vector = array
Progress = Callable[[str, int, int, str], None]

# Typical wordings of each kind of question. NAME stands for a name in the project.
# "path back" names the end of the path first.
EXAMPLES = {
    "uses": (
        "who calls NAME?",
        "what uses NAME?",
        "where is NAME used?",
        "what might break if I change NAME?",
        "is it safe to delete NAME?",
        "which tests cover NAME?",
        "is NAME still needed by anything?",
        "what depends on NAME?",
        "what else would I have to update if I rename NAME?",
        "list all callers of NAME",
        "who would be affected by a change to NAME?",
        "is NAME unused?",
    ),
    "calls": (
        "what does NAME call?",
        "what does NAME use internally?",
        "which functions are called by NAME?",
        "what are the dependencies of NAME?",
        "what does NAME rely on?",
        "what other code does NAME need?",
        "list the calls made inside NAME",
        "what gets run when NAME is called?",
    ),
    "path": (
        "how does NAME reach NAME?",
        "how do we get from NAME to NAME?",
        "does NAME ever call NAME?",
        "call path from NAME to NAME",
        "what is the chain of calls between NAME and NAME?",
        "how does NAME end up in NAME?",
    ),
    "path back": (
        "is NAME reachable from NAME?",
        "how is NAME called from NAME?",
        "does NAME get called by NAME?",
    ),
    "overview": (
        "give me an overview of this project",
        "how is the code structured?",
        "what are the entry points?",
        "which libraries does it use?",
        "what are the main modules?",
        "where should I start reading?",
        "what is in this repository?",
        "are there import cycles?",
        "how do I run this?",
    ),
    "search": (
        "where are errors handled?",
        "find the code that sends emails",
        "which function parses the config file?",
        "where do we check passwords?",
        "show me the code for retries",
        "in which file is the database set up?",
        "is there anything that deals with dates?",
        "where is NAME defined?",
        "look for code that validates input",
    ),
    "model": (
        "why does NAME exist?",
        "what does NAME do?",
        "how does NAME work?",
        "explain NAME to me",
        "is there a bug in NAME?",
        "how can I make NAME faster?",
        "what is the difference between NAME and NAME?",
        "what does NAME return?",
        "what arguments does NAME take?",
        "should I use NAME or NAME?",
        "write a test for NAME",
        "what would be a better name for NAME?",
        "where should I add a new feature?",
        "what happens when NAME gets bad input?",
        "is NAME thread safe?",
        "who calls NAME and why?",
        "is this code any good?",
        "what is NAME for?",
        "when would you use NAME instead of NAME?",
        "fix the error in NAME",
        "how do I use NAME?",
        "tell me a joke",
        "does NAME handle empty values?",
        "how does it decide what to do next?",
    ),
}
# After these, an everyday word is a verb or an adjective, not a name of code.
_NOT_A_NAME = re.compile(
    r"\b(?:be|being|been|to|not|cannot|can|could|will|would|it|i|we|you|they|gets?|got) $",
    re.IGNORECASE,
)
NAMES_NEEDED = {"uses": 1, "calls": 1, "path": 2, "path back": 2, "overview": 0}


def _similarity(first: Vector, second: Vector) -> float:
    return sum(map(mul, first, second))


class Embedder:
    """Turns texts into vectors, keeping those of code and examples in the graph database."""

    def __init__(
        self,
        client: BaseModelClient,
        model: str,
        graph: CodeGraph,
        progress: Progress = lambda stage, done, total, unit: None,
    ):
        self._client = client
        self._model = model
        self._graph = graph
        self._progress = progress

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        vectors = []
        for values in self._client.embed(self._model, texts):
            length = math.sqrt(sum(value * value for value in values)) or 1.0
            vectors.append(array("f", (value / length for value in values)))
        return vectors

    def embed_group(self, group: str, texts: Sequence[str]) -> list[Vector]:
        """Embed texts that rarely change, reusing stored vectors and dropping outdated ones."""
        keys = [hashlib.sha256(f"{self._model}\0{text}".encode()).hexdigest() for text in texts]
        stored = self._graph.vectors(group)
        missing = {key: text for key, text in zip(keys, texts, strict=True) if key not in stored}
        todo = list(missing)
        for start in range(0, len(todo), BATCH):
            batch = todo[start : start + BATCH]
            found = dict(zip(batch, self.embed([missing[key] for key in batch]), strict=True))
            self._graph.add_vectors(group, {key: vector.tobytes() for key, vector in found.items()})
            stored |= {key: vector.tobytes() for key, vector in found.items()}
            self._progress("Embedding", start + len(batch), len(todo), group)
        self._graph.remove_vectors(group, stored.keys() - set(keys))
        return [array("f", stored[key]) for key in keys]


# Reading questions


def suggest(text: str, queries: CodeQueries, embedder: Embedder) -> list[Reading]:
    """Up to two ways to read a question, likeliest first. Empty if it seems to need a model."""
    masked, targets = _mask_names(text, queries)
    examples = [(kind, example) for kind, items in EXAMPLES.items() for example in items]
    vectors = embedder.embed_group(
        "examples", [f"classification: {example}" for _, example in examples]
    )
    question = embedder.embed([f"classification: {masked}"])[0]
    scores: dict[str, float] = {}
    for (kind, _), vector in zip(examples, vectors, strict=True):
        if NAMES_NEEDED.get(kind, len(targets)) == len(targets):
            scores[kind] = max(scores.get(kind, -1.0), _similarity(question, vector))
    ranked = sorted(scores, key=lambda kind: -scores[kind])
    if ranked[0] == "model":
        return []
    readings = []
    for kind in ranked:
        if kind == "path back":
            readings.append(Reading("path", text.strip(), targets[::-1]))
        elif kind != "model":
            used = targets if kind in ("uses", "calls", "path") else ()
            readings.append(Reading(kind, text.strip(), used))
    return readings[:2]


def _mask_names(text: str, queries: CodeQueries) -> tuple[str, tuple[tuple[Node, ...], ...]]:
    """Replace names of code by NAME, so that only the wording is compared."""
    targets: list[tuple[Node, ...]] = []

    def replace(match: re.Match[str]) -> str:
        typed = match[0].rstrip(".,:'\"`")
        name = typed.strip("`'\"").removesuffix("()")
        plain = not looks_like_code(typed)
        if plain and name not in queries.names:
            return match[0]
        if plain and re.search(r"\b(?:the|an?|my|any) $", text[: match.start()], re.IGNORECASE):
            after = text[match.end() :]
            if not re.match(r" (?:function|method|class|module)\b", after, re.IGNORECASE):
                return match[0]  # "the path"
        if plain and _NOT_A_NAME.search(text[: match.start()]):
            return match[0]  # "being read"
        try:
            found = tuple(queries.find(name))
        except AmbiguousName:
            if not plain:
                raise
            return match[0]
        except NameNotFound:
            return match[0]
        if found not in targets:
            targets.append(found)
        return "NAME" + match[0][len(typed) :]

    return re.sub(r"[\w`'\"./:()]+", replace, text), tuple(targets)


def names_in(text: str, queries: CodeQueries) -> tuple[tuple[Node, ...], ...]:
    """The code that a question mentions by name."""
    return _mask_names(text, queries)[1]


# Searching code


def search(
    text: str,
    queries: CodeQueries,
    embedder: Embedder,
    limit: int = 10,
    *,
    with_tests: bool = False,
) -> list[Match]:
    """Rank code by how close its meaning is to the text. Code named in the text comes first."""
    groups: dict[str, list[Node]] = {"code": [], "tests": []}
    for node in queries.nodes.values():
        if node.kind in ("function", "method", "class", "constant"):
            groups["tests" if queries.is_test(node) else "code"].append(node)
    if not with_tests:
        del groups["tests"]

    question = embedder.embed([f"search_query: {text}"])[0]
    matches = []
    for group, nodes in groups.items():
        contents = [
            f"search_document: {queries.full_name(node)}\n"
            f"{queries.source(node)[:MAX_CODE_CHARACTERS]}"
            for node in nodes
        ]
        vectors = embedder.embed_group(group, contents)
        matches += [
            Match(node, _similarity(question, vector))
            for node, vector in zip(nodes, vectors, strict=True)
        ]
    mentioned = set(re.findall(r"\w+", text))
    named = {name for name in mentioned if looks_like_code(name) or len(mentioned) == 1}
    matches.sort(key=lambda match: (match.node.name not in named, -match.score, match.node.id))
    return matches[:limit]


def search_or_words(
    text: str, queries: CodeQueries, embedder: Embedder | None, limit: int, with_tests: bool
) -> tuple[list[Node], ModelError | None]:
    """Search by meaning, or by words if that is off or not possible, and say why it was not."""
    problem = None
    if embedder:
        try:
            matches = search(text, queries, embedder, limit, with_tests=with_tests)
            return [match.node for match in matches], None
        except ModelError as exc:
            problem = exc
    matches = queries.search(text, limit, with_tests=with_tests)
    return [match.node for match in matches], problem
