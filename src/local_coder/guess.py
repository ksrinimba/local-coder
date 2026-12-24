"""Suggest questions about the code that a text mentions, whatever its wording.

The code graph can answer these at once, while the model takes a while. Everyday words are often
names of code too, such as "read" or "path", so those only count where a name would be expected.
"""

import difflib
import re
from collections.abc import Iterator

from local_coder.graph.queries import CodeQueries
from local_coder.graph.store import Node
from local_coder.intent import Intent, Reading, asks_about_tests, looks_like_code

Target = tuple[Node, ...]
MOST = 5  # suggestions to show
CLOSE = 0.86  # how similar a misspelt name must be

_KIND = r"(?:function|method|class|module|file|constant|attribute|field|setting)s?"
# After these, an everyday word is probably a name: "what does read return?".
_BEFORE_NAME = re.compile(
    rf"\b(?:calls?|called|calling|callers of|uses?|using|users of|show|about|does|do|did|of"
    rf"|chang(?:e|ing)|renam(?:e|ing)|delet(?:e|ing)|remov(?:e|ing)|touch"
    rf"|edit|modify|update|rewrite|refactor|move|fix|explain|{_KIND}) $",
    re.IGNORECASE,
)
_KIND_AFTER = re.compile(
    r" (?:function|method|class|module|file|constant|attribute|field|setting)\b", re.IGNORECASE
)
# Words about code. They are names only if marked as code: `callers` or callers().
_ABOUT_CODE = re.compile(
    rf"{_KIND}|callers?|callees|calls?|uses?|users?|tests?|codes?|names?|this|that|it|them|these",
    re.IGNORECASE,
)
_LINK = re.compile(r"\b(?:and|or|to|from|than|with|by) $", re.IGNORECASE)

_PRONOUN = re.compile(
    rf"\b(?:(?P<owner>its|their)|(?P<thing>(?:this|that|the same) {_KIND}(?:'s)?)"
    r"|it|this|that|them)\b"
    r"(?!')",  # not "it's" or "that's"
    re.IGNORECASE,
)

_CUES: dict[Intent, str] = {
    "methods": r"\bmethods\b",
    "calls": r"\b(?:does|do) (?:NAME|it)\b.*\b(?:call|use|need|depend|rely|import|run|invoke)"
    r"|\bNAME (?:calls|uses|needs)|\b(?:by|inside) NAME\b|\b(?:dependencies|callees)\b",
    "show": r"\b(?:show|see|display|print|view|look at)(?: me| us)? (?:the )?NAME\b"
    r"|\b(?:source|definition|body|implementation)\b|\bcode (?:of|for|in) |NAME(?:'s)? code\b"
    r"|\bwhat does NAME\b",
    "uses": r"\b(?:who|anyone|anything|callers?|call(?:s|ed|ing)?|us(?:es?|ed|ers?|ages?|ing)"
    r"|break|chang\w*|renam\w*|remov\w*|delet\w*|affect\w*|impact|tests?|cover\w*)\b",
}


def about(text: str, queries: CodeQueries) -> Target | None:
    """The code that text is about, if it names exactly one thing."""
    _, found = _find_code(text, queries)
    return found[0][0] if len(found) == 1 and len(found[0]) == 1 else None


def replace_pronoun(text: str, topic: Target, queries: CodeQueries) -> str | None:
    """Put the name of the topic in place of "it" or "this class". None if that is not clear."""
    match = _PRONOUN.search(text)
    masked, _ = _find_code(text, queries)
    # In "who calls build and what does it call?", "it" is build and not the topic.
    if not match or "NAME" in _PRONOUN.split(masked, maxsplit=1)[0]:
        return None
    name = queries.full_name(topic[0])
    owner = match["owner"] or (match["thing"] or "").endswith("'s")
    return f"{text[: match.start()]}{name}{chr(39) + 's' if owner else ''}{text[match.end() :]}"


def asks_about_code(text: str, queries: CodeQueries) -> bool:
    """Whether the wording around a name is one that the graph can answer."""
    masked, _ = _find_code(text, queries)
    return any(re.search(pattern, masked, re.IGNORECASE) for pattern in _CUES.values())


def suggest(text: str, queries: CodeQueries) -> list[Reading]:
    """Questions about the code that text names, likeliest first. Empty if it names none."""
    masked, found = _find_code(text, queries)
    text = text.strip()
    if not found:
        return []
    first = found[0]
    if len(first) > 1:  # one name for several things: ask which one is meant
        intent = _ranked(masked, first[0], queries)[0]
        return [Reading(intent, text, (target,)) for target in first[:MOST]]
    readings = [Reading(kind, text, (first[0],)) for kind in _ranked(masked, first[0], queries)]
    if len(found) > 1 and len(found[1]) == 1:
        second = found[1][0]
        paths = [
            Reading("path", text, (first[0], second)),
            Reading("path", text, (second, first[0])),
        ]
        others = [Reading(kind, text, (second,)) for kind in _ranked(masked, second, queries)[:1]]
        readings = [*paths, readings[0], *others, *readings[1:]]
    return readings[:MOST]


def _ranked(masked: str, target: Target, queries: CodeQueries) -> list[Intent]:
    kinds: list[Intent] = ["uses", "show", "calls"]
    if target[0].kind in ("constant", "attribute"):
        kinds.remove("calls")
    if target[0].kind == "class" and queries.methods(target):
        kinds.insert(1, "methods")
    cued = [
        kind
        for kind, pattern in _CUES.items()
        if kind in kinds and re.search(pattern, masked, re.IGNORECASE)
    ]
    return list(dict.fromkeys([*cued, *kinds]))


def _find_code(text: str, queries: CodeQueries) -> tuple[str, list[list[Target]]]:
    """Return text with names replaced by NAME, and what each of them can refer to."""
    found: list[list[Target]] = []
    tests = asks_about_tests(text)
    masked, position = "", 0
    for match in re.finditer(r"[\w`'\"./:()]+", text):
        typed = match[0].strip(".,:'\"`")
        name = re.sub(r"'s$", "", typed).removesuffix("()")
        if targets := list(_targets(name, typed, text, match, bool(found), tests, queries)):
            if targets not in found:
                found.append(targets)
            masked += text[position : match.start()] + "NAME"
            position = match.start() + len(match[0].rstrip(".,:'\"`"))
    return masked + text[position:], found


def _targets(
    name: str,
    typed: str,
    text: str,
    match: re.Match[str],
    another: bool,
    tests: bool,
    queries: CodeQueries,
) -> Iterator[Target]:
    if len(name) < 2 or not re.search(r"\w", name):
        return
    before = re.sub(r"\s+", " ", text[: match.start()])
    after = re.sub(r"\s+", " ", text[match.end() :])
    alone = not re.search(r"\w", before + after)
    named = looks_like_code(typed) or "`" in match[0]
    expected = alone or bool(
        _KIND_AFTER.match(after)
        or _BEFORE_NAME.search(before)
        or (another and _LINK.search(before))
    )
    if not named and not alone and _ABOUT_CODE.fullmatch(name):
        return
    capital = name[0].isupper() and name in queries.names
    if not (named or expected or capital):
        return
    groups = queries.matches(name)
    if not groups and (named or expected) and len(name) >= 5:
        groups = _misspelt(name, queries)
    for group in groups:
        if tests or not queries.is_test(group[0]):
            yield tuple(group)


def _misspelt(name: str, queries: CodeQueries) -> list[list[Node]]:
    lower = {known.lower(): known for known in queries.names}
    for close in difflib.get_close_matches(name.lower(), lower, n=1, cutoff=CLOSE):
        # "questions" is the plural of a word, not a misspelt "question".
        if not re.fullmatch(
            rf"{re.escape(close)}(?:s|es|d|ed|ing)|{re.escape(name)}\w{{1,3}}", name
        ):
            return queries.matches(lower[close])
    return []
