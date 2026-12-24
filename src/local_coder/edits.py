"""Read the changes that a model proposes, check them, and work out the new files."""

import ast
import difflib
import io
import re
import tokenize
import warnings
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from local_coder.graph.derived import in_test_file
from local_coder.workspace_copy import Change

_BLOCK = re.compile(
    r"^<{5,} ?SEARCH[^\n]*\n(?P<search>.*?)^={5,}[ \t]*\n(?P<replace>.*?)^>{5,} ?REPLACE",
    re.MULTILINE | re.DOTALL,
)
_FENCE = re.compile(r"\n?```\w*\s*$")


class EditError(Exception):
    """A proposed change cannot be made."""


@dataclass(frozen=True)
class Edit:
    search: str
    replace: str


def parse(reply: str) -> tuple[str, list[Edit]]:
    """Return the explanation before the first edit, and the edits."""
    blocks = list(_BLOCK.finditer(reply))
    text = reply[: blocks[0].start()] if blocks else reply
    edits = [
        Edit(item["search"].removesuffix("\n"), item["replace"].removesuffix("\n"))
        for item in blocks
    ]
    return _FENCE.sub("", text).strip(), edits


def make(edits: Sequence[Edit], files: Mapping[str, bytes]) -> dict[str, bytes]:
    """Apply the edits to these files, and return the ones that change.

    The model does not say which file an edit is for, so its search text must be in exactly one
    place in all of them.
    """
    if not edits:
        raise EditError("The model proposed no change.")
    texts, encodings = {}, {}
    for path, content in files.items():
        try:
            encodings[path], _ = tokenize.detect_encoding(io.BytesIO(content).readline)
            texts[path] = content.decode(encodings[path])
        except (SyntaxError, UnicodeDecodeError):
            continue  # not Python that anything could have run
    before = dict(texts)
    for edit in edits:
        path, search, replace = _find(edit, texts)
        texts[path] = texts[path].replace(search, replace)
    changed = {path: text for path, text in texts.items() if text != before[path]}
    if not changed:
        raise EditError("The proposed change leaves the code as it was.")
    result = {}
    for path, text in changed.items():
        if in_test_file(path):
            raise EditError(f"The proposed change is to a test, not to the code: {path}")
        try:
            content = text.encode(encodings[path])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ast.parse(content)
        except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
            raise EditError(f"With the proposed change, {path} is not valid Python: {exc}") from exc
        result[path] = content
    return result


def _find(edit: Edit, texts: Mapping[str, str]) -> tuple[str, str, str]:
    """Return the file, and the texts with the line ends of that file."""
    if not edit.search.strip():
        raise EditError("The proposed change does not say what to replace.")
    found = []
    for path, text in texts.items():
        ends = "\r\n" if "\r\n" in text else "\n"
        search, replace = (item.replace("\n", ends) for item in (edit.search, edit.replace))
        found += [(path, search, replace)] * text.count(search)
    if len(found) != 1:
        places = f"in {len(found)} places" if found else "nowhere"
        first = edit.search.strip().splitlines()[0]
        raise EditError(f"The code to replace was found {places}: {first}")
    return found[0]


def diff(changes: Iterable[Change]) -> str:
    """The changes in the format of `git diff`, for people to read."""
    parts = []
    for change in changes:
        old, new = (
            (content or b"").decode("utf-8", "replace").splitlines()
            for content in (change.before, change.after)
        )
        source = "/dev/null" if change.before is None else f"a/{change.path}"
        parts += difflib.unified_diff(old, new, source, f"b/{change.path}", lineterm="")
    return "\n".join(parts)
