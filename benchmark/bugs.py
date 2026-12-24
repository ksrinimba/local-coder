"""Bugs planted in real projects, to measure how well a model fixes failing tests.

Each edit replaces text that occurs exactly once in the file. The kinds are:
- line: one wrong line
- missing: some lines were left out
- spread: two functions are wrong, and the test needs both of them fixed
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Bug:
    name: str
    project: str
    kind: str
    file: str
    edits: tuple[tuple[str, str], ...]


PACKAGES = {  # from PyPI: version and SHA-256 of the source archive
    "cachetools": ("8.0.5", "cc2dbc2ee6c37e275b479eb2d3600582ac084a2018c19d2365be32f039264300"),
    "tabulate": ("0.10.0", "e2cfde8f79420f6deeffdeda9aaec3b6bc5abce947655d17ac662b126e48a60d"),
    "sqlparse": ("0.6.1", "ca722573f848ff2d30e40ea30f53a104b7dea7635ea9285891263eb2c58fb6e7"),
    "boltons": ("26.2.0", "d39cfd15c1a1c3bd4d705c82252fa9edb8e4f5e8cc039f8e39afac7b1b47e92c"),
}
REPOSITORIES = {  # next to this repository: folder, commit, and tests that are too slow to repeat
    "local-coder": ("f58738f", ("test_fixing.py", "test_repair.py", "test_testing.py")),
    "mini-coding-agent": ("717cae4", ()),
}

CACHE = "src/cachetools/__init__.py"
TABLE = "tabulate/__init__.py"
SPLITTER = "sqlparse/engine/statement_splitter.py"
OTHERS = "sqlparse/filters/others.py"
REINDENT = "sqlparse/filters/reindent.py"
LRU = "boltons/cacheutils.py"
ITER = "boltons/iterutils.py"
SETS = "boltons/setutils.py"
AGENT = "mini_coding_agent.py"
SRC = "src/local_coder/"

BUGS = [
    Bug(
        "copy-shares-sizes",
        "cachetools",
        "missing",
        CACHE,
        (
            (
                "        if self.__size is not None:\n            copy.__size = self.__size.copy()\n",
                "",
            ),
        ),
    ),
    Bug(
        "evicts-own-key",
        "cachetools",
        "missing",
        CACHE,
        (
            (
                "                    self.popitem()\n                    if key not in data:\n"
                "                        diffsize = itemsize\n",
                "                    self.popitem()\n",
            ),
        ),
    ),
    Bug(
        "touch-missing-key",
        "cachetools",
        "missing",
        CACHE,
        (
            (
                "        if key in self.__links:  # __missing__ may not store the item\n"
                "            self.__touch(key)\n        return value",
                "        self.__touch(key)\n        return value",
            ),
        ),
    ),
    Bug(
        "empty-link-stays",
        "cachetools",
        "missing",
        CACHE,
        (
            (
                "        del link.keys[key]\n        if not link.keys:\n            link.unlink()\n\n"
                "    def __copy__",
                "        del link.keys[key]\n\n    def __copy__",
            ),
        ),
    ),
    Bug(
        "exponent-digits",
        "tabulate",
        "missing",
        TABLE,
        (('            pos = string.lower().rfind("e") if pos < 0 else pos\n', ""),),
    ),
    Bug(
        "colored-decimals",
        "tabulate",
        "missing",
        TABLE,
        (
            (
                "        if has_invisible:\n"
                "            decimals = [_afterpoint(_strip_ansi(s)) for s in strings]\n"
                "        else:\n            decimals = [_afterpoint(s) for s in strings]\n",
                "        decimals = [_afterpoint(s) for s in strings]\n",
            ),
        ),
    ),
    Bug(
        "thousands-as-float",
        "tabulate",
        "line",
        TABLE,
        (('            and "." not in string\n', '            and "." in string\n'),),
    ),
    Bug(
        "loop-not-remembered",
        "sqlparse",
        "missing",
        SPLITTER,
        (("                self._block_stack.append(self._unconfirmed_start)\n", ""),),
    ),
    Bug(
        "comment-eats-newline",
        "sqlparse",
        "missing",
        OTHERS,
        (
            (
                r"            m = re.search(r'([\r\n]+) *$', token.value)"
                "\n"
                "            if m is not None:\n"
                "                return sql.Token(T.Whitespace.Newline, m.groups()[0])\n"
                "            else:\n                return sql.Token(T.Whitespace, ' ')\n",
                "            return sql.Token(T.Whitespace, ' ')\n",
            ),
        ),
    ),
    Bug(
        "between-and-splits",
        "sqlparse",
        "missing",
        REINDENT,
        (
            (
                "        if token and token.normalized == 'BETWEEN':\n"
                "            tidx, token = self._next_token(tlist, tidx)\n\n"
                "            if token and token.normalized == 'AND':\n"
                "                tidx, token = self._next_token(tlist, tidx)\n\n",
                "",
            ),
        ),
    ),
    Bug(
        "indent-ignores-width",
        "sqlparse",
        "line",
        REINDENT,
        (("return self.offset + self.indent * self.width", "return self.offset + self.indent"),),
    ),
    Bug(
        "broken-back-link",
        "boltons",
        "missing",
        LRU,
        (("        newest[PREV] = second_newest\n", ""),),
    ),
    Bug(
        "evicted-value-stays",
        "boltons",
        "missing",
        LRU,
        (
            (
                "                    evicted = self._set_key_and_evict_last_in_ll(key, value)\n"
                "                    super().__delitem__(evicted)\n",
                "                    self._set_key_and_evict_last_in_ll(key, value)\n",
            ),
        ),
    ),
    Bug(
        "aligned-range-too-long",
        "boltons",
        "missing",
        ITER,
        (
            (
                "            if input_offset + initial_chunk_len >= input_stop:\n                return\n",
                "",
            ),
        ),
    ),
    Bug(
        "indexes-after-removal",
        "boltons",
        "spread",
        SETS,
        (
            ("            if real_index < d_start:\n", "            if index < d_start:\n"),
            (
                "            apparent_index -= d_stop - d_start\n",
                "            apparent_index -= d_stop - d_start - 1\n",
            ),
        ),
    ),
    Bug(
        "wrong-line-ends",
        "local-coder",
        "missing",
        SRC + "edits.py",
        (
            (
                '        ends = "\\r\\n" if "\\r\\n" in text else "\\n"\n'
                '        search, replace = (item.replace("\\n", ends) for item in (edit.search, edit.replace))\n'
                "        found += [(path, search, replace)] * text.count(search)\n",
                "        found += [(path, edit.search, edit.replace)] * text.count(edit.search)\n",
            ),
        ),
    ),
    Bug(
        "src-folder-in-names",
        "local-coder",
        "missing",
        SRC + "graph/modules.py",
        (
            (
                '        if "src" in above:  # also covers packages inside a folder without an __init__.py\n'
                '            start = len(above) - above[::-1].index("src")\n'
                "        elif start == len(folders):",
                "        if start == len(folders):",
            ),
        ),
    ),
    Bug(
        "attempts",
        "mini-coding-agent",
        "line",
        AGENT,
        (
            (
                "max_attempts = max(self.max_steps * 3, self.max_steps + 4)",
                "max_attempts = min(self.max_steps, 1)",
            ),
        ),
    ),
    Bug(
        "transaction-as-block",
        "sqlparse",
        "missing",
        SPLITTER,
        (
            (
                "            self._seen_begin = False\n"
                "            if self._block_stack and self._block_stack[-1] == 'BEGIN':\n"
                "                self._block_stack.pop()\n                return -1\n            return 0\n",
                "            return 0\n",
            ),
        ),
    ),
    Bug(
        "sizes-and-links",
        "cachetools",
        "spread",
        CACHE,
        (
            (
                "                    self.popitem()\n                    if key not in data:\n"
                "                        diffsize = itemsize\n",
                "                    self.popitem()\n",
            ),
            (
                "        del link.keys[key]\n        if not link.keys:\n            link.unlink()\n\n"
                "    def __copy__",
                "        del link.keys[key]\n\n    def __copy__",
            ),
        ),
    ),
    Bug(
        "mode-and-folders",
        "local-coder",
        "spread",
        SRC + "workspace_copy.py",
        (
            (
                "    for name in reversed(saved.new_folders):\n",
                "    for name in saved.new_folders:\n",
            ),
            ("        mode = target.stat().st_mode & 0o7777\n", "        mode = 0o644\n"),
        ),
    ),
    Bug(
        "attempts-and-tags",
        "mini-coding-agent",
        "spread",
        AGENT,
        (
            (
                "max_attempts = max(self.max_steps * 3, self.max_steps + 4)",
                "max_attempts = min(self.max_steps, 1)",
            ),
            (
                "        start += len(start_tag)\n        end = text.find(end_tag, start)\n        if end == -1:\n            return text[start:].strip()\n",
                "        end = text.find(end_tag, start)\n        if end == -1:\n            return text[start:].strip()\n",
            ),
        ),
    ),
]
