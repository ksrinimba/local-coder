import pytest

from local_coder import edits
from local_coder.edits import Edit, EditError
from local_coder.workspace_copy import Change

REPLY = """\
The limit is off by one.

```python
<<<<<<< SEARCH
    return x + 1
=======
    return x
>>>>>>> REPLACE
```

<<<<<<< SEARCH
import os
=======
>>>>>>> REPLACE
"""
FILES = {"a.py": b"import os\ndef f(x):\n    return x + 1\n", "b.py": b"def g(): return 2\n"}


def test_parse_and_make():
    cause, found = edits.parse(REPLY)
    assert cause == "The limit is off by one."
    assert found == [Edit("    return x + 1", "    return x"), Edit("import os", "")]
    assert edits.make(found, FILES) == {"a.py": b"\ndef f(x):\n    return x\n"}


def test_a_reply_without_edits():
    assert edits.parse("I do not know.") == ("I do not know.", [])


def test_line_ends_and_encoding_are_kept():
    source = "# coding: latin-1\r\nx = 'é'\r\ny = 1\r\n".encode("latin-1")
    changed = edits.make([Edit("x = 'é'\ny = 1", "x = 'è'\ny = 2")], {"a.py": source})
    assert changed == {"a.py": "# coding: latin-1\r\nx = 'è'\r\ny = 2\r\n".encode("latin-1")}


@pytest.mark.parametrize(
    ("found", "problem"),
    [
        ([], "no change"),
        ([Edit("return 3", "return 4")], "found nowhere: return 3"),
        ([Edit("def ", "async def ")], "in 2 places"),
        ([Edit("\n", "x")], "does not say what"),
        ([Edit("return 2", "return 2")], "leaves the code as it was"),
        ([Edit("return 2", "return (")], "b.py is not valid Python"),
    ],
)
def test_unusable_edits(found, problem):
    with pytest.raises(EditError, match=problem):
        edits.make(found, FILES)


def test_tests_are_not_changed():
    with pytest.raises(EditError, match="to a test"):
        edits.make([Edit("== 1", "== 2")], {"tests/test_a.py": b"assert x == 1\n"})


def test_diff():
    changes = [Change("a.py", b"x = 1\ny = 2\n", b"x = 1\ny = 3\n"), Change("n.py", None, b"z\n")]
    assert edits.diff(changes).splitlines() == [
        "--- a/a.py", "+++ b/a.py", "@@ -1,2 +1,2 @@", " x = 1", "-y = 2", "+y = 3",
        "--- /dev/null", "+++ b/n.py", "@@ -0,0 +1 @@", "+z",
    ]  # fmt: skip
