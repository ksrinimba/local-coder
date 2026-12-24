import io

import pytest
from rich.console import Console

from local_coder.console import MarkdownPrinter

TEXT = "One `a.py:1`.\n\n1. first\n\n2. second\n\n```python\nx = 1\n\n\ny = 2\n```\n\nEnd"


@pytest.mark.parametrize("size", [1, 7, 1000])
def test_markdown_is_shown_by_paragraph(size):
    printer = MarkdownPrinter()
    printer._console = Console(file=io.StringIO(), width=60)
    shown = []
    printer._show = lambda text: shown.append(text.strip())
    for start in range(0, len(TEXT), size):
        printer.feed(TEXT[start : start + size])
    printer.close()
    assert [text for text in shown if text] == [
        "One `a.py:1`.",
        "1. first",
        "2. second",
        "```python\nx = 1\n\n\ny = 2\n```",
        "End",
    ]


def test_markdown_formatting():
    printer = MarkdownPrinter()
    output = io.StringIO()
    printer._console = Console(file=output, width=60)
    printer.feed("2. **bold** `a.py:1` [text](http://example.com)\n")
    printer.close()
    assert "2 bold a.py:1" in " ".join(output.getvalue().split())
    assert "http://example.com" in output.getvalue()  # links are never hidden


def test_plain_output_is_unchanged(capsys):
    printer = MarkdownPrinter()
    printer.feed(TEXT)
    printer.close()
    assert capsys.readouterr().out == TEXT + "\n"
