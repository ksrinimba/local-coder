import textwrap

import pytest


@pytest.fixture
def make_project(tmp_path):
    """Write files given as {path: source} and return the project folder."""

    def make(files):
        root = tmp_path / "project"
        root.mkdir(exist_ok=True)
        for name, source in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(source).lstrip("\n"), encoding="utf-8")
        return root

    return make
