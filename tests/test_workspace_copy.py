import os
import subprocess

import pytest

from local_coder import workspace_copy
from local_coder.project import Project
from local_coder.workspace_copy import (
    Change,
    ChangeError,
    ProjectCopy,
    apply,
    saved_changes,
    undo,
)

FILES = {"app.py": "x = 1\n", "pkg/util.py": "y = 2\n", "data/table.csv": "a,b\n"}


@pytest.fixture
def root(make_project):
    root = make_project(FILES)
    (root / "app.py").write_bytes(b"x = 1\r\n# caf\xe9\n")  # not UTF-8, mixed line ends
    (root / "app.py").chmod(0o750)
    return root


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "home" / "changes"


def snapshot(root):
    """Everything in the folder: names, contents, permissions and links."""
    return {
        path.relative_to(root).as_posix(): (
            path.lstat().st_mode,
            os.readlink(path) if path.is_symlink() else path.is_file() and path.read_bytes(),
        )
        for path in root.rglob("*")
    }


def git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def copied(root):
    with ProjectCopy(Project(root)) as copy:
        return {name for name in snapshot(copy.root) if not (copy.root / name).is_dir()}


def test_apply_and_undo(root, folder):
    project, start = Project(root), snapshot(root)
    with ProjectCopy(project) as copy:
        assert snapshot(copy.root) == start
        copy.write("app.py", b"x = 3\n")
        copy.write("new/deep/file.py", b"z = 1\n")
        copy.write("pkg/util.py", b"y = 2\n")  # no difference
        (copy.root / "data/table.csv").write_text("written by a test")
        (copy.root / "left_over.txt").write_text("written by a test")
        changes = copy.changes
        assert (copy.root / "app.py").read_bytes() == b"x = 3\n"
        assert snapshot(root) == start
    assert not copy.root.exists()
    assert [change.path for change in changes] == ["app.py", "new/deep/file.py"]

    saved = apply(project, changes, folder)
    after = snapshot(root)
    assert after["app.py"] == (start["app.py"][0], b"x = 3\n")
    assert after.keys() - start.keys() == {"new", "new/deep", "new/deep/file.py"}
    assert after["new/deep/file.py"][0] & 0o777 == start["pkg/util.py"][0] & 0o777
    assert (saved.folder / "before/app.py").read_bytes() == start["app.py"][1]
    assert folder.stat().st_mode & 0o077 == saved.folder.stat().st_mode & 0o077 == 0

    [found] = saved_changes(folder, project)  # as after a restart
    assert found == saved
    undo(found)
    assert snapshot(root) == start
    with pytest.raises(ChangeError, match="already undone"):
        undo(found)


def test_copy_follows_git(root):
    (root / ".gitignore").write_text("*.log\n")
    git(root, "init")
    git(root, "add", "app.py", "pkg")
    (root / "pkg/util.py").unlink()
    (root / "debug.log").write_text("ignored")
    assert copied(root) == {".gitignore", "app.py", "data/table.csv"}


def test_copy_without_git_skips_environments_and_caches(root):
    for name in (".venv/a.py", "env/pyvenv.cfg", "env/b.py", "pkg/__pycache__/c.pyc", ".git/d"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("")
    (root / ".hidden").write_text("")
    assert copied(root) == {*FILES, ".hidden"}


def test_links_never_lead_from_the_copy_to_the_project(root, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "inside").symlink_to(root / "pkg")  # absolute
    (root / "pkg/relative.py").symlink_to("../app.py")
    (root / "out").symlink_to("../outside")
    with ProjectCopy(Project(root)) as copy:
        assert (copy.root / "inside").resolve() == copy.root / "pkg"
        assert (copy.root / "pkg/relative.py").resolve() == copy.root / "app.py"
        assert (copy.root / "out").resolve() == outside.resolve()
        for path in ("inside/util.py", "pkg/relative.py", "out/new.py"):
            with pytest.raises(ChangeError, match="link"):
                copy.write(path, b"")
    assert not list(outside.iterdir())


@pytest.mark.parametrize(
    "path", ["", ".", "../a.py", "pkg/../../a.py", "/tmp/a.py", ".git/config", ".GIT/config", "a\0"]
)
def test_unsafe_paths(root, folder, path):
    with ProjectCopy(Project(root)) as copy, pytest.raises(ChangeError):
        copy.write(path, b"")
    with pytest.raises(ChangeError):
        apply(Project(root), [Change(path, None, b"")], folder)


def test_an_ignored_file_is_not_overwritten(root):
    git(root, "init")
    (root / ".gitignore").write_text("secret.py")
    (root / "secret.py").write_text("")
    with ProjectCopy(Project(root)) as copy, pytest.raises(ChangeError, match="not part of"):
        copy.write("secret.py", b"")


@pytest.mark.parametrize("path", ["app.py", "new.py"])
def test_user_changes_are_kept(root, folder, path):
    project = Project(root)
    with ProjectCopy(project) as copy:
        copy.write("pkg/util.py", b"changed")
        copy.write(path, b"changed")
        (root / path).write_text("by the user")
        before = snapshot(root)
        with pytest.raises(ChangeError, match="Nothing was applied"):
            apply(project, copy.changes, folder)
        with pytest.raises(ChangeError):
            copy.write(path, b"again")
    assert snapshot(root) == before
    assert not saved_changes(folder, project)


def test_undo_keeps_later_changes(root, folder):
    project = Project(root)
    changes = [
        Change("app.py", (root / "app.py").read_bytes(), b"1"),
        Change("pkg/util.py", b"y = 2\n", b"2"),
    ]
    saved = apply(project, changes, folder)
    (root / "pkg/util.py").write_text("by the user")
    before = snapshot(root)
    with pytest.raises(ChangeError, match="Nothing was undone"):
        undo(saved)
    assert snapshot(root) == before


@pytest.mark.parametrize("error", [OSError("disk full"), KeyboardInterrupt()])
def test_a_failure_restores_every_file(root, folder, monkeypatch, error):
    project, start, real = Project(root), snapshot(root), os.replace
    calls = []

    def fail_second(*args):
        calls.append(args)
        if len(calls) == 2:
            raise error
        real(*args)

    monkeypatch.setattr(workspace_copy.os, "replace", fail_second)
    changes = [Change("new/a.py", None, b"1"), Change("pkg/util.py", b"y = 2\n", b"2")]
    with pytest.raises(ChangeError if isinstance(error, OSError) else KeyboardInterrupt):
        apply(project, changes, folder)
    assert snapshot(root) == start
    assert not list(folder.iterdir())


def test_undo_after_a_crash_halfway(root, folder):
    project, start = Project(root), snapshot(root)
    changes = [Change("new.py", None, b"1"), Change("pkg/util.py", b"y = 2\n", b"2")]
    saved = apply(project, changes, folder)
    (root / "pkg/util.py").write_bytes(b"y = 2\n")  # as if the second file was never replaced
    undo(saved)
    assert snapshot(root) == start


def test_a_failed_copy_leaves_nothing(root, tmp_path, monkeypatch):
    monkeypatch.setattr(workspace_copy.tempfile, "tempdir", str(tmp_path / "temporary"))
    (tmp_path / "temporary").mkdir()
    monkeypatch.setattr(workspace_copy, "MAX_COPY_BYTES", 5)
    with pytest.raises(ChangeError, match="too large"):
        ProjectCopy(Project(root))
    assert not list((tmp_path / "temporary").iterdir())
