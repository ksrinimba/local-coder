import subprocess

import pytest

from local_coder.project import OutsideProject, Project, ProjectError


@pytest.fixture(params=["git", "no git"])
def root(request, make_project):
    root = make_project({"app.py": "", "pkg/mod.py": "", "notes.txt": ""})
    if request.param == "git":
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    return root


def test_finds_source_but_not_environments_or_symlinks(root, tmp_path, make_project):
    make_project({"env/lib/x.py": "", "env/pyvenv.cfg": "", "node_modules/y.py": ""})
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text("")
    (root / "link.py").symlink_to(outside / "secret.py")
    (root / "linked").symlink_to(outside)
    (root / "copy.py").symlink_to(root / "app.py")
    (root / "loop.py").symlink_to(root / "loop.py")
    assert Project(root).python_files() == ["app.py", "pkg/mod.py"]


def test_git_ignored_and_deleted_files_are_left_out(make_project):
    root = make_project({"a.py": "", "gone.py": "", "gen.py": "", ".gitignore": "gen.py"})
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    (root / "gone.py").unlink()
    make_project({"new file é.py": ""})
    assert Project(root).python_files() == ["a.py", "new file é.py"]


def test_reads_stay_inside_the_project(root, tmp_path):
    (tmp_path / "secret.txt").write_text("secret")
    (root / "link.txt").symlink_to(tmp_path / "secret.txt")
    project = Project(root)
    assert project.read_bytes("app.py") == b""
    for path in ("../secret.txt", "link.txt", str(tmp_path / "secret.txt"), "pkg/../../secret.txt"):
        with pytest.raises(OutsideProject):
            project.read_bytes(path)


def test_rejects_missing_folder_and_file(root):
    for path in (root / "missing", root / "app.py"):
        with pytest.raises(ProjectError):
            Project(path)
