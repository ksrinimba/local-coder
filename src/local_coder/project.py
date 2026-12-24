"""Find a project's Python files and keep every read inside the project."""

import os
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path

# Never project source, even if a missing .gitignore makes git list them.
DEPENDENCY_DIRS = {"__pycache__", "node_modules", "site-packages", ".venv", "venv", ".tox", ".nox"}
# Skipped only when git cannot tell us what is ignored.
BUILD_DIRS = {"build", "dist"}
TOOL_DIRS = {".git", ".hg", ".svn", ".pytest_cache", ".mypy_cache", ".ruff_cache"}


class ProjectError(Exception):
    """The project folder cannot be used."""


class OutsideProject(ProjectError):
    """A path leads out of the project."""


class Project:
    def __init__(self, root: Path | str):
        try:
            self.root = Path(root).expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ProjectError(f"Folder not found: {root}") from exc
        if not self.root.is_dir():
            raise ProjectError(f"Not a folder: {root}")

    def resolve(self, path: Path | str) -> Path:
        """Return the real location of a project path, or raise if it is outside."""
        full = (self.root / path).resolve()
        if not full.is_relative_to(self.root):
            raise OutsideProject(f"Path is outside the project: {path}")
        return full

    def read_bytes(self, path: Path | str) -> bytes:
        return self.resolve(path).read_bytes()

    def python_files(self) -> list[str]:
        """Return project-relative POSIX paths of Python source files, sorted."""
        found = self._usable(self._git_files())
        # Nothing from git can also mean the folder itself is ignored by a parent repository.
        return found or self._usable(self._walk_files())

    def all_files(self) -> list[str]:
        """Return every file and symlink that belongs to the project, sorted.

        These are the files that git tracks or would add, or without git, everything except
        environments and caches.
        """
        return self._present(self._git_files()) or self._present(self._walk_everything())

    def _git_files(self) -> Iterator[str]:
        command = ["git", "-c", "core.fsmonitor=false"]  # the setting can run a repo's own program
        command += ["ls-files", "-z", "--cached", "--others", "--exclude-standard"]
        try:
            result = subprocess.run(command, cwd=self.root, capture_output=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return
        if result.returncode == 0:
            yield from (os.fsdecode(name) for name in result.stdout.split(b"\0") if name)

    def _walk_files(self) -> Iterator[str]:
        for folder, dirs, files in os.walk(self.root):
            dirs[:] = [name for name in dirs if name not in BUILD_DIRS and not name.startswith(".")]
            relative = Path(folder).relative_to(self.root)
            yield from ((relative / name).as_posix() for name in files)

    def _walk_everything(self) -> Iterator[str]:
        for folder, dirs, files in os.walk(self.root):
            relative = Path(folder).relative_to(self.root)
            links = [name for name in dirs if (Path(folder) / name).is_symlink()]
            dirs[:] = [name for name in dirs if name not in TOOL_DIRS | DEPENDENCY_DIRS]
            yield from ((relative / name).as_posix() for name in [*files, *links])

    def _present(self, paths: Iterator[str]) -> list[str]:
        in_environment = self._environment_check()
        found = set()
        for path in paths:
            full = self.root / path
            if (full.is_symlink() or full.is_file()) and not in_environment(full.parent):
                found.add(path)
        return sorted(found)

    def _environment_check(self) -> Callable[[Path], bool]:
        environments: dict[Path, bool] = {}

        def in_environment(folder: Path) -> bool:
            if folder == self.root:
                return False
            if folder not in environments:
                environments[folder] = (
                    folder.name in DEPENDENCY_DIRS
                    or (folder / "pyvenv.cfg").exists()
                    or in_environment(folder.parent)
                )
            return environments[folder]

        return in_environment

    def _usable(self, paths: Iterator[str]) -> list[str]:
        in_environment = self._environment_check()
        usable = set()
        for path in paths:
            if not path.endswith(".py") or not path.isprintable():
                continue
            full = self.root / path
            # A changed location means a symlink: either outside, or a duplicate of another file.
            if full.is_file() and full.resolve() == full and not in_environment(full.parent):
                usable.add(path)
        return sorted(usable)
