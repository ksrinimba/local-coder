"""Make changes in a temporary copy of a project, apply them to the project, and undo them.

The project itself is only written to by `apply` and `undo`.
"""

import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath

from local_coder.project import DEPENDENCY_DIRS, TOOL_DIRS, Project

VERSION = 1
MAX_COPY_BYTES = 1_000_000_000


class ChangeError(Exception):
    """A change cannot be made, applied or undone. The message says what state the files are in."""


@dataclass(frozen=True)
class Change:
    path: str  # relative to the project, POSIX
    before: bytes | None  # None: a new file
    after: bytes


@dataclass(frozen=True)
class SavedFile:
    path: str
    before: str | None  # hashes
    after: str


@dataclass(frozen=True)
class SavedChange:
    """Changes that were applied, with the original files, so that they can be undone."""

    folder: Path
    project: Path
    created: datetime
    files: list[SavedFile]
    new_folders: list[str]  # made for new files, outermost first

    def original(self, file: SavedFile) -> Path:
        return self.folder / "before" / file.path


def _hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _location(root: Path, path: str) -> Path:
    """Where a project file is. Refuses anything that could lead elsewhere."""
    parts = PurePosixPath(path).parts
    if not parts or ".." in parts or PurePosixPath(path).is_absolute() or "\0" in path:
        raise ChangeError(f"Not a path inside the project: {path!r}")
    if {part.lower() for part in parts} & (TOOL_DIRS | DEPENDENCY_DIRS):
        raise ChangeError(f"This is not project code: {path}")
    full = root.joinpath(*parts)
    here = full
    while here != root:
        if here.is_symlink():
            raise ChangeError(f"This is a link, or in a linked folder: {path}")
        here = here.parent
    return full


def _read(root: Path, path: str) -> bytes | None:
    try:
        return _location(root, path).read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ChangeError(f"Could not read {path}: {exc.strerror}") from exc


class ProjectCopy:
    """A temporary copy of a project, deleted at the end of the `with` block."""

    def __init__(self, project: Project):
        self.project = project
        self._temporary = tempfile.TemporaryDirectory(
            prefix="local-coder-copy-", ignore_cleanup_errors=True
        )
        # The same folder name, in case the project's code depends on it.
        self.root = Path(self._temporary.name).resolve() / (project.root.name or "project")
        self._hashes: dict[str, str] = {}
        self._changes: dict[str, Change] = {}
        try:
            self._copy()
        except OSError as exc:
            self.close()
            raise ChangeError(f"Could not copy the project: {exc}") from exc
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> "ProjectCopy":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._temporary.cleanup()

    def _copy(self) -> None:
        self.root.mkdir()
        size = 0
        for path in self.project.all_files():
            source, target = self.project.root / path, self.root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_symlink():
                self._copy_link(source, target)
                continue
            size += source.stat().st_size
            if size > MAX_COPY_BYTES:
                raise ChangeError(
                    f"The project is too large to copy (over {MAX_COPY_BYTES // 10**9} GB)."
                )
            content = source.read_bytes()
            target.write_bytes(content)
            shutil.copystat(source, target)
            self._hashes[path] = _hash(content)

    def _copy_link(self, source: Path, target: Path) -> None:
        """Keep links inside the project inside the copy, and others leading to the same place."""
        place = Path(os.path.abspath(source.parent / os.readlink(source)))
        # The way to the project may itself contain links, such as /tmp on macOS.
        inside = next(
            (item for item in (place, source.resolve()) if item.is_relative_to(self.project.root)),
            None,
        )
        if inside:
            place = self.root / inside.relative_to(self.project.root)
            target.symlink_to(os.path.relpath(place, target.parent))
        else:
            target.symlink_to(place)

    def write(self, path: str, content: bytes) -> None:
        """Change or create a file in the copy."""
        target = _location(self.root, path)
        path = PurePosixPath(path).as_posix()
        # From the project, because tests may have written to the copy.
        before = _read(self.project.root, path)
        if (_hash(before) if before is not None else None) != self._hashes.get(path):
            if path in self._hashes:
                raise ChangeError(f"{path} was changed in the project after it was copied.")
            raise ChangeError(f"{path} exists in the project, but is not part of the copy.")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        except OSError as exc:
            raise ChangeError(f"Could not write {path} in the copy: {exc.strerror}") from exc
        self._changes[path] = Change(path, before, content)

    @property
    def changes(self) -> list[Change]:
        """The changes made with `write`. Files that tests wrote are not included."""
        found = sorted(self._changes.values(), key=lambda change: change.path)
        return [change for change in found if change.before != change.after]


def apply(project: Project, changes: Sequence[Change], folder: Path) -> SavedChange:
    """Make the changes in the project: all of them, or none.

    The original files are first saved in a new folder inside `folder`.
    """
    if not changes:
        raise ChangeError("There is nothing to apply.")
    for change in changes:
        if _read(project.root, change.path) != change.before:
            raise ChangeError(
                f"{change.path} was changed in the project in the meantime. Nothing was applied."
            )
    try:
        saved = _save(project, changes, folder)
    except OSError as exc:
        raise ChangeError(f"Could not save the originals: {exc}. Nothing was applied.") from exc
    try:
        for change in changes:
            _replace(project.root, change.path, change.before, change.after)
    except BaseException as exc:
        try:
            _restore(saved)
        except (ChangeError, OSError) as problem:
            raise ChangeError(
                f"Applying failed ({exc}), and so did restoring the files ({problem}). "
                f"The originals are in {saved.folder / 'before'}"
            ) from exc
        shutil.rmtree(saved.folder, ignore_errors=True)
        if isinstance(exc, ChangeError | OSError):
            raise ChangeError(f"Applying failed: {exc}. All files were restored.") from exc
        raise
    return saved


def undo(saved: SavedChange) -> None:
    """Put the original files back. If it is interrupted, it can be run again to finish."""
    try:
        if not _restore(saved):
            raise ChangeError("This change was already undone.")
    except OSError as exc:
        raise ChangeError(
            f"Undo did not finish: {exc}. The originals are in {saved.folder / 'before'}"
        ) from exc


def is_applied(saved: SavedChange) -> bool:
    """Whether the project still has some of the change. Edits since then count as part of it."""
    for file in saved.files:
        content = _read(saved.project, file.path)
        if (_hash(content) if content is not None else None) != file.before:
            return True
    return False


def can_undo(saved: SavedChange) -> bool:
    """Whether undoing would work and do something."""
    found = False
    for file in saved.files:
        try:
            content = _read(saved.project, file.path)
        except ChangeError:
            return False
        now = _hash(content) if content is not None else None
        if now not in (file.before, file.after):
            return False
        found = found or now == file.after
    return found


def _restore(saved: SavedChange) -> bool:
    """Restore the files that still have the change. Returns whether there were any."""
    changed = []
    for file in saved.files:
        content = _read(saved.project, file.path)
        now = _hash(content) if content is not None else None
        if now == file.after:
            original = saved.original(file).read_bytes() if file.before else None
            if file.before and _hash(original) != file.before:
                raise ChangeError(f"The saved original of {file.path} is damaged.")
            changed.append((file.path, content, original))
        elif now != file.before:
            raise ChangeError(f"{file.path} was changed since. Nothing was undone.")
    for path, content, original in changed:
        _replace(saved.project, path, content, original)
    for name in reversed(saved.new_folders):
        try:
            _location(saved.project, name).rmdir()
        except OSError:
            pass  # already gone, or in use by other files
    return bool(changed)


def _replace(root: Path, path: str, before: bytes | None, after: bytes | None) -> None:
    """Replace a file in one step, so that a crash leaves the old or the new one."""
    target = _location(root, path)
    if _read(root, path) != before:
        raise ChangeError(f"{path} was changed in the meantime")
    if after is None:
        target.unlink()
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if before is None:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    else:
        mode = target.stat().st_mode & 0o7777
        if not os.access(target, os.W_OK):
            raise ChangeError(f"{path} is read-only")
    handle, temporary = tempfile.mkstemp(dir=target.parent, prefix=".local-coder-", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(after)
            file.flush()
            os.fsync(file.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, target)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _save(project: Project, changes: Sequence[Change], folder: Path) -> SavedChange:
    new_folders = {
        parent.as_posix()
        for change in changes
        for parent in PurePosixPath(change.path).parents
        if not (project.root / parent).exists()
    }
    name = re.sub(r"[^\w.-]", "_", project.root.name) or "root"
    now = datetime.now()
    saved = SavedChange(
        folder / f"{name}-{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}",
        project.root,
        now,
        [
            SavedFile(
                change.path,
                _hash(change.before) if change.before is not None else None,
                _hash(change.after),
            )
            for change in changes
        ],
        sorted(new_folders),
    )
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Only complete records get their final name. mkdtemp makes it readable only by the user.
    unfinished = Path(tempfile.mkdtemp(dir=folder, prefix=".unfinished-"))
    try:
        for change in changes:
            if change.before is not None:
                original = unfinished / "before" / change.path
                original.parent.mkdir(parents=True, exist_ok=True)
                original.write_bytes(change.before)
        data = {
            "version": VERSION,
            "project": str(saved.project),
            "created": now.isoformat(),
            "files": [vars(file) for file in saved.files],
            "new_folders": saved.new_folders,
        }
        (unfinished / "change.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.rename(unfinished, saved.folder)
    except BaseException:
        shutil.rmtree(unfinished, ignore_errors=True)
        raise
    return saved


def saved_changes(folder: Path, project: Project) -> list[SavedChange]:
    """Changes that were applied to this project, newest first. Includes undone ones."""
    found = []
    for path in folder.glob("*/change.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["version"] != VERSION or Path(data["project"]) != project.root:
                continue
            files = [SavedFile(**file) for file in data["files"]]
            created = datetime.fromisoformat(data["created"])
            found.append(
                SavedChange(path.parent, project.root, created, files, data["new_folders"])
            )
        except (OSError, ValueError, KeyError, TypeError):
            continue  # damaged, or from another version
    return sorted(found, key=lambda saved: saved.created, reverse=True)
