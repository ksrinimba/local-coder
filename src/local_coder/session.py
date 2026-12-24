"""Save conversations about a project, so that they can be continued later."""

import json
import os
import re
import tempfile
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from local_coder.graph.queries import CodeQueries
from local_coder.graph.store import Node
from local_coder.intent import Reading

VERSION = 1


@dataclass
class Turn:
    """One question and its answer. Code is stored by id, never as source."""

    question: str  # as shown to the user
    intent: str
    text: str
    targets: list[list[str]]
    answer: str
    by_model: bool
    nodes: list[str] = field(default_factory=list)  # the main code behind the answer
    complete: bool = True
    follow_up: bool = False  # it was asked with the turns before it
    thought_longer: bool = False  # without the limit on thinking

    @classmethod
    def of(cls, reading: Reading, question: str, answer: str, **details: Any) -> "Turn":
        targets = [[node.id for node in group] for group in reading.targets]
        return cls(question, reading.intent, reading.text, targets, answer, **details)

    def reading(self, queries: CodeQueries) -> Reading | None:
        """The question in terms of the current code. None if some of it no longer exists."""
        targets = [
            tuple(queries.nodes[item] for item in group if item in queries.nodes)
            for group in self.targets
        ]
        return Reading(self.intent, self.text, tuple(targets)) if all(targets) else None

    def main_code(self, queries: CodeQueries) -> list[Node]:
        ids = self.nodes or [item for group in self.targets for item in group]
        return [queries.nodes[item] for item in ids if item in queries.nodes]


@dataclass
class Session:
    project: Path
    path: Path
    turns: list[Turn] = field(default_factory=list)
    updated: datetime = field(default_factory=datetime.now)

    @classmethod
    def new(cls, folder: Path, project: Path) -> "Session":
        name = re.sub(r"[^\w.-]", "_", project.name) or "root"
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return cls(project, folder / f"{name}-{stamp}-{uuid.uuid4().hex[:6]}.json")

    def save(self) -> None:
        """Write the session. A crash leaves either the old file or the new one."""
        self.updated = datetime.now()
        data = {
            "version": VERSION,
            "project": str(self.project),
            "updated": self.updated.isoformat(timespec="seconds"),
            "turns": [asdict(turn) for turn in self.turns],
        }
        # Answers can quote private code, so only the user may read them.
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        handle, temporary = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        try:
            with os.fdopen(handle, "w", encoding="utf-8", errors="replace") as file:
                json.dump(data, file, indent=1)
            os.replace(temporary, self.path)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise


def _load(path: Path) -> Session | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["version"] != VERSION:
            return None
        turns = [Turn(**turn) for turn in data["turns"]]
        return Session(Path(data["project"]), path, turns, datetime.fromisoformat(data["updated"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None  # damaged, or from another version


def saved_sessions(folder: Path) -> list[Session]:
    """Sessions with at least one answer, for projects that still exist, newest first."""
    found = [session for path in folder.glob("*.json") if (session := _load(path))]
    found = [session for session in found if session.turns and session.project.is_dir()]
    return sorted(found, key=lambda session: session.updated, reverse=True)


def recent_projects(sessions: Sequence[Session], limit: int = 5) -> list[Path]:
    return list(dict.fromkeys(session.project for session in sessions))[:limit]
