"""The interview: choose a project and a question from menus, then keep talking about it."""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol, TypeVar

import questionary

from local_coder import guess, report
from local_coder.config import Config
from local_coder.console import (
    ASK_MODEL,
    Workspace,
    WorkspaceError,
    answer_from_graph,
    explain,
    open_workspace,
    read_question,
)
from local_coder.graph.queries import CodeQueries, NameNotFound
from local_coder.graph.store import Node
from local_coder.intent import Reading
from local_coder.session import Session, Turn, recent_projects, saved_sessions

T = TypeVar("T")
KEPT_CODE = 4  # pieces of code that a follow-up question keeps from the answer before


class Prompts(Protocol):
    """How the interview asks. Ctrl-C raises KeyboardInterrupt."""

    def select(self, message: str, options: Sequence[tuple[str, T]]) -> T: ...

    def text(self, message: str) -> str: ...

    def pick(self, message: str, names: Sequence[str]) -> str:
        """Ask for one of many names, or "" to go back."""
        ...


class TerminalPrompts:
    def select(self, message: str, options: Sequence[tuple[str, T]]) -> T:
        choices = [
            questionary.Choice(label, value=number) for number, (label, _) in enumerate(options)
        ]
        return options[questionary.select(message, choices=choices).unsafe_ask()][1]

    def text(self, message: str) -> str:
        return questionary.text(message).unsafe_ask().strip()

    def pick(self, message: str, names: Sequence[str]) -> str:
        known = set(names)
        return questionary.autocomplete(
            f"{message} (type part of it, or Enter to go back)",
            choices=list(names),
            validate=lambda name: not name or name in known or "Choose one from the list",
        ).unsafe_ask()


@dataclass(frozen=True)
class Request:
    reading: Reading
    use_model: bool


class Interview:
    def __init__(self, prompts: Prompts, config: Config, graph_dir: Path, session_dir: Path):
        self.prompts = prompts
        self.config = config
        self.graph_dir = graph_dir
        self.session_dir = session_dir

    def run(self, folder: Path | None = None) -> None:
        """Talk about one project after another until the user quits."""
        session = None
        while True:
            if folder is None:
                choice = self._choose_project()
                if choice is None:
                    return
                folder, session = choice
            try:
                with open_workspace(folder, self.config, self.graph_dir) as workspace:
                    if not workspace.queries.files:
                        print(f"No Python files found in {workspace.project.root}.")
                    else:
                        session = session or Session.new(self.session_dir, workspace.project.root)
                        if not Conversation(self.prompts, workspace, session).run():
                            return
            except WorkspaceError as exc:
                print(exc)
            folder = session = None

    def _choose_project(self) -> tuple[Path, Session | None] | None:
        sessions = saved_sessions(self.session_dir)
        current = Path.cwd()
        options: list[tuple[str, tuple[Path, Session | None] | str | None]] = []
        if sessions:
            last = sessions[0]
            label = f"Resume {last.project.name}: {_short(last.turns[-1].question)} "
            options.append((label + f"({_ago(last.updated)})", (last.project, last)))
        options.append((f"Current folder: {current}", (current, None)))
        options += [
            (f"Recent: {path}", (path, None))
            for path in recent_projects(sessions)
            if path != current
        ]
        options += [("Enter a path", "path"), ("Quit", None)]
        choice = self.prompts.select("Which project?", options)
        if choice == "path":
            typed = self.prompts.text("Path to the project:")
            return (Path(typed).expanduser(), None) if typed else self._choose_project()
        return choice


class Conversation:
    """Questions and answers about one project."""

    def __init__(self, prompts: Prompts, workspace: Workspace, session: Session):
        self.prompts = prompts
        self.workspace = workspace
        self.queries: CodeQueries = workspace.queries
        self.session = session

    def run(self) -> bool:
        """Talk until the user leaves. True if they want another project."""
        turns = self.session.turns
        if turns:
            print(f"\n{turns[-1].question}\n\n{turns[-1].answer}\n")
            if not turns[-1].complete:
                print("[This answer is incomplete.]\n")
        action = "next" if turns else "new"
        while action not in ("switch", "quit"):
            if action == "new":
                choice = self._choose_question()
                if isinstance(choice, Request):
                    self._answer(choice)
                    action = "next"
                else:
                    action = choice
            elif action == "next":
                action = self._choose_next()
            else:
                self._continue(action)
                action = "next"
        return action == "switch"

    # Choosing a question

    def _choose_question(self) -> Request | str:
        kind = self.prompts.select(
            "What would you like to know?",
            [
                ("Overview of the whole project", "overview"),
                ("About a file", "file"),
                ("About a function or class", "symbol"),
                ("Ask in your own words", "ask"),
                ("Choose another project", "switch"),
                ("Quit", "quit"),
            ],
        )
        if kind == "overview":
            return Request(Reading("overview", ""), False)
        if kind in ("file", "symbol"):
            return self._ask_about(kind) or "new"
        if kind == "ask":
            text = self.prompts.text("Your question:")
            return (self._read(text) if text else None) or "new"
        return kind

    def _ask_about(self, kind: str) -> Request | None:
        target = self._pick_code("Which file?" if kind == "file" else "Which one?", kind)
        if target is None:
            return None
        name = target[0].id if kind == "file" else self.queries.full_name(target[0])
        options = [
            ("How does it work? (uses the model)", "how"),
            ("Who uses it, and what might break if it changes?", "uses"),
            ("Which tests reach it?", "tests"),
            ("What does it call and use?", "calls"),
            ("Show its contents" if kind == "file" else "Show its code", "show"),
        ]
        if kind == "symbol":
            options.append(("How does it reach something else?", "path"))
        options.append(("Go back", "back"))
        focus = self.prompts.select(name, options)
        if focus == "how":
            return Request(Reading("calls", f"How does {name} work?", (target,)), True)
        if focus == "tests":
            return Request(Reading("uses", f"Which tests reach {name}?", (target,)), False)
        if focus == "path":
            end = self._pick_code("Reach what?", "symbol")
            return Request(Reading("path", "", (target, end)), False) if end else None
        return None if focus == "back" else Request(Reading(focus, "", (target,)), False)

    def _pick_code(self, message: str, kind: str) -> tuple[Node, ...] | None:
        kinds = ("module",) if kind == "file" else ("function", "class", "method")
        groups: dict[str, list[Node]] = {}
        for node in self.queries.nodes.values():
            if node.kind in kinds and (
                self.workspace.config.understand.show_tests or not self.queries.is_test(node)
            ):
                # A name defined twice in one file, such as a property's getter and setter.
                groups.setdefault(re.sub(r"#\d+", "", node.id), []).append(node)
        names = Counter(group[0].qualified_name for group in groups.values())
        choices = {}
        for code_id, group in groups.items():
            name = group[0].qualified_name
            unclear = kind == "file" or names[name] > 1
            choices[code_id if unclear else name] = tuple(group)
        picked = self.prompts.pick(message, sorted(choices, key=str.lower))
        return choices.get(picked)

    def _read(self, text: str, follow_up: bool = False) -> Request | None:
        def choose(
            message: str, options: Sequence[str], certain: bool, for_model: bool
        ) -> int | str:
            choices: list[tuple[str, int | str]] = [
                (option, number) for number, option in enumerate(options)
            ]
            model: tuple[str, int | str] = (ASK_MODEL, "model")
            choices = [model, *choices] if for_model else [*choices, model]
            return self.prompts.select(message, choices)

        topic = self._topic() if follow_up else None
        try:
            reading = read_question(text, self.workspace, choose, follow_up=follow_up, topic=topic)
        except NameNotFound as exc:
            print(exc)
            return None
        return Request(reading, reading.intent == "open") if reading else None

    def _topic(self) -> tuple[Node, ...] | None:
        """What "it" means: the code that the last questions were about."""
        for turn in reversed(self.session.turns):
            reading = turn.reading(self.queries)
            if reading and len(reading.targets) == 1:
                return reading.targets[0]
            if topic := guess.about(turn.text, self.queries):
                return topic
            if not turn.follow_up:
                break
        return None

    # Answering

    def _answer(self, request: Request) -> None:
        reading = request.reading
        if request.use_model:
            self._add(self._ask_model(reading, []))
            return
        text = answer_from_graph(reading, self.workspace)
        print(f"\n{text}\n")
        question = reading.text or reading.question(self.queries)
        if reading.intent == "show":  # source is never saved, because it may change
            text = report.location(list(reading.targets[0]))
        self._add(Turn.of(reading, question, text, by_model=False))

    def _ask_model(self, reading: Reading, before: list[Turn], think_longer: bool = False) -> Turn:
        """Ask the model. A follow-up question also needs the turns before it."""
        earlier = [(turn.question, turn.answer) for turn in before if turn.answer]
        keep = before[-1].main_code(self.queries)[:KEPT_CODE] if before else []
        answer = explain(reading, self.workspace, earlier, keep, think_longer)
        return Turn.of(
            reading,
            reading.text or reading.question(self.queries),
            answer.text,
            by_model=True,
            nodes=[node.id for node in answer.main_code],
            complete=answer.complete,
            follow_up=bool(before),
            thought_longer=think_longer,
        )

    def _add(self, turn: Turn) -> None:
        self.session.turns.append(turn)
        try:
            self.session.save()
        except OSError as exc:
            print(f"Could not save this session: {exc}")

    def _choose_next(self) -> str:
        last = self.session.turns[-1]
        options = [("Ask a follow-up question", "follow up")]
        if not last.complete:
            options.insert(0, ("Try again", "retry"))
        if (
            last.by_model
            and not last.thought_longer
            and self.workspace.config.model.max_thinking_tokens
        ):
            options.append(("Think longer about this question", "think longer"))
        if not last.by_model:
            options.append(("Let the model explain this", "explain"))
        options += [
            ("Ask something new", "new"),
            ("Choose another project", "switch"),
            ("Quit", "quit"),
        ]
        return self.prompts.select("What next?", options)

    def _continue(self, action: str) -> None:
        turns = self.session.turns
        if action == "follow up":
            text = self.prompts.text("Your follow-up question:")
            request = self._read(text, follow_up=True) if text else None
            if request and request.use_model:
                self._add(self._ask_model(request.reading, turns))
            elif request:
                self._answer(request)
            return
        last = turns[-1]
        reading = last.reading(self.queries)
        if reading is None:
            print("The code in that question no longer exists.")
        elif action == "explain":
            self._answer(Request(reading, True))
        else:
            before = turns[:-1] if last.follow_up else []
            longer = action == "think longer" or last.thought_longer
            turn = self._ask_model(reading, before, longer)
            if last.complete and not turn.complete:
                print("The answer before this one is kept.\n")
                return
            turns.pop()
            self._add(turn)


def _short(text: str, length: int = 50) -> str:
    text = " ".join(text.split())
    return text if len(text) <= length else text[: length - 3] + "..."


def _ago(moment: datetime) -> str:
    minutes = int((datetime.now() - moment).total_seconds() // 60)
    for size, unit in ((1440, "day"), (60, "hour"), (1, "minute")):
        if minutes >= size:
            count = minutes // size
            return f"{count} {unit}{'' if count == 1 else 's'} ago"
    return "just now"
