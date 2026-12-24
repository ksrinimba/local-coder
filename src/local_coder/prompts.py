"""How the interview asks questions in the terminal."""

from collections.abc import Sequence
from typing import Protocol, TypeVar

import questionary

T = TypeVar("T")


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
