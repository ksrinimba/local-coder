"""Load and validate ~/.local-coder/config.toml.

Config is deliberately never read from inside a project: a downloaded repository
could otherwise redirect source code to another server.
"""

import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

DEFAULT_CONFIG_PATH = Path.home() / ".local-coder" / "config.toml"

TEMPLATE = """\
# local-coder configuration

[server]
# LM Studio's OpenAI-compatible address, ending in /v1.
# Run `lms server status` to see which port it uses.
base_url = "http://127.0.0.1:1234/v1"
timeout_seconds = 300

[model]
# Model name as shown by `local-coder --check`. It must be loaded in LM Studio.
name = ""
temperature = 0.2
# Includes any "thinking" the model does before it answers, which can take thousands of tokens.
# At most half of the context is used for output.
max_output_tokens = 8192
# Make the model answer after this much thinking. More thinking takes longer and seldom changes the
# answer. 0 means no limit. LM Studio does not document this feature: `--check` tests it.
max_thinking_tokens = 512
# "auto" reads the loaded context size from LM Studio, or set a number.
context_tokens = "auto"

[understand]
# How many steps to follow through the code graph.
max_graph_depth = 2
# Let the model request extra code once for free-text questions.
allow_model_lookup = true
# Most tokens of code and facts to send with a question. More can improve answers, but the model
# takes longer to start: about 15 seconds for 12000 tokens at 800 tokens per second.
max_prompt_tokens = 12000
# Show how a typed question (--ask) was understood, and wait for a yes before answering it.
confirm_match = true
# Embedding model that suggests how to read unusual questions and improves --search.
# It must be loaded in LM Studio. "" turns this off.
intent_model = "text-embedding-nomic-embed-text-v1.5"
# List tests in answers about who uses something, and in --search. If false, only their number is
# shown. Questions about tests, such as "which tests cover clip?", always list them.
show_tests = false

[changes]
# Stop the tests of a project after this time.
test_timeout_seconds = 120
# How long the model may think about a fix at first, and again if that does not work. 0: no limit.
first_thinking_tokens = 512
second_thinking_tokens = 2048
# Most tokens of code and test output to send when fixing a test.
max_prompt_tokens = 12000
"""


class ConfigError(Exception):
    """A problem the user can fix by editing the config file or a flag."""


@dataclass(frozen=True)
class ServerConfig:
    base_url: str = "http://127.0.0.1:1234/v1"
    timeout_seconds: float = 300


@dataclass(frozen=True)
class ModelConfig:
    name: str = ""
    temperature: float = 0.2
    max_output_tokens: int = 8192
    max_thinking_tokens: int = 512  # 0 means no limit
    context_tokens: int | None = None  # None means "auto"


@dataclass(frozen=True)
class UnderstandConfig:
    max_graph_depth: int = 2
    allow_model_lookup: bool = True
    max_prompt_tokens: int = 12000
    confirm_match: bool = True
    intent_model: str = "text-embedding-nomic-embed-text-v1.5"
    show_tests: bool = False


@dataclass(frozen=True)
class ChangesConfig:
    test_timeout_seconds: float = 120
    first_thinking_tokens: int = 512  # 0 means no limit
    second_thinking_tokens: int = 2048
    max_prompt_tokens: int = 12000


@dataclass(frozen=True)
class Config:
    server: ServerConfig = field(default_factory=ServerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    understand: UnderstandConfig = field(default_factory=UnderstandConfig)
    changes: ChangesConfig = field(default_factory=ChangesConfig)


def _is_number(value: Any) -> bool:
    # bool is a subclass of int, so `true` would otherwise pass as 1.
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _positive_int(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("must be a whole number of 1 or more")
    return value


def _whole_number(value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError("must be a whole number of 0 or more")
    return value


def _positive_number(value: Any) -> float:
    if not _is_number(value) or value <= 0:
        raise ValueError("must be a number greater than 0")
    return value


def _temperature(value: Any) -> float:
    if not _is_number(value) or not 0 <= value <= 2:
        raise ValueError("must be a number from 0 to 2")
    return value


def _boolean(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError("must be true or false")
    return value


def _name(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("must be text in quotes")
    return value.strip()


def _base_url(value: Any) -> str:
    message = 'must be an http(s) address ending in /v1, such as "http://127.0.0.1:1234/v1"'
    if not isinstance(value, str):
        raise ValueError(message)
    url = value.strip().rstrip("/")
    try:
        parts = urlsplit(url)
        valid = parts.scheme in {"http", "https"} and parts.hostname and parts.port != 0
    except ValueError:  # e.g. a port that is not a number
        valid = False
    if not valid or not parts.path.endswith("/v1") or parts.query or parts.fragment:
        raise ValueError(message)
    return url


def _context_tokens(value: Any) -> int | None:
    if value == "auto":
        return None
    try:
        return _positive_int(value)
    except ValueError:
        raise ValueError('must be "auto" or a whole number of 1 or more') from None


VALIDATORS = {
    "server.base_url": _base_url,
    "server.timeout_seconds": _positive_number,
    "model.name": _name,
    "model.temperature": _temperature,
    "model.max_output_tokens": _positive_int,
    "model.max_thinking_tokens": _whole_number,
    "model.context_tokens": _context_tokens,
    "understand.max_graph_depth": _positive_int,
    "understand.allow_model_lookup": _boolean,
    "understand.max_prompt_tokens": _positive_int,
    "understand.confirm_match": _boolean,
    "understand.intent_model": _name,
    "understand.show_tests": _boolean,
    "changes.test_timeout_seconds": _positive_number,
    "changes.first_thinking_tokens": _whole_number,
    "changes.second_thinking_tokens": _whole_number,
    "changes.max_prompt_tokens": _positive_int,
}


def _apply(config: Config, values: Mapping[str, Any], source: str) -> Config:
    """Return config with dotted-name settings validated and applied."""
    problems = []
    for name, value in values.items():
        validator = VALIDATORS.get(name)
        if validator is None:
            problems.append(f"{name}: unknown setting")
            continue
        try:
            clean = validator(value)
        except ValueError as exc:
            problems.append(f"{name}: {exc} (got {value!r})")
            continue
        section, key = name.split(".")
        config = replace(config, **{section: replace(getattr(config, section), **{key: clean})})
    if problems:
        raise ConfigError(f"Invalid settings in {source}:\n  " + "\n  ".join(problems))
    return config


def create_if_missing(path: Path) -> bool:
    """Write the commented template. Returns True if the file was created."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            handle.write(TEMPLATE)
    except FileExistsError:
        return False
    except OSError as exc:
        raise ConfigError(f"Could not create {path}: {exc}") from exc
    return True


def load(path: Path, overrides: Mapping[str, Any] | None = None) -> Config:
    """Read the config file. Overrides (from flags) win over the file, then defaults."""
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path} is not valid TOML: {exc}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Could not read {path}: {exc}") from exc

    sections = {item.name for item in fields(Config)}
    values: dict[str, Any] = {}
    for section, content in data.items():
        if section in sections and not isinstance(content, dict):
            raise ConfigError(f"Invalid settings in {path}:\n  {section}: must be a [section]")
        if section in sections:
            values.update({f"{section}.{key}": value for key, value in content.items()})
        else:
            values[section] = content  # reported as unknown by _apply

    config = _apply(Config(), values, str(path))
    return _apply(config, overrides or {}, "command-line flags")
