# local-coder
This is my attempt at creating a coding agent using local SLM/LLM


## Status

Early development. The config file, LM Studio client (`--check`) and code graph (`--index`) work. The
graph covers definitions, imports, calls, inheritance, references and tests. The interview does not
exist yet. See [the proposal](docs/proposal.md) and [the phase 1 spec](docs/phase-1-foundation.md).

## Setup

Requires Python 3.11+ and LM Studio with a model loaded and its server running.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
local-coder --check
```

To build or refresh a project's code graph, run `local-coder --index path/to/project`. The graph is
stored in `~/.local-coder/graphs/`, and the project is not modified.

The first run creates `~/.local-coder/config.toml`. Set `server.base_url` and `model.name` there.
Flags such as `--model` override it for one run.

## Development

```bash
pytest
ruff check . && ruff format .
```
