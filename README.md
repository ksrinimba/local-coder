# local-coder
This is my attempt at creating a coding agent using local SLM/LLM


## Status

Early development. The config file, LM Studio client (`--check`), code graph (`--index`) and questions
answered from the graph (`--ask`, `--uses` and others) and explanations by the model work. The interview does not exist yet. See [the proposal](docs/proposal.md) and [the phase 1 spec](docs/phase-1-foundation.md).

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

Ask about a project in your own words, or use a flag:

```bash
cd path/to/project               # or add --project path/to/project
local-coder --ask "who calls Cart.pay?"
local-coder --overview
local-coder --uses Cart.pay      # who uses it, and what might break?
local-coder --calls Cart.pay     # what does it call and use?
local-coder --path main Cart.pay
local-coder --search "how are discounts applied?"
```

`--ask` shows how it understood the question and waits for a yes. Questions the code graph cannot
answer, such as "why does clip exist?", go to the model, which gets the relevant code and cites the
lines it used. Add `--explain` to any other question to have the model explain the answer. With `text-embedding-nomic-embed-text-v1.5` loaded in LM Studio, it also
suggests readings for unusual wordings, and `--search` works by meaning. The first search of a
project then takes longer (about 30 seconds for pytest). Without that model, only common wordings
are recognised and `--search` matches words.

Answers only count the tests that use something. Ask "which tests cover clip?" to list them, or set
`show_tests = true` in the config file to always list them.

The first run creates `~/.local-coder/config.toml`. Set `server.base_url` and `model.name` there.
Flags such as `--model` override it for one run.

## Development

```bash
pytest
ruff check . && ruff format .
```
