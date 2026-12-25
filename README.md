# local-coder
This is my attempt at creating a coding agent using local SLM/LLM


## Status

Early development. You can explore and understand existing Python projects, and fix failing tests.
Writing features does not exist yet. See [the proposal](docs/proposal.md) and the specs for
[phase 1](docs/phase-1-foundation.md) and [phase 2](docs/phase-2-changes.md).
The project is suspended for now: see [Status](docs/status.md).

## Setup

Requires Python 3.11+ and LM Studio with a model loaded and its server running.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
local-coder --check
```

After a reboot, follow [Start LM Studio](docs/start-lm-studio.md).

### If LM Studio uses too much memory

The app needs a context of about 20,000 tokens, so load the model with 32,768 instead of its maximum:

```bash
lms load <model> -c 32768
```

llama.cpp also keeps up to 8 GB of recent prompts in memory, which this app gains little from. On macOS,
quit LM Studio, turn this off, then open it again. The setting lasts until the Mac restarts, and is a
workaround that LM Studio does not document:

```bash
launchctl setenv LLAMA_ARG_CACHE_RAM 0
```

On a 24 GB Mac running `flint` with a context of 32,768, swap use after 10 questions was 7.4 GB before
turning this off and restarting LM Studio, and 0.8 GB after, with no change in speed.

## Usage

To build or refresh a project's code graph, run `local-coder --index path/to/project`. The graph is
stored in `~/.local-coder/graphs/`, and the project is not modified.

Run `local-coder` in a project to start the interview. Choose what you want to know from menus or ask
in your own words, ask follow-up questions, and resume later. Conversations are saved in
`~/.local-coder/sessions/`.

Every question can also be asked with a flag:

```bash
cd path/to/project               # or add --project path/to/project
local-coder --ask "who calls Cart.pay?"
local-coder --overview
local-coder --uses Cart.pay      # who uses it, and what might break?
local-coder --calls Cart.pay     # what does it call and use?
local-coder --path main Cart.pay
local-coder --show Cart.pay
local-coder --search "how are discounts applied?"
```

If a question names code in the project, the app suggests questions it can answer at once from the code
graph, such as "Show the code of Prompt" or "Who calls the methods of Prompt?". The model takes about
20 seconds, so it only answers if you choose it or if nothing is found. Start a question with `model:`
to skip the suggestions. The model gets the relevant code and cites the lines it used. Add `--explain`
to any other flag to have it explain the answer.

With `text-embedding-nomic-embed-text-v1.5` loaded in LM Studio, `--search` works by meaning, and
questions that name no code can get suggestions too. The first search of a project then takes longer
(about 30 seconds for pytest). Without that model, `--search` matches words.

The model may think for 512 tokens before it answers (`max_thinking_tokens` in the config file). For a
hard question, choose "Think longer" in the interview or add `--max-thinking-tokens 0`.

Answers only count the tests that use something. Ask "which tests cover clip?" to list them, or set
`show_tests = true` in the config file to always list them.

The first run creates `~/.local-coder/config.toml`. Set `server.base_url` and `model.name` there.
Flags such as `--model` override it for one run.

## Development

```bash
pytest
ruff check . && ruff format .
```

### Fix a failing test

Choose "Fix a failing test" in the interview. After a proposal, you can apply it, let the model think
longer, or tell it what is wrong in your own words. The same is possible with flags, without the
conversation:

```bash
local-coder --fix                # choose from the failing tests
local-coder --fix test_total     # or give a part of the name
local-coder --undo               # go back to before the last fix
```

The model gets the failing test and the code that it ran, and proposes a change. The app tries the
change in a temporary copy of the project and runs all tests there. You see the change and the result,
and your project is only changed if you say yes. Only a fix that passes the test and breaks no other
can be applied. Tests themselves are never changed.

- **Python:** the first time, you confirm which Python runs the project's tests. It needs `pytest` and the
  project's dependencies. Change it later with `--test-python path/to/python`.
- **Limits on tests:** on macOS, the tests cannot use the network, start apps or write outside the copy.
  Tests that need this, such as a local server, fail in the copy.
- **Success rate:** with `flint`, about 1 in 4 realistic bugs in our benchmark,
  although it fixed all eight of an easier set. Always read the change, above all if other tests still fail.
- **Not possible yet:** test files that cannot be imported, and tests that only fail together with others.
