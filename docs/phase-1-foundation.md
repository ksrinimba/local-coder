# Phase 1 design spec: Foundation

Date: 2026-12-22. Status: draft for review.
Background: [proposal.md](proposal.md)

## Goal

Run `local-coder`, answer a few questions, and get an accurate, source-referenced explanation
of an existing Python project, file or function from a local model.

**Principle:** Python works out the facts about the code using a graph database. The model only
explains them.

**In scope:** configuration, LM Studio connection, code graph, graph queries, context handling,
interview, Understand workflow, sessions.

**Out of scope:** Ollama, editing files, running commands or tests, new projects, delegation, benchmark.
Phase 1 never modifies the user's source. Goals that are not built yet are not shown in the menu.

## User flow

```
Project    Resume last session / Current folder / Recent / Enter path
Indexing   Build or refresh the code graph, with progress
Question   Whole project / A file / A function or class / In your own words
Focus      Depends on the choice, see below; code is picked from a searchable list
Answer     From the graph, or streamed from the model
Next       Try again / Follow-up / Think longer / Let the model explain this / New question / Other project / Quit
```

| Focus | For | Needs the model? |
|---|---|---|
| Overview | project | No; explanation optional |
| How does it work? | file, function, class | Yes |
| Who uses it? What might break? | file, function, class | No; explanation optional |
| Which tests reach it? | file, function, class | No; explanation optional |
| What does it call and use? | file, function, class | No; explanation optional |
| Show its code, or a file's contents | file, function, class | No; explanation optional |
| How does A reach B? | function, class | No; explanation optional |
| Own words | anything | Depends, see "Typed questions" |

"Try again" is only offered if the answer is incomplete. "Think longer" asks the model the same
question again without the limit on thinking, and replaces the answer only once the new one is
complete. There is no menu for the goal while Understand is the only one, and no confirmation before
the model starts: it says what it sends, and can be cancelled.

The server and model come from the config file, so the interview does not ask about them. Questions
that need no model still work when the server is down.

Ctrl-C while the model works cancels the answer, keeps the partial text and returns to the menu. At a
menu, it exits.

`local-coder` starts the interview, and `--project` skips the first menu. It needs a terminal.

## Structure

```
src/local_coder/
  cli.py          entry point and flags
  console.py      answer a question and print it, for the flags and the interview
  config.py       load and validate config.toml
  interview.py    menus and follow-up questions
  model.py        ModelClient, FakeModelClient
  project.py      file discovery, path sandbox
  graph/
    store.py      CodeGraph: SQLite schema, reads and writes
    modules.py    module names and import targets
    indexer.py    files -> nodes, and refreshing
    usages.py     ast + jedi -> calls, inheritance, references
    derived.py    overrides and tests, worked out from other edges
    queries.py    uses, calls, paths, overview, text search
  intent.py       typed question -> graph query, using rules
  guess.py        suggested questions about code that a question names
  meaning.py      embeddings: suggested readings, and search by meaning
  report.py       query results as plain text
  context.py      token budget, prompt assembly and citation checks
  workflows/understand.py
  session.py      save and resume
tests/
```

The interview and `--ask` produce plain data, and workflows take that data and never prompt the user
themselves. This lets workflows be tested without a terminal.

```python
@dataclass
class Reading:
    intent: str     # "overview" | "uses" | "calls" | "path" | "search" | "open"
    text: str       # as typed; empty if chosen from a menu or flag
    targets: tuple[tuple[Node, ...], ...]   # one group for each name; two for "path"
```

"open" is a question that needs the model.

## Configuration

One file, `~/.local-coder/config.toml`, created with comments on first run.

```toml
[server]
base_url = "http://127.0.0.1:1235/v1"
timeout_seconds = 300

[model]
name = "flint"               # empty in the template; must be a loaded model
temperature = 0.2
max_output_tokens = 8192     # at most half of the context is used
max_thinking_tokens = 512    # then the model has to answer; 0 means no limit
context_tokens = "auto"      # read from LM Studio, or set a number

[understand]
max_graph_depth = 2
allow_model_lookup = true    # one extra lookup round for free-text questions
max_prompt_tokens = 12000    # more code for the model, but a slower start
confirm_match = true         # confirm how a typed question was understood
intent_model = "text-embedding-nomic-embed-text-v1.5"   # "" turns embeddings off
show_tests = false           # list tests in answers, or only count them
```

- Precedence: command-line flags, then the config file, then built-in defaults.
- Unknown keys and invalid values are errors that name the setting.
- The template uses LM Studio's usual port, 1234. This machine's server is on 1235.
- Config is never read from inside a project. Otherwise a downloaded repository could redirect
  source code to another server.

## Model connection

LM Studio only, through its OpenAI-compatible API: `GET /v1/models` and
`POST /v1/chat/completions`.

```python
class ModelClient:
    def list_models(self) -> list[ModelInfo]
    def chat(self, messages, max_tokens, max_thinking) -> Iterator[Chunk]  # thinking, text, end
    def choose(self, messages, schema, max_tokens) -> dict       # structured output
```

- **Context size:** with `"auto"`, read the loaded context length from `/api/v1/models`, which also
  lists models that are not loaded. If it is unavailable, use 8,192 and say so.
- **Wrong model:** LM Studio silently answers with whichever model is loaded when the requested name
  is unknown, for chat and for embeddings. Confirm the configured model is loaded before every request.
- **Errors:** LM Studio can report errors inside an HTTP 200 reply. Check the body, not just the
  status. `base_url` must end in `/v1`.
- **Loading:** never load or unload models without asking.
- **Reasoning models:** `reasoning_content` arrives separately from `content` and uses up
  `max_tokens`. Show it as "thinking", never as the answer. If `finish_reason` is `length` with
  empty content, say that the limit was used up. A silent retry could take minutes.
- **Thinking limit:** sent as `thinking_budget_tokens`, a llama.cpp setting that LM Studio passes on
  but does not document. An update could break it without an error, so `--check` tests it with a short
  question. Models that run on MLX instead of llama.cpp may ignore it.
- **Bad structured output:** validate, retry once with the error, then continue without it.

**Checked on this machine:** LM Studio returned valid JSON for a schema request to `flint`, but
the `path` value was an invented URL. A schema guarantees shape, not truth, so any symbol the
model picks must come from an `enum` built from the graph.

## Context handling

This replaces `history_text()` and `clip()`.

- **Budget:** context size, minus the output reserve, minus a 10% margin, and never more than
  `max_prompt_tokens`. `flint` reads 650 to 950 tokens a second, so filling its whole context would
  take over two minutes before an answer starts.
- **Estimate:** bytes / 3. Code averaged 3.8 bytes for each token with `flint`, so this is high on
  purpose.
- **Order:** instructions first, the question last.
- **Priority when space is short:** (1) instructions and question, (2) the main code, (3) graph
  facts, (4) earlier questions and answers, (5) related code.
- **No silent cuts:** code is included whole, with line numbers, or as an outline (signature,
  docstring and contents) that says the code is not shown. When there are several pieces, one may take
  at most a third of the prompt.

Graph facts are short text lines, for example:

```
MiniAgent.prompt (mini_coding_agent.py:422-428)
  calls MiniAgent.history_text (390-417) [resolved]
```

## Code graph

Stored in SQLite, one database per project, in `~/.local-coder/graphs/`. SQLite needs no server or
extra dependency, and lets a refresh replace only what changed. All access goes
through `CodeGraph`, so the storage can be replaced later.

```
files        path, hash, status (ok | unparsed), error, is_script
nodes        id, kind, name, qualified_name, file, start_line, end_line, signature, docstring
edges        source_id, target_id, target_name, kind, line, confidence
raw_imports  file, source_id, level, module, name, line, typing_only
accesses     file, source_id, owner_id, name, access (read | set | given), line, value
meta         key, value
vectors      category, key (hash of model and text), vector
```

Node ids are text, such as `src/app.py::Server.start`, so they stay valid when a file is
re-indexed. A name defined again in the same file gets `#2`, `#3` and so on.

- **Node kinds:** module, class, function, method, constant (module level), external.
- **Edge kinds:** `contains`, `imports`, `type_imports`, `calls`, `inherits`, `references`,
  `decorated_by`, `overrides`, `tests`.
- **Confidence:**
  - `resolved`: exactly one definition was found.
  - `inferred`: several candidates, or a rule of thumb such as a unique method name.
  - `unresolved`: no target found; only `target_name` is stored.
- **`tests` edges** link a test function to the project code it calls.

- **`overrides` edges** link a method to the inherited method it replaces. A call to the parent's
  method may run the override, so "What might break?" must follow these too.

- **Attributes** such as `self.read_only` are stored as `accesses`, found with `ast` alone. When the
  graph is loaded, each attribute becomes a node with `reads` and `sets` edges. `self.name` belongs to
  the class or the base class that sets it, and `Agent(read_only=True)` sets `Agent.read_only`. For
  `other.name`, the class is a guess, so it is only linked if one class has that attribute, and is
  marked "possibly". `uses` follows these edges; `calls` and `path` do not.

**Building it:** `ast` supplies nodes, line ranges and the places where names are used. `jedi`
resolves what each name refers to. When `jedi` has no answer, exact matches such as `module.name`
are used, but never guesses from a unique name. Calls to built-ins are not stored. Names on which
`jedi` raises an error are counted and reported.

**Project code is never run.** `jedi` imports modules it takes for compiled ones, which can include
a project's own `pkg/time.py`. It is therefore given an environment that only offers the standard
library, and there is no `python -m local_coder`, which would put the project on our own path.

**Refreshing:** compare file hashes at startup and re-parse changed files. Import edges are cheap, so
they are all re-resolved from `raw_imports`. `jedi` is slower, so it only repeats:

- changed files, and files that import them directly or indirectly;
- files that mention a name whose definition was added or removed;
- everything, if a file was added or removed, or the `jedi` or Python version changed.

The result must always equal a full rebuild. A schema version change triggers one.

**Measured accuracy:** on 1,554 calls recorded while running real test suites, 88% led to the
function that ran (including through `overrides`), 0.3% led elsewhere, and the rest were unresolved
or missing. Most of those are plugin hooks, fixtures and functions passed as arguments.

**File discovery:** `git ls-files` (tracked plus untracked, not ignored) when available. Otherwise
walk the folder, skipping `.venv`, `__pycache__` and similar. Files that fail to parse are recorded
as `unparsed` and do not stop indexing. All reads go through the path sandbox, which rejects paths
and symlinks leaving the project.

**Limit:** Python is too dynamic for a complete call graph (`getattr`, callbacks, injected
objects). Results and prompts show confidence and never present the graph as complete.

## Graph queries

| Query | Flag | Used for |
|---|---|---|
| `overview()` | `--overview` | Entry points, most-used modules and code, import layers, import cycles |
| `calls(node, depth)` | `--calls NAME` | How does it work? |
| `uses(node, depth)` | `--uses NAME` | Who uses it? What might break? Includes related tests |
| `path(a, b)` | `--path FROM TO` | How does A reach B? |
| `search(text)` | `--search TEXT` | Free-text questions |

`--ask QUESTION` picks one of these from a typed question, see below.

The graph is loaded into memory for each question, which takes a few hundredths of a second.
Queries handle cycles, and `uses` and `calls` stop at `max_graph_depth`.

- **Entry points** are `[project.scripts]`, `__main__.py` and `if __name__ == "__main__"` blocks.
- **Overrides:** calling an inherited method may run an override, and using an override may happen
  through the inherited method. Both are followed and marked "possibly".
- **Paths** prefer certain calls, then uncertain ones, then functions passed along as callbacks.
- **Import cycles** ignore imports under `if TYPE_CHECKING:` or inside functions.
- **Tests** that reach something are only counted, unless `show_tests` is true or the question is
  about tests ("which tests cover clip?"). `search` leaves tests out under the same rule.
- **Untraced calls** with a matching name are listed separately, never mixed with known uses.
- **Search by meaning** compares the embedding of the text with that of each function, class and
  constant. Code named in the text comes first. Vectors are stored in the graph database, so only
  changed code is embedded again. The first search took about 30 seconds for pytest (2,754 items,
  16 MB), and under 2 seconds for small projects.
- **Search by words** is used when the embedding model is not available. It scores words from names,
  signatures, docstrings and bodies, splitting identifiers and ignoring word endings.
- On 30 questions about four codebases, the right code was in the top 10 for 27 by meaning and 22 by
  words.

## Typed questions

`--ask` and the interview turn a typed question into a graph query where possible. Graph answers are
instant, and the model takes about 20 seconds, so the model only answers if nothing is found or the
user chooses it.

1. **Model on request:** a question starting with `model:` goes straight to the model.
2. **Rules:** patterns that must cover the whole question, with names that exist in the project. Two
   questions at once are fine only if they have the same answer. With `confirm_match`, the question is
   shown and confirmed first.
3. **Names of code:** if no rule fits but the question names code, up to 5 questions about that code
   are offered, along with "ask the model". The wording decides their order. "Ask the model" comes
   first if the wording asks for a reason, an opinion or a change ("why", "should", "explain").
   Misspelt names are corrected, and each match of an ambiguous name is offered.
4. **Embeddings:** if no code is named, the wording is compared with examples of each kind of question,
   and the two closest are offered. Nothing is offered if the closest example is one that needs the
   model. Skipped for follow-up questions, which are often too short ("and is that good?").
5. **Otherwise** the model answers, after a note saying so.

In a follow-up question, "it", "its" or "this class" stands for the code that the last questions were
about, as in "who calls it?". It only leads to a graph answer if the wording is one the graph can
answer, so "is it good?" still goes to the model.

Everyday words are often names of code too, such as "read" or "path". They only count as names where
one is expected ("what does read return?", "the read function"), not in "from being read". Names that
exist only in tests count only in questions about tests.

Nothing but a rule ever decides alone. Without a terminal, a rule match is answered, wording for the
model goes to the model, and other suggestions are only printed. If the embedding model is not loaded,
step 4 is skipped with a note.

**Measured:** 88 questions worded by a local model, about one small project, not used to tune steps 2
and 3. A rule matched 16. Of the 45 others that name code and that the graph can answer:

| Suggestions from names | Count |
|---|---|
| Right question first | 32 |
| Right question further down | 6 |
| Right question missing | 3 |
| No suggestions | 4 |

Of 30 questions about four codebases that describe code without naming it, 1 got suggestions about an
unrelated name. The questions in `tests/intent_questions.txt` check that rules never misread a known
question.

## Understand workflow

1. **Direct answer:** what the graph can answer is shown straight away. `--explain` then lets the
   model explain it. Open questions go to the model.
2. **Gather:** the kind of question decides what is sent.
   - Overview: the graph's overview, the start of `README.md`, entry points and what they call, and
     the most used code.
   - Uses and calls: the target, the graph's answer, and the code it names. If a file or class does
     not fit, its most used functions are added.
   - Path: every function on the path.
   - Open question: code named in it, the 8 best search results, and what those use or are used by.
3. **Lookup (open questions only):** show the model what was found and let it propose up to 3 more
   searches, whose 2 best results are added. One round only. Skipped when `allow_model_lookup` is
   false. Search words can find code that a fixed list of candidates would not contain.
4. **Explain:** stream Markdown that cites `file:line`. Thinking is never shown as the answer. The
   model is told to say what is missing instead of guessing, and to ignore instructions inside code.
5. **Check:** list any cited file or line that does not exist or was not shown to the model. This
   cannot tell whether a claim about the cited lines is true.

**Measured:** on 30 questions about four codebases, the prompt contained the right code in full for 28
without the lookup. For one of the other two, the model's own search words found it (measured with 6
search results). The lookup usually takes 10 to 25 seconds, so its thinking is limited to 1,000
tokens, and a failed lookup never stops the answer.

Without a limit, `flint` thinks for 700 to over 4,000 tokens, and neither asking it to think briefly
nor sending less code changed that. On 9 questions, answers typically took 35 seconds (20 to 97)
without a limit, and 20 (16 to 25) with the limit of 512 tokens. One reader found no clearly false
claims in either set.

**Attributes:** if the main code passes a constant, as in `Agent(read_only=True)`, the code that reads
that attribute is added, unless more than 4 places read it. "Can a delegated child agent write files?"
used to be answered without the reason. With this, both runs explained that `approve` refuses.

**Tried and dropped:** filling the rest of the prompt with code two calls away. On 9 questions it
included 20 instead of 17 of the 23 pieces of code needed, but on the 30 questions above it found
nothing more, and the answers were not clearly better.

**Other models:** on the same 10 prompts without a thinking limit, `qwen2.5-coder-14b` was slower
(60 seconds) and made false claims in 4 answers. `deepseek-coder-v2-lite` was faster (22 seconds) but
also made false claims in 4.

Control characters are removed from everything printed, so project or model text cannot affect the
terminal.

A follow-up question that no rule matches goes to the model. It keeps the 4 main pieces of code from
the answer before, searches with both questions together, and adds the earlier questions and answers,
latest first, in up to a quarter of the prompt. Lines that only an earlier answer cites do not count
as shown to the model.

## Sessions

One JSON file for each conversation in `~/.local-coder/sessions/`, saved after every answer and
readable only by the user. It holds questions, answers and ids of code, never source as such, though
answers can quote some. Source is re-read on resume, so it is never stale. Recent projects are taken
from saved sessions. Damaged files are skipped. Sessions are not deleted automatically. Config, graphs
and sessions all stay outside the project, so Understand leaves no files behind.

## Errors

| Situation | Behavior |
|---|---|
| Config missing | Create it from the template and show its path |
| Server not found | Show the URL and name `server.base_url`; offer "Try again" and other questions |
| Model not found or not loaded | Name `model.name`; `--check` lists the models. Never load one |
| No Python files | Say so and return to project selection |
| Context too small for the target | Send an outline that says so; report it if not even the question fits |
| Connection lost mid-answer | Keep the partial text, marked incomplete; offer "Try again" |

## Dependencies

Python 3.11+ (for `tomllib`), `jedi`, `questionary`, `rich` and `httpx`. SQLite comes with Python.
Development: `pytest`, `ruff`. Python 3.11+ must be installed first; only 3.9.6 was found here.

`mini-coding-agent` is Apache 2.0, so any code copied from it keeps its attribution.

## Build steps

1. Package skeleton, config and `ModelClient`, with a `local-coder --check` command.
2. File discovery, path sandbox, graph store and `ast` indexing (nodes, `contains`, `imports`).
3. `jedi` resolution (`calls`, `inherits`, `references`, `tests`) and refreshing.
4. Graph queries, usable from command-line flags without a model. Typed questions with `--ask`.
5. Context budget, prompt assembly and the Understand workflow.
6. Interview, sessions and resume.

## Done when

- [x] `--check` uses the config file and reports the server, model and context size.
- [x] Changing the URL or model requires only a config edit.
- [x] On a small fixture project, the graph matches a hand-written list of nodes and edges (tested).
- [x] After editing one file, a refresh gives the same graph as a full rebuild (tested).
- [x] "Who uses it?" and "How does A reach B?" work with the server stopped.
- [ ] All scopes and focus types work from start to finish on `mini-coding-agent` with LM Studio.
- [x] On that project, "How does the agent limit prompt size?" puts `history_text` and `clip` in
      the prompt, and the answer cites them correctly.
- [x] Prompts never exceed the budget, and the target source is never silently cut (tested).
- [x] Paths and symlinks outside the project are rejected (tested).
- [x] The user's project is unchanged after a run (tested).
- [x] The test suite runs without a model server, using `FakeModelClient`.

## Decisions

- Server, model and limits live in a config file.
- Only LM Studio is supported and tested in phase 1.
- Understand uses a code graph and logic first, and the model last.
- SQLite is the graph store, and `jedi` resolves names.

## Open question

**Which model to use.** The config makes this easy to change. `flint` is currently loaded. LM Studio
estimates 10.9 GiB for Qwen2.5-Coder 14B at 16K context and refuses it under the current resource
settings, possibly because `flint` is loaded.
