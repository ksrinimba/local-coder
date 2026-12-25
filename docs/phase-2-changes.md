# Phase 2 design spec: Debug, then Add feature

Date: 2026-12-23. Status: draft for review.
Background: [proposal.md](proposal.md), [phase-1-foundation.md](phase-1-foundation.md)

## Goal

Pick a failing test, and get a small fix that has already passed the tests, shown as a diff. Nothing in
the project changes until you accept it. Adding features then uses the same parts.

**Principle:** Python finds the relevant code, makes the edits, runs the tests and decides whether a
fix works. The model only proposes the change.

**In scope:** running tests, edits, diffs, undo, Debug, Add feature.

**Out of scope:** new projects, refactoring, installing packages, any git command that changes
something, test runners other than `pytest`, systems other than macOS.

## What was measured

`flint` got eight bugs, one at a time, planted in scratch copies of `mini-coding-agent`. The prompt
held one failing test, its output and the code that the test ran. A fix counts only if all tests pass.

| Thinking limit | Edit as search/replace | Edit as whole function |
|---|---|---|
| 512 | 6 of 8, 14-18 s | 6 of 8, 16-24 s |
| 2,048 | 7 of 8, 15-50 s | 7 of 8, 20-56 s, once 264 s |

- **The edit format does not affect success.** Search/replace is faster and can change any line.
- **All 32 replies could be applied.** The failures were wrong or empty fixes, not
  broken edits.
- **All tests must run.** One wrong fix passed the test that the model was shown, but another test that
  the bug had broken still failed.
- **Showing the model its failed fix did not help.** It rescued neither of the two failed bugs, and
  for one it proposed the same change again. Starting afresh with more thinking fixed one of them.

**With the finished workflow (step 3):** 8 of 8 at the first try, in 15-19 s each, once per bug. The
prompt differs a little from the one above, but one run is too few to say that this is why, and the
second try has not been needed with a real model yet.

This is a small set of one-line bugs in one file, tried once each. Real bugs will be harder. The
benchmark below shows that these numbers do not hold for harder bugs.

### Benchmark with realistic bugs (step 5)

`benchmark/` plants 22 bugs in six projects: 3 wrong lines, 15 with lines missing, and 4 where two
functions are wrong. 17 are in popular libraries, which a model may know, and 5 in code it cannot have
seen. "Right" is judged by reading the fixes, because a wrong fix can pass the tests.

| `flint` | Passed the check | Right |
|---|---|---|
| Normal workflow (512, then 2,048) | 7 of 22 | 5 of 22 |
| Shown only the faulty functions | 3 of 21 | 0 of 21 |
| One try without a thinking limit, 14 bugs | 3 of 14 | 2 of 14 |
| The same 14 bugs in the normal workflow | 6 of 14 | 4 of 14 |

- **The model is the limit**, more than the choice of code or the thinking limit. Without a limit, 9 of
  14 tries used all 8,192 output tokens for thinking, at about 4 minutes each.
- **Results vary.** Bugs fixed in one run failed in another, so small differences mean nothing.
- **Other failing tests matter.** Two of the seven fixes passed the chosen test while tests broken by the
  same bug still failed. The app now says "This works" only if all tests pass.
- **Ranking functions by logic is possible.** Functions that run in failing tests but seldom in passing
  ones: the faulty one was in the top 8 for 16 of 22 bugs. This could shorten prompts, for a model that
  can use them.
- **Writing a test from a description** worked for 6 of 12 bugs. Three tests passed despite the bug, which
  the app can notice. Three failed for a wrong reason, which only the user can.

- **`devstral-small-2-24b` is not better.** With a context of 32,768 and prompts of up to 13,107 tokens
  (40%), it passed 7 of 22 and got 3 right, in 41 minutes instead of 21. Swap reached 3.9 GB.
- **Larger prompts: no clear gain.** For the nine bugs where code was left out, `devstral` had these results.
  One fix worked only with the small prompt, and one bug failed in one run and passed in another with the
  same prompt size, so a difference this small may be chance.

| Prompt limit, same nine bugs | Passed the check | Right | Average time |
|---|---|---|---|
| 6,553 tokens | 2 | 0 | 119 s |
| 13,107 tokens | 4 | 1 | 176 s |
| `flint`, 12,000 tokens | 2 | 1 | 71 s |

- **Two smaller models did worse** on six bugs with short prompts, all with a context of 32,768. None got
  enough right to be worth running all 22.
- **`FrogMini-14B`** (Microsoft, trained to fix bugs in many steps) does not suit our single reply. In five
  of the six it kept writing one proposal after another until it reached 8,192 tokens, about 10 minutes for
  each try. An agent that lets it run tools might do better; that was not tested.

| Same six bugs | Passed the check | Right | Time for all six |
|---|---|---|---|
| `flint` | 3 | 2 | 4.5 min |
| `devstral-small-2-24b` | 1 | 0 | 7 min |
| `qwen2.5-coder-14b` | 1 | 0 | 3.5 min |
| `FrogMini-14B`, 4-bit | 0 | 0 | 98 min |

- **Real values from the failing run did not help `flint`.** A trace recorded arguments, changed variables
  and results, in at most 4,000 tokens. They took space from the code, because the prompt kept its size.
- **Working in steps did not clearly help either.** The model could look at code, run Python, edit and see
  the test results. It fixed some other bugs, but not more of them.

| `flint`, all 22 bugs | Passed the check | Right | Time |
|---|---|---|---|
| One reply (the normal workflow) | 7 | 5 | 21 min |
| One reply, with values | 5 | 1 | 28 min |
| In steps | 8 | 5 | 44 min |
| In steps, with values | 7 | 5 | 51 min |

- **`qwen3-14b` (4-bit) is not better.** Its thinking can be limited or turned off, but it writes about 16
  tokens/s, against 52 for `flint`. It ran only the six short bugs.

| `qwen3-14b`, same six bugs | Passed the check | Right | Time |
|---|---|---|---|
| Normal workflow, 512 then 2,048 | 1 | 0 | 19 min |
| Normal workflow, thinking off | 0 | 0 | 3 min |
| With values, 512 then 2,048 | 2 | 1 | 14 min |
| With values, thinking off, one try | 0 | 0 | 2.5 min |
| In steps, with values | 1 | 0 | 42 min |

Each number is from a single run. The scripts for values and steps were experiments, kept
in `benchmark/experiments/`.

## User flow

```
Goal      Understand / Fix a failing test / Add a feature
Tests     Confirm the test command, once for each project
Pick      Run the tests, then choose a failure
Work      Find code -> propose -> run in a copy, with progress
Result    Cause, diff and test results
Next      Apply / Try again with more thinking / Tell it what is wrong / Show what was sent / Discard
Applied   Fix another / Undo / Done
```

"Try again" raises the thinking limit from 512 to 2,048, and then removes it. A remark is sent with the
proposal that it is about, and earlier remarks are kept. A proposal that works stays available if a later
one does not. The main menu offers Undo as long as the changed files were not edited since. Fixes are not
part of the saved conversation, so follow-up questions do not know about them.

If no test fails, it says so. Bugs without a failing test come later: see "Open question".

## Keeping the project safe

1. **Work in a copy.** Fixes are made and tested in a temporary copy, which includes uncommitted work.
   It holds the files git lists (tracked, plus untracked and not ignored), or the whole folder
   without environments and caches if there is no git.
2. **Confine the tests.** Running tests runs project code, and code the model just wrote. On macOS,
   `sandbox-exec` lets it write only to the copy and a temporary folder, and blocks the network. This
   was checked here: 19 tests passed at normal speed, and a write elsewhere and a connection
   were refused. Tests also cannot start apps or background jobs, control other apps, or stop
   programs that they did not start, because whatever runs those is not confined. Apple calls the tool
   deprecated, so it is tested at the start of each session. If it fails, every diff needs approval
   before it is run.
3. **Apply only on approval.** Each file must still be as it was when copied, otherwise nothing is
   applied. Files are replaced one by one, and all are restored if one fails. Only edits that the app
   made are applied, never files that the tests wrote in the copy.
4. **Undo.** The original files are kept in `~/.local-coder/changes/` (private, like sessions), as
   plain files that can also be copied back by hand. They are saved before the project is touched, so
   Undo also works after a crash. It refuses if a file has changed since.
5. **Never:** commit, install packages, edit outside the project, or take the test command from the
   project without asking.

The confined code can still read your files. It cannot send them anywhere, but the test output goes to
the model, which runs on this machine.

**Does the copy behave like the project?** The chosen test must fail in the copy in the same way. If it
does not, for example because it needs an ignored file or a local server, the app says so and
stops. It also checks that the tests import the copy, since an installed package can point back to the
original folder. This happens with `local-coder` itself, which is installed with `pip install -e`: in
a copy, its tests passed while testing the original code. Putting the copy's source folders in
`PYTHONPATH` fixes it, so tests are always run that way.

## Running tests

- **Command:** the project's own Python (`.venv` or `venv`, otherwise ask) with `-m pytest`. It is shown,
  confirmed, and saved in `~/.local-coder/`, never in the project. Without an environment in the
  project, it suggests the Python that runs local-coder. `--test-python PATH` changes it.
- **Limits:** a time limit (default 120 seconds) that stops the whole process group, and a cap on output.
- **Results** come from our own pytest plugin, not from reading pytest's text. JUnit reports, the first
  idea, do not keep the exact test names that are needed to run a test again.
- **Incomplete runs** never count as working: a timeout, a crash, tests that disappeared, or tests that
  imported the original code.
- **Already failing tests** are recorded first. A fix works if the chosen test passes and no test that
  passed before now fails. Other tests that still fail are listed, as they may have the same cause.

## Debug workflow

1. Run the chosen test alone, recording which project functions it runs. A small pytest plugin does
   this with `sys.setprofile`. Code run in other processes is missed.
2. Build the prompt: the test and its helpers, the output, then the functions that ran, closest to the
   failure first. Code that does not fit is outlined, as in phase 1. The graph adds what the trace
   cannot see: constants, and classes without an `__init__`, such as dataclasses.
3. Ask for the cause in one sentence, and the edits, with a thinking limit of 512.
4. Check the edits, then run the chosen test, then all tests.
5. If that fails, start afresh once with a limit of 2,048, without mentioning the first fix.
6. If that fails too, show the better attempt, clearly marked as **not working**. It cannot be applied.
   The user can add a hint, which usually says more than another automatic try.

**Edits** are search/replace blocks. Each search text must occur exactly once in the file, and the
result must parse. The model does not name the file, so the search text must be unique in all files it
was shown. Edits to tests are refused in Debug, so a test cannot be "fixed" by weakening it.

**Not possible yet:** test files that cannot be imported, because no function runs, and tests that only
fail together with other tests. The app says so and stops.

## Add feature workflow

Built after the benchmark, and not measured yet.

1. **Ask:** what should it do, where (picked from the code graph), and an example of its use.
2. **Plan:** the model lists the functions to add or change, and the user edits or approves the list.
3. **Test first:** the model writes a test from the example, and the user approves it. This makes
   "done" checkable, and the rest is then the Debug workflow with a test that fails.
4. **Write:** one function at a time, with the graph adding the callers.

## Structure

```
workspace_copy.py    the copy, applying changes, undo
fixing.py            the --fix and --undo commands: ask, show, apply
repair.py            the same in the interview, with several tries
prompts.py           menus and questions in the terminal
testing.py           run pytest, confined, and read the results
trace_plugin/        the pytest plugin that records which functions ran
edits.py             read and check search/replace blocks, make diffs
workflows/debug.py   the Debug workflow
workflows/feature.py the Add feature workflow
```

## Configuration

```toml
[changes]
test_timeout_seconds = 120
first_thinking_tokens = 512
second_thinking_tokens = 2048
max_prompt_tokens = 12000
```

A separate model for writing code is possible later, but only one large model fits in memory. The
benchmark decides whether switching is worth it.

## Build steps

1. Copy, apply and undo, without a model. *(built: `workspace_copy.py`)*
2. Run tests confined, read the results, and record which functions ran. *(built: `testing.py`)*
3. Edits and the Debug workflow as `local-coder --fix TEST`, and `--undo`. *(built)*
4. Debug in the interview. *(built)*
5. Benchmark: 22 bugs in several projects, some spanning functions. Run it again for each change
   of prompt or model. *(built: `benchmark/run.py`; done for `flint` and `devstral`, and six bugs
   for three smaller models)*
6. Add feature. *(not started; the project is suspended, see [Status](status.md))*

Each step ends with tests, and stops for review.

## Done when

- [ ] The project is unchanged, byte for byte, until Apply, and again after Undo.
- [ ] A test that tries to write outside the copy, or to use the network, cannot.
- [ ] A fix that breaks another test is never shown as working.
- [ ] Ctrl-C at any point leaves no changed files, running tests or temporary copies.
- [ ] The benchmark results are recorded here, including the failures.

## Decisions

- Fixes run in the confined copy before the user sees them (2026-12-23). If the tests cannot be
  confined, every diff needs approval first.
- Debug starts with failing tests only (2026-12-23).

## TODO for later

- **Where and how tests run** should be configurable: the folder for copies and temporary files, and how
  the tests are run. Now it is always the system's temporary folder, and the project's own Python.
- **Which endpoints tests may call** should be configurable, such as a database on this machine. Now
  the network is blocked completely. As with the test command, these settings must come from the
  user's own configuration, never from the project.

## Open question

**Bugs without a failing test.** Should the app write a test that reproduces a traceback or a described
problem, and ask you to approve it? This fits the design, but `flint` does not write such tests
well enough yet: half of them were right, see the benchmark.
