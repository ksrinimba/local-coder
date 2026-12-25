# Status: suspended on 2026-12-25

`local-coder` is an interview-style command line tool for Python projects. It uses a small model that runs
locally in LM Studio. When work stopped, the local models did not fix bugs reliably enough.

## What works

- **Understand (phase 1, complete).** A graph of the project's code answers questions such as "who calls
  this?" by logic. The model is used only if nothing matches or the user asks for it.
- **Debug (phase 2, steps 1-5, built).** Pick a failing test, let the model propose a fix, test it in a
  confined copy, then apply it or not, and undo it later. The process works; the fixes are often wrong.
- **A benchmark** of 22 bugs in six projects: `benchmark/run.py`. The scripts for the experiments below are
  in [`benchmark/experiments/`](../benchmark/experiments/README.md).

**Not started:** Add feature (phase 2, step 6).

## What we learned about fixing

`flint` got about 5 of 22 bugs right, and nothing we tried raised that:

| Tried | Result |
|---|---|
| Other models: `devstral-small-2-24b`, `qwen2.5-coder-14b`, `FrogMini-14B`, `qwen3-14b` | None better. Only `devstral` ran all 22: 3 right |
| Larger context and prompts (`devstral`) | No clear gain |
| No thinking limit | No gain, and about 4 minutes for many tries |
| Only the faulty functions in the prompt | 0 of 21 right |
| Real values from the failing run | 1 of 22 right in one reply, 5 of 22 in steps |
| Working in steps, with tools | 5 of 22 right, in twice the time |

- **The model seems to be the limit**, not the prompt.
- **Passing the tests does not make a fix right.** In the four `flint` runs of all 22 bugs, 27 fixes passed
  the check and 16 were right.
- Each result is from one run, so a difference of one or two bugs may be chance.

Details are in the [phase 2 spec](phase-2-changes.md).

## Where to start again

1. **Try newer local models first.** Run the benchmark with each. Six bugs show quickly whether all 22 are
   worth running.
2. **Make Debug useful without a right fix.** Show the functions most likely to be at fault, with the
   recorded values. The faulty one was in the top 8 for 16 of 22 bugs. This needs no model.
3. **Say it more carefully when a fix passes:** "the tests pass, but check this fix", not "This works".
4. **Let the user point at the cause**, and the model write the change. Not tested.
5. **An external API as a fallback.** Only an idea: no test was approved, and nothing was sent. It would be
   off by default, show what is sent and what it can cost, and ask each time.

Items 2-5 are suggestions, not decisions. The phase 2 spec also has a TODO list and an open question.

## To run it again

1. Follow [Start LM Studio](start-lm-studio.md), with `flint` and a context of 32,768.
2. Run `local-coder --check`.
