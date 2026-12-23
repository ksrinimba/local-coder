# Proposal: an interview-driven local Python coding agent

Date: 2026-12-22. Status: proposal, for reference.
Phase 1 spec: [phase-1-foundation.md](phase-1-foundation.md)

## Objective

A coding agent for Python projects that runs on a small model served locally by
LM Studio or Ollama. It starts from `mini-coding-agent`, but replaces the free-form
chat with a guided, interview-style CLI.

## Main idea

The interview is the agent's planner, not just a nicer front end. Small models are weak
at working out vague intent and planning many steps, but decent at narrow, well-specified
tasks. Each answer removes a decision the model would otherwise have to make. Python code
then runs the workflow, and the model only fills in the hard parts.

## Interview flow

```
1. Project     Resume last session / Existing project / New project
2. Goal        Understand / Debug / Add feature / Write tests / Refactor / Review changes
3. Specifics   2-4 questions, depending on the goal
4. Brief       "Here's what I'll do" -> Go / Edit / Cancel
5. Work        Live progress; approve each change as a diff
6. Result      Tests and summary -> Accept / Revise / Undo / Next task
```

| Goal | Questions | Workflow |
|---|---|---|
| Understand | Whole project, file or function? Overview or a specific question? | Query code graph -> explain (read-only) |
| Debug | Traceback, failing test or wrong behavior? How do I reproduce it? | Reproduce -> locate -> hypothesis -> patch -> rerun |
| Add feature | What should it do? Where? What does "done" look like? | Find files -> plan -> user approves -> edit -> test |
| Write tests | Which target? Happy path, edge cases or both? | Read target -> write tests -> run -> repair |
| Refactor | Which target? What is the aim? | Run tests first -> edit -> rerun tests |
| Review changes | Uncommitted or branch? | Read diff -> findings (read-only) |
| New project | Script, CLI, API or library? Name? Dependencies? First feature? | Template scaffold -> Add feature |

- **Menus:** fixed questions, with choices filled in from the project (real files, failing
  tests). The model asks at most one or two follow-ups, when something is ambiguous.
- **Free text:** kept for descriptions, plus an "Other / ask a question" option.

## What to keep and change from mini-coding-agent

**Keep:** workspace snapshot, path sandboxing, tool validation, approvals, sessions, and the
fake model client for tests.

**Change:**

1. **Context handling (most important).** `history_text()` shows the model only the first 900
   characters of any tool result, even a file it just read. Once history passes 12,000
   characters, `clip()` keeps the start, so the newest entries are cut.
2. **Limits.** 512 output tokens can cut off file writes, and 6 steps is tight for debugging.
   Set both per workflow.
3. **Model connection.** Only Ollama's `/api/generate` is supported. Use LM Studio's
   OpenAI-compatible chat API, with structured output. Server and model come from a config file.
4. **Tools per workflow.** "Understand" should not even see write tools.
5. **Python awareness.** A code graph in SQLite, built with `ast` and `jedi`, a syntax check after every edit, and
   `pytest`/`ruff` results fed back automatically.
6. **Safety.** Diffs instead of raw JSON approvals, and a checkpoint before edits so Undo works.

**Drop at first:** delegation. It adds model calls and complexity for little gain here.

## Setup

- **Machine:** Apple M6, 24 GB memory.
- **Models:** start with Qwen2.5-Coder 14B (8.3 GB). Compare with Gemma 4 E4B (9 GB) and
  Qwen3.8 27B (16 GB, a tight fit). Choose using a small benchmark, not reputation.
- **Backend:** LM Studio only for now; Ollama may be added later.
- **Python:** only 3.9.6 was found, so a newer version is needed. `uv` is an easy way to get one.
- **Libraries:** `questionary` for menus, `rich` for diffs and progress.

## Build order

1. **Foundation:** config, model connection, code graph, context fixes, and the interview with
   Understand.
2. **Debug:** adds edits, diffs, undo and test runs.
3. **Benchmark:** 10-15 small tasks to compare models and prompts.
4. **Add feature** and **Write tests**, then **New project**.
5. **Refactor** and **Review changes**.

The code is a small package in `local-coder`. `mini-coding-agent` stays untouched as a reference.

## Working assumptions (not yet confirmed)

1. After a task, return to a menu that includes "follow-up on this result".
2. Approve the plan and each diff; tests run automatically once the test command is confirmed.
3. The tool is mainly for personal use.
