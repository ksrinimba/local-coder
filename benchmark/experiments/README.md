# Experiments

Quick scripts behind the results in the [phase 2 spec](../../docs/phase-2-changes.md), kept for reference.
They are not part of `local-coder`: they are untidy, have no tests, and are not checked by `ruff`.

They expect the project in `~/dev/local-coder`, and should run with its `.venv/bin/python`. `CACHE` is a
folder for downloads and results, such as `.benchmark/cache`, which git ignores. `CONFIG` is a
`local-coder` config file that names the loaded model.

| Script | What it does |
|---|---|
| `one.py CACHE CONFIG OUTNAME [BUG...]` | One reply, with real values in the prompt |
| `agent.py CACHE CONFIG SECONDS OUTNAME [BUG...]` | Works in steps, with tools. Set `VALUES=1` to add real values |
| `agent1.py` | The first version of `agent.py` |
| `values.py`, `plug-values/`, `tryvalues.py` | Record real values from a failing test, and try that without a model |
| `judge.py CACHE RESULTFILE...` | Applies the passing fixes again and prints them, to judge if they are right |
| `compare.py` | Compares some of those fixes with the correct code on more inputs. Needs the folders from `judge.py` |
| `sum.py`, `log.py`, `peek.py` | Show results, and what the model was sent |
| `spectrum.py`, `plug/`, `hints.py` | Find suspicious functions and code by logic |
| `diag.py`, `nolimit.py` | Only the faulty code in the prompt, tests from a description, no thinking limit |
| `six.sh`, `devstral.sh` | Run the benchmark with another model, and watch swap. `devstral.sh` needs its own config files |
| `speed.py`, `speed2.py`, `think.py` | Speed of a model, and whether its thinking can be limited |
| `get.py`, `base.py`, `splits.py` | Small helpers used while choosing the bugs |
