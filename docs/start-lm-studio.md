# Start LM Studio after a reboot

For a Mac with `flint` as the model and the server on port 1235. LM Studio's app is called **Bionic**
in the Applications folder and in Activity Monitor.

## 1. Turn off saved prompts

Do this **before** LM Studio opens, because it only reads the setting when it starts:

```bash
launchctl setenv LLAMA_ARG_CACHE_RAM 0
```

If LM Studio opened by itself at login, quit it completely, run the command, and continue.

Without this, llama.cpp keeps up to 8 GB of recent prompts in memory and the Mac starts swapping. The
setting is lost at every restart.

## 2. Open LM Studio and start the server

```bash
open -a Bionic
lms server start --port 1235
```

The port must match `server.base_url` in `~/.local-coder/config.toml`. `lms server status` shows
whether the server is already running, and on which port.

## 3. Load the models

```bash
lms ps
```

If `flint` is already listed with another context than 32768, run `lms unload flint` first. Then:

```bash
lms load flint -c 32768
lms load text-embedding-nomic-embed-text-v1.5
```

The second model is small (84 MB). It lets local-coder search by meaning and suggest readings for
unusual questions.

## 4. Check

```bash
lms ps
~/dev/local-coder/.venv/bin/local-coder --check
```

`lms ps` should list both models, with a context of 32768 for `flint`. `--check` should show:

```
Server   ok      http://127.0.0.1:1235/v1
Model    ok      flint
Context  32,768 tokens (from LM Studio)
Output   8,192 tokens at most
Thinking 512 tokens at most
```

To confirm that step 1 worked, run this once `flint` is loaded. It should print
`LLAMA_ARG_CACHE_RAM=0`:

```bash
ps eww -p "$(pgrep -x llama-server)" | tr ' ' '\n' | grep LLAMA_ARG_CACHE_RAM
```

## If something is wrong

| Problem | Fix |
|---|---|
| `Could not reach LM Studio` | Run `lms server start --port 1235` |
| `'flint' is not loaded` | Run `lms load flint -c 32768` |
| Context is 113,152 | Run `lms unload flint`, then load it again as in step 3 |
| `searching by words only` | Load the small search model, as in step 3 |
| `the model ignores this limit` | An LM Studio update may have dropped the thinking limit. Answers still work, but take longer |
| The last command in step 4 prints nothing | Quit LM Studio completely and start again from step 1 |
| Swap keeps growing (`sysctl vm.swapusage`) | Do the same, and check the context of `flint` |

To go back to LM Studio's normal behaviour, run `launchctl unsetenv LLAMA_ARG_CACHE_RAM` and reopen it.
