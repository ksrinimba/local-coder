B=$HOME/dev/local-coder/.benchmark
R="$HOME/dev/local-coder/.venv/bin/python $HOME/dev/local-coder/benchmark/run.py --cache $B/cache"
BIG="attempts colored-decimals thousands-as-float loop-not-remembered comment-eats-newline between-and-splits indent-ignores-width src-folder-in-names transaction-as-block"
REST="copy-shares-sizes evicts-own-key exponent-digits aligned-range-too-long wrong-line-ends touch-missing-key empty-link-stays broken-back-link evicted-value-stays indexes-after-removal sizes-and-links mode-and-folders attempts-and-tags"
run() { echo "=== $1"; shift; "$@" 2>/dev/null & P=$!
  while kill -0 $P 2>/dev/null; do
    S=$(sysctl -n vm.swapusage | sed 's/.*used = \([0-9]*\).*/\1/')
    [ "$S" -gt "${MAX:-0}" ] && MAX=$S
    if [ "$S" -gt 6000 ]; then echo "STOPPED: swap $S MB"; kill $P; exit 1; fi
    sleep 5
  done; wait $P; echo "exit $? highest swap so far $MAX MB"; }
run "large prompts, nine bugs" $R --config $B/devstral-large.toml $BIG
run "small prompts, same nine" $R --config $B/devstral-small.toml $BIG
run "other 13, everything fits" $R --config $B/devstral-large.toml $REST
