# usage: six.sh MODEL BUG...   MODEL must be loaded
B=$HOME/dev/local-coder/.benchmark; M=$1; shift
sed "s|^name = \"flint\"|name = \"$M\"|" ~/.local-coder/config.toml > $B/model.toml; grep '^name' $B/model.toml
$HOME/dev/local-coder/.venv/bin/python $HOME/dev/local-coder/benchmark/run.py --cache $B/cache --config $B/model.toml "$@" 2>/dev/null & P=$!; MAX=0
while kill -0 $P 2>/dev/null; do S=$(sysctl -n vm.swapusage | sed 's/.*used = \([0-9]*\).*/\1/'); [ $S -gt $MAX ] && MAX=$S
 if [ $S -gt 6000 ]; then echo "STOPPED: swap $S MB"; kill $P; exit 1; fi; sleep 3; done
echo "highest swap $MAX MB"
