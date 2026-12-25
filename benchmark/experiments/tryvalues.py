import sys; sys.path[:0]=[__import__("os").path.expanduser("~/dev/local-coder/benchmark"),__import__("os").path.expanduser("~/dev/local-coder/benchmark/experiments")]
from run import *; import values as V
from local_coder.workflows import debug as D
from local_coder.graph.store import CodeGraph
from local_coder.graph.indexer import refresh
from local_coder.graph.queries import CodeQueries
cache=Path(sys.argv[1]); prev={r["bug"]:r["test"] for r in map(json.loads,open(cache.parent/"cache/results-20261223-231032.jsonl")) if "test" in r}
for b in BUGS:
    if sys.argv[2:] and b.name not in sys.argv[2:]: continue
    root=plant(b,cache); p=Project(root); g=CodeGraph(); refresh(p,g); q=CodeQueries(g,p); how=tester(root)
    r=how.run(ProjectCopy(p).__enter__(),[prev[b.name]]) if 0 else None
    from local_coder.testing import Result
    f,ran=D.investigate(how,Result(prev[b.name],"failed"),q)
    rec=V.record(how,prev[b.name],ran); t=V.text(rec,ran,q,4000)
    print(f"##### {b.name}: {len(rec)} functions, {len(t)//3} tokens"); 
    if len(sys.argv)<6: print(t[:5000])
