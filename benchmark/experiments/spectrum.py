import sys,json,math
src=open(__import__("os").path.expanduser("~/dev/local-coder/benchmark/experiments/diag.py")).read().split("DESC={")[0]; exec(src)
from local_coder import testing as T
T.PLUGIN_FOLDER=Path(__import__("os").path.expanduser("~/dev/local-coder/benchmark/experiments/plug")); real=T._read_report; got={}
import threading as th
def rr(copy,report,*a):
    got[th.get_ident()]=json.loads((report/"spectrum.json").read_text()); return real(copy,report,*a)
T._read_report=rr
from local_coder.graph.store import CodeGraph
from local_coder.graph.indexer import refresh
from local_coder.graph.queries import CodeQueries
def one(b):
    b2=Bug(b.name+"-sp",b.project,b.kind,b.file,b.edits); root=plant(b2,cache); ref=plant(Bug(b.name+"-spr",b.project,b.kind,b.file,()),cache)
    g=CodeGraph(); p=Project(root); refresh(p,g); q=CodeQueries(g,p); bad=faulty(b,root,ref,q)
    known={(n.file,n.start_line,n.name):n for n in q.nodes.values() if n.kind in("function","method")}
    with ProjectCopy(p) as c: r=T.run_tests(c,Path(sys.executable),trace=True,timeout=60)
    sp=got[th.get_ident()]; test=prev[b.name]["test"]
    F=[x.id for x in r.failures if x.id in sp]; P=[i for i,x in r.results.items() if x.outcome=="passed" and i in sp]
    fn=lambda t:{known[tuple(x)] for x in sp[t] if tuple(x) in known and not in_test_file(x[0])}
    f=[fn(t) for t in F]; ps=[fn(t) for t in P]; cand=fn(test)
    def och(n):
        ef=sum(n in s for s in f); ep=sum(n in s for s in ps); return ef/math.sqrt(len(f)*(ef+ep)) if ef else 0
    R=sorted(cand,key=lambda n:-och(n)); rank=lambda n:(sum(och(m)>=och(n)-1e-12 for m in cand) if n in cand else None)
    return f"{b.name:24} candidates {len(cand):4} failing {len(f):3} | rank of faulty (worst case for ties): {[(n.qualified_name,rank(n)) for n in bad]}  {r.seconds:.0f}s"
from local_coder.workspace_copy import ProjectCopy
def s1(b):
    try: return one(b)
    except Exception as e: return f"{b.name} {e!r}"
with ThreadPoolExecutor(3) as ex:
    for l in ex.map(s1,BUGS): print(l,flush=True)
