"""One reply, as in local-coder, with recorded values. usage: one.py CACHE CONFIG OUTNAME BUG..."""
import sys; sys.path[:0]=[__import__("os").path.expanduser("~/dev/local-coder/benchmark"),__import__("os").path.expanduser("~/dev/local-coder/benchmark/experiments")]
from run import *; import values as V
from dataclasses import replace
from local_coder.workflows import debug as D
def go(bug,cache,cfg):
    root=plant(bug,cache); how=tester(root); before=run_all(how); test=choose_test(bug,before,usual_failures(bug,cache),cache); notes=[]
    with open_workspace(root,cfg,cache/"graphs") as w:
        fail,ran=D.investigate(how,test,w.queries); vals=V.text(V.record(how,test.id,ran),ran,w.queries,4000)
        p=D.prepare(fail,ran,w.queries,12000-len(vals)//3)
        u=p.messages[1]["content"].rpartition("# Task\n")
        p.messages[1]["content"]=u[0]+f"# What really happened when the test ran\nRecorded from the failing run, with line numbers. Trust these values.\n{vals}\n\n# Task\nUse the recorded values to find the first place where something goes wrong. Fix that cause, not just this test."
        case=D.Case(how,before,test.id,p,w.client,cfg,notes.append,lambda _:0,lambda _:False); t=time.monotonic()
        try: f=case.solve()
        except Exception as e: return dict(bug=bug.name,works=False,original=False,seconds=round(time.monotonic()-t),still_failing=0,problem=repr(e)[:200],diff="",notes=notes)
    ok=f.problem is None
    return dict(bug=bug.name,project=bug.project,kind=bug.kind,works=ok,original=ok and same_code(bug,root,f,cache),seconds=round(time.monotonic()-t),still_failing=len(f.still_failing),problem=f.problem,cause=f.cause,diff=edits.diff(f.changes),notes=notes,test=test.id)
cache=Path(sys.argv[1]).resolve(); cfg=load(Path(sys.argv[2])); out=cache/sys.argv[3]; names=sys.argv[4:]
for b in BUGS:
    if names and b.name not in names: continue
    r=go(b,cache,cfg); open(out,"a").write(json.dumps(r)+"\n")
    print(f"{'original' if r['original'] else 'works' if r['works'] else 'NO':9}{b.name:24}{sum('Starting again' in n for n in r['notes'])+1} tries {r['seconds']:4} s still {r['still_failing']} {(r['problem'] or '')[:110]}",flush=True)
