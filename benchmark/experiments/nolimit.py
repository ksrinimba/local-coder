import sys
exec(open(__import__("os").path.expanduser("~/dev/local-coder/benchmark/experiments/diag.py")).read().split("DESC={")[0])
def job(b):
    b2=Bug(b.name+"-nl",b.project,b.kind,b.file,b.edits); root=plant(b2,cache); how=tester(root)
    with open_workspace(root,cfg,cache/"graphs-nl"/b.name) as w:
        before=run_all(how); test=next(x for x in before.failures if x.id==prev[b.name]["test"])
        case=open_case(how,before,test,w.queries,w.client,cfg,lambda _:0,lambda _:0,lambda _:False)
        t=time.time()
        try: r=case.attempt(0)
        except Exception as e: return dict(bug=b.name,s=time.time()-t,res=str(e)[:150],works=False)
        return dict(bug=b.name,s=time.time()-t,res=r.problem or "WORKS",works=r.problem is None,orig=r.problem is None and same_code(b2,root,r,cache),still=len(r.still_failing),diff=edits.diff(r.changes),cause=r.cause)
def safe(b):
    try: return job(b)
    except Exception as e: return dict(bug=b.name,s=0,res=repr(e)[:200],works=False)
if __name__=="__main__":
    T=time.time(); todo=[b for b in BUGS if prev[b.name]["tokens"]<9000]; O=open(cache/"nolimit.jsonl","w")
    with ProcessPoolExecutor(2) as ex:
        for o in ex.map(safe,todo):
            O.write(json.dumps(o)+"\n"); O.flush(); print(f"{o['bug']:24} {o['s']:4.0f}s {o['res'][:90]} orig {o.get('orig')} still {o.get('still')}",flush=True)
    print(round(time.time()-T),"s"); 
    for l in open(cache/"nolimit.jsonl"):
        r=json.loads(l)
        if r["works"] and not r["orig"]: print("==",r["bug"],"still",r["still"],"\n",r["diff"][:1300])
