import sys; sys.path.insert(0,__import__("os").path.expanduser("~/dev/local-coder/benchmark"))
from run import *
from collections import defaultdict
from local_coder.graph.store import CodeGraph
from local_coder.graph.indexer import refresh
from local_coder.graph.queries import CodeQueries
from local_coder.graph.derived import in_test_file
cache=Path(sys.argv[1]); FN=(ast.FunctionDef,ast.AsyncFunctionDef)
def hints(root):
    H=set(); trees={}
    for p in Project(root).python_files():
        if in_test_file(p): continue
        try: trees[p]=ast.parse((root/p).read_text(errors="replace"))
        except SyntaxError: pass
    rets=defaultdict(set); reads=set(); writes=defaultdict(set)
    for p,t in trees.items():
        for n in ast.walk(t):
            if isinstance(n,FN): rets[n.name].add(any(isinstance(x,ast.Return) and x.value is not None and not(isinstance(x.value,ast.Constant) and x.value.value is None) for x in ast.walk(n)))
            if isinstance(n,ast.Attribute): (reads.add(n.attr) if isinstance(n.ctx,ast.Load) else None)
    for p,t in trees.items():
        for c in ast.walk(t):
            for f in ast.iter_child_nodes(c):
                if not isinstance(f,FN): continue
                q=((getattr(c,"name","") or "")+"."+f.name).strip("."); body=f.body
                used={x.id for s in body for x in ast.walk(s) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Load)}
                trivial=len(body)<=1 or all(isinstance(s,(ast.Pass,ast.Raise,ast.Expr)) for s in body)
                if not trivial:
                    for a in f.args.args+f.args.kwonlyargs:
                        if a.arg not in used and a.arg not in("self","cls") and a.arg[0]!="_": H.add((q,f"parameter {a.arg} is never used"))
                stored={x.id for s in body for x in ast.walk(s) if isinstance(x,ast.Name) and isinstance(x.ctx,ast.Store)}
                for v in stored-used:
                    if v[0]!="_" and not any(isinstance(x,(ast.Global,ast.Nonlocal)) for x in ast.walk(f)): H.add((q,f"variable {v} is set but never used"))
                for x in ast.walk(f):
                    if isinstance(x,ast.Expr) and isinstance(x.value,ast.Call):
                        g=x.value.func; nm=getattr(g,"attr",getattr(g,"id",""))
                        own=isinstance(g,ast.Name) or (isinstance(g,ast.Attribute) and isinstance(g.value,ast.Name) and g.value.id=="self")
                        if own and rets.get(nm)=={True}: H.add((q,f"the result of {nm}() is ignored"))
                    if isinstance(x,ast.Attribute) and isinstance(x.ctx,ast.Store) and x.attr not in reads: H.add((q,f"attribute {x.attr} is set but never read"))
        # an attribute that is handled with its siblings everywhere but in one method
        for c in ast.walk(t):
            if not isinstance(c,ast.ClassDef): continue
            touch=defaultdict(set)
            for f in c.body:
                if isinstance(f,FN):
                    for x in ast.walk(f):
                        if isinstance(x,ast.Attribute) and x.attr[0]=="_" : touch[x.attr].add(f.name)
            for a in touch:
                for b in touch:
                    if a!=b and len(touch[a])>=3 and len(touch[b]-touch[a])==1 and len(touch[a]&touch[b])>=3:
                        m,=touch[b]-touch[a]; H.add((f"{c.name}.{m}",f"uses {b} but not {a}, unlike the other methods"))
    return H
tot=0
for b in BUGS[11:]:
    bad=hints(plant(b,cache)); good=hints(plant(Bug(b.name+"-ok",b.project,b.kind,b.file,()),cache))
    new=bad-good; print(f"{b.name:24} hints in project {len(bad):3}  new because of the bug: {sorted(new)}",flush=True)
