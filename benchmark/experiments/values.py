"""What really happened in the failing test, as text for the prompt."""
import json
from pathlib import Path
from local_coder import testing as T
from local_coder.context import estimate_tokens
from local_coder.graph.derived import in_test_file
from local_coder.workspace_copy import ProjectCopy
T.PLUGIN_FOLDER=Path(__import__("os").path.expanduser("~/dev/local-coder/benchmark/experiments/plug-values"))
def record(how,test,nodes):
    want=[[n.file,n.start_line,n.name] for n in nodes if not in_test_file(n.file) and n.kind in("function","method")]
    with ProjectCopy(how.project) as c:
        (c.root/"lc_values_wanted.json").write_text(json.dumps(want))
        how.run(c,[test]); f=c.root/"lc_values.json"
        return json.loads(f.read_text()) if f.exists() else []
def args(c,full=False): return ", ".join(f"{k}={v}" for k,v in c["args"].items() if full or not k.startswith("self."))[:300]
def text(rec,nodes,q,budget):
    by={(a,b,c):(n,calls) for a,b,c,n,calls in rec}; out=[]; room=budget; blocks=[]
    order=[n for n in nodes if (n.file,n.start_line,n.name) in by]
    for n in order:
        total,calls=by[(n.file,n.start_line,n.name)]; src=q._file_lines(n.file) if hasattr(q,"_file_lines") else []
        io=[f"{'...' if c['n']>2 and i==2 and total>len(calls) else ''}call {c['n']}: ({args(c)}) {c['end']}"[:420] for i,c in enumerate(calls)]
        paths=[tuple(dict.fromkeys(l for l,_ in c["lines"])) for c in calls]
        last=max(zip(calls,paths),key=lambda x:(-paths.count(x[1]),x[0]["n"]))[0]  # the call that took the rarest way
        L_=None; L=[f"## {n.qualified_name}, called {total} times" if total>1 else f"## {n.qualified_name}, called once"]
        if len(calls)>1: L+=io
        S=[f"Line by line, call {last['n']}: ({args(last)})"]
        st=[f"{k}={v}" for k,v in last["args"].items() if k.startswith("self.")]
        if st: S.append("at the start: "+", ".join(st)[:500])
        for ln,ch in last["lines"]:
            code=src[ln-1].strip()[:110] if 0<ln<=len(src) else ""
            S.append(f"{ln}| {code}"+("    # now "+", ".join(f"{k}={v}" for k,v in ch.items())[:260] if ch else ""))
        S.append(str(last["end"])); blocks.append((n,"\n".join(L),"\n".join(S)))
    done={}
    blocks.sort(key=lambda b:b[2].count("\n")<5)  # very short functions only if there is room
    for n,a,b in blocks:            # line by line for the closest ones, half of the room at most each
        t=a+"\n"+b; c=estimate_tokens(t)
        if c<=min(room,budget*0.45): done[n.id]=t; room-=c
        elif (c:=estimate_tokens(a))<=min(room,budget*.2): done[n.id]=a; room-=c
    return "\n\n".join(done[n.id] for n,_,_ in blocks if n.id in done)
