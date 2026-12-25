"""Experiment: the model works in steps. usage: agent.py CACHE CONFIG SECONDS OUTNAME BUG..."""
import sys; sys.path.insert(0,__import__("os").path.expanduser("~/dev/local-coder/benchmark"))
sys.path.insert(0,__import__("os").path.expanduser("~/dev/local-coder/benchmark/experiments"))
import os, values as V
VALUES=os.environ.get('VALUES')=='1'
import re, urllib.request, traceback
from run import *
from local_coder.workflows import debug as D
from local_coder.workspace_copy import ProjectCopy, ChangeError
from local_coder.testing import works, broken
from local_coder.graph.derived import in_test_file
SYSTEM="""You fix bugs in Python code. A test fails. You work in steps: find out what really happens, then fix the cause with the smallest change. You cannot change the tests. Fix the cause and not just this one test: never add special cases for the values in the test.

In each reply, write one or two sentences on what you know and what you do next, then call exactly ONE function in exactly this form, and stop:

<function=NAME>
<parameter=PARAMETER>
value
</parameter>
</function>

Functions:
- show (name): the code of a function, method or class such as Cache.pop, or of lines such as src/a.py:10-60
- search (text): the lines of the project that contain this text
- python (code): run a short script in the project and see what it prints. Use it to check values and to test an idea about the cause
- edit (search, replace): replace code. `search` is copied exactly from the file and must be in one place only. The tests run by themselves afterwards. Edits add up
- undo (no parameters): take back all your edits
- done (no parameters): stop, when the fix is complete

Check your idea about the cause with `python` before you edit, unless the cause is obvious."""
i=SYSTEM.index("In each reply"); j=SYSTEM.index("Check your idea")
NATIVE=SYSTEM[:i]+"In each reply, say in one sentence what you know, then call exactly one function. The code that the test ran is already shown, so do not ask for it again.\n\n"+SYSTEM[j:]
def tool(n,d,**p): return {"type":"function","function":{"name":n,"description":d,"parameters":{"type":"object","properties":{k:{"type":"string","description":v} for k,v in p.items()},"required":list(p)}}}
TOOLS=[tool("show","Show the code of a function, method or class, or lines of a file",name="such as Cache.pop or src/a.py:10-60"),
 tool("search","Find the lines of the project that contain a text",text="the text"),
 tool("python","Run a short script in the project and return what it prints, to check values or test an idea about the cause",code="the script, with its imports and print calls"),
 tool("edit","Replace code. The tests run by themselves afterwards. Edits add up",search="lines copied exactly from the file, with their indentation. They must be in one place only",replace="the new lines, with their indentation"),
 tool("undo","Take back all your edits"),tool("done","Stop, when the fix is complete")]
CALL=re.compile(r"<function=\s*(\w+)\s*>(.*?)(?:</function>|\Z)",re.S)
PAR=re.compile(r"<parameter=\s*(\w+)\s*>\n?(.*?)\n?[ \t]*</parameter>",re.S)
def cut(t,n=2500): return t if len(t)<=n else t[:n//3]+"\n[...]\n"+t[-2*n//3:]
def ask(cfg,msgs,left,native,only=None,warm=False):
    b={**({"tools":[t for t in TOOLS if not only or t["function"]["name"] in only],"tool_choice":"required"} if native else {}),"model":cfg.model.name,"messages":msgs,"temperature":0.7 if warm else 0.2,"max_tokens":3000,"thinking_budget_tokens":512,"stream":True,"stream_options":{"include_usage":True}}
    r=urllib.request.Request(cfg.server.base_url+"/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"})
    s="";calls={};end=time.monotonic()+left
    with urllib.request.urlopen(r,timeout=200) as resp:
        for l in resp:
            if not l.startswith(b"data: {"): continue
            d=json.loads(l[6:])
            if d.get("error"): raise RuntimeError(str(d["error"])[:300])
            for c in d.get("choices",[]):
                s+=c["delta"].get("content") or ""
                for t in c["delta"].get("tool_calls") or []:
                    k=calls.setdefault(t.get("index",0),{"id":"","type":"function","function":{"name":"","arguments":""}})
                    k["id"]=t.get("id") or k["id"]; f=t.get("function",{})
                    k["function"]["name"]+=f.get("name") or ""; k["function"]["arguments"]+=f.get("arguments") or ""
            if "</function>" in s or time.monotonic()>end: break
    return s,(calls[min(calls)] if calls else None)
class Agent:
    def __init__(self,how,before,test,q,cfg,log):
        self.how,self.before,self.test,self.q,self.cfg,self.log=how,before,test,q,cfg,log
        self.native='frog' not in cfg.model.name; self.best=None; self.finished=False; self.files=set(); self.seen=[]; self.names=[]
    def python(self,code):
        p=self.copy.root/"test_lc_probe.py"; out=self.copy.root/"lc_probe.txt"; src=self.copy.root/"lc_probe_code.txt"
        src.write_text(code)
        folder=str((self.copy.root/self.test.id.split("::")[0]).parent)
        p.write_text(f"import contextlib,traceback,sys\ndef test_it():\n    sys.path.insert(0,{folder!r})\n    with open({str(out)!r},'w') as f, contextlib.redirect_stdout(f):\n        try: exec(compile(open({str(src)!r}).read(),'script','exec'),{{'__name__':'__main__'}})\n        except BaseException: f.write(traceback.format_exc(limit=-3))\n")
        try:
            r=D.run_tests(self.copy,self.how.python,["test_lc_probe.py"],timeout=15,confined=True)
            t=out.read_text() if out.exists() else ""
            if not t.strip(): t=r.problem or cut("\n".join(x.text for x in r.failures),800) or "(it printed nothing)"
            return cut(t)
        finally:
            for x in (p,out,src): x.unlink(missing_ok=True)
    def show(self,name):
        name=name.strip()
        if m:=re.fullmatch(r"(.+\.py):(\d+)(?:-(\d+))?",name):
            f=[x for x in self.q.line_counts if ("/"+x).endswith("/"+m[1])]
            if len(f)!=1: return "No such file."
            a=int(m[2]); z=int(m[3] or a+40); self.files.add(f[0])
            return "\n".join((self.copy.root/f[0]).read_text().split("\n")[a-1:min(z,a+150)])
        ns=[]
        for k in (name,name.split(".")[-1].rstrip("()")):
            try: ns=ns or self.q.find(k)
            except Exception: pass
        if not ns: return "Nothing has this name. Use search."
        out=[]
        for n in ns[:3]:
            if not n.file: continue
            self.files.add(n.file); t=(self.copy.root/n.file).read_text()
            try:
                tree=ast.parse(t); parts=n.qualified_name.split("."); node=None
                c=[x for x in ast.walk(tree) if getattr(x,"name",None)==n.name]
                node=min(c,key=lambda x:abs(x.lineno-n.start_line)); seg="\n".join(t.split("\n")[node.lineno-1:node.end_lineno])
            except Exception: seg=self.q.source(n)
            out.append(f"### {n.qualified_name} ({n.file}:{n.start_line})\n{cut(seg,9000)}")
        return "\n\n".join(out)
    def search(self,text):
        if not text.strip(): return "Give a text to search for."
        o=[]
        for p in self.q.line_counts:
            for i,l in enumerate((self.copy.root/p).read_text(errors="replace").split("\n"),1):
                if text.strip() in l: o.append(f"{p}:{i}: {l.strip()[:140]}")
        return "\n".join(o[:30])+(f"\n({len(o)-30} more)" if len(o)>30 else "") or "Not found."
    def edit(self,search,replace):
        cur={p:(self.copy.root/p).read_bytes() for p in sorted(self.files) if not in_test_file(p)}
        try: new=edits.make([edits.Edit(search,replace)],cur)
        except edits.EditError as e: return f"Not changed: {e}"
        if all(ast.dump(ast.parse(v))==ast.dump(ast.parse(cur[p])) for p,v in new.items()): return "Not changed: this only changes comments or layout."
        for p,v in new.items(): self.copy.write(p,v)
        return "Changed. "+self.check()
    def check(self):
        r=self.how.run(self.copy,[self.test.id]); t=r.results.get(self.test.id)
        if r.problem or not t: return f"The tests could not run: {r.problem}\n{cut(r.output,1500)}"
        if t.outcome!="passed": return "The test still fails:\n"+cut(t.text)
        a=self.how.run(self.copy)
        if a.problem: return f"The test passes, but: {a.problem}"
        res=lambda i:cut(a.results[i].text,1500) if i in a.results else "(gone)"
        if w:=broken(self.before,a): return f"The test passes now, but {len(w)} tests that passed before fail now, such as {w[0]}:\n{res(w[0])}"
        still=[x.id for x in a.failures]
        if self.best is None or len(still)<len(self.best[1]): self.best=([*self.copy.changes],still)
        if not still: self.finished=True; return "All tests pass."
        return f"The test passes now, and nothing broke. {len(still)} other tests failed before and still fail: {', '.join(still[:6])}.\nThe first one:\n{res(still[0])}\nIf the cause is the same, your fix is incomplete or wrong: improve it. If it is unrelated, call done."
    def act(self,name,a):
        if name=="show": return self.show(a.get("name",""))
        if name=="search": return self.search(a.get("text",""))
        if name=="python": return self.python(a.get("code",""))
        if name=="edit": return self.edit(a.get("search",""),a.get("replace",""))
        if name=="undo":
            for c in self.copy.changes: self.copy.write(c.path,c.before)
            return "All edits are taken back."
        if name=="done":
            if self.best: self.finished=True; return "Finished."
            return "The test still fails, so this is not done."
        return f"There is no function {name}."
    def solve(self,seconds,steps=20):
        start=time.monotonic(); fail,ran=D.investigate(self.how,self.test,self.q)
        p=D.prepare(fail,ran,self.q,8000); vals=V.text(V.record(self.how,self.test.id,ran),ran,self.q,4000) if VALUES else ''; self.files|={n.file for n in p.shown}
        others=[x for x in self.before.failures if x.id!=self.test.id]
        lines="\n".join(f"- {x.id}: {(x.text.strip().splitlines() or [''])[-1][:120]}" for x in others[:8])
        user=p.messages[1]["content"].rpartition("# Task\n")[0]+(f"# What really happened when the test ran\nRecorded from the failing run, with line numbers. Trust these values.\n{vals}\n\n" if vals else "")+(f"# Other tests that fail, {len(others)} in all, maybe for the same reason\n{lines}\n\n" if others else "")+"# Task\nFind the cause and fix it. Begin with your first step."
        msgs=[{"role":"system","content":NATIVE if self.native else SYSTEM},{"role":"user","content":user}]; self.shown=p.shown; self.tokens=p.tokens; n=0
        with ProjectCopy(self.how.project) as self.copy:
            while n<steps and not self.finished and (left:=seconds-(time.monotonic()-start))>0:
                n+=1; looked=0
                for k in reversed(self.names):
                    if k in("edit","undo"): break
                    looked+=1
                must=looked>=5
                if must: msgs[-1]={**msgs[-1],"content":msgs[-1]["content"]+"\n\nYou have looked enough. Now edit the code: make your best guess at the fix. The tests will show whether it is right."}
                s,call=ask(self.cfg,msgs,left,self.native,("edit",) if must else None,bool(self.log) and self.log[-1][2].startswith("You did exactly")); m=None; a={}
                if call:
                    m=[None,call["function"]["name"]]
                    try: a={k:str(v) for k,v in json.loads(call["function"]["arguments"] or "{}").items()}
                    except ValueError: a={}; call["function"]["arguments"]="{}"
                elif t:=re.search(r'\{\s*"name":\s*"(\w+)",\s*"arguments":\s*',s):
                    try: a={k:str(v) for k,v in json.JSONDecoder().raw_decode(s[t.end():])[0].items()}; m=[None,t[1]]
                    except ValueError: m=None
                elif m:=CALL.search(s): a=dict(PAR.findall(m[2])); s=s[:m.end()]
                if not m: o="No function was called. Call exactly one."
                else:
                    key=(m[1],str(a),edits.diff(self.copy.changes))
                    if self.seen.count(key)>=1 and m[1] not in("undo","done"): o="You did exactly this before, with the same result. Do something else."
                    else:
                        try: o=self.act(m[1],a)
                        except Exception as e: o=f"Error: {type(e).__name__}: {e}"
                    self.seen.append(key)
                    if m[1]=="undo": self.seen=[k for k in self.seen if k[0]!="edit"]
                self.names.append(m[1] if m else "none")
                self.log.append([round(time.monotonic()-start),s+(f'\nCALL {m[1]} {json.dumps(a)}' if call else ''),o])
                msgs+=[{"role":"assistant","content":s.strip(),"tool_calls":[call]},{"role":"tool","tool_call_id":call["id"],"content":o}] if call else [{"role":"assistant","content":s.strip() or "(nothing)"},{"role":"user","content":f"Result:\n{o}"}]
                while sum(len(x["content"]) for x in msgs)>80000:
                    i=next((i for i,x in enumerate(msgs) if i>1 and x["role"] in("user","tool") and len(x["content"])>200),None)
                    if i is None: break
                    msgs[i]={**msgs[i],"content":"Result: (removed to save space)"}
        self.steps=n; self.seconds=time.monotonic()-start
def measure2(bug,cache,cfg,seconds):
    root=plant(bug,cache); how=tester(root); before=run_all(how); test=choose_test(bug,before,usual_failures(bug,cache),cache); log=[]
    with open_workspace(root,cfg,cache/"graphs") as w:
        a=Agent(how,before,test,w.queries,cfg,log); err=None
        try: a.solve(seconds)
        except Exception as e: err=traceback.format_exc()[-500:]
    ch,still=a.best or ([],[])
    class F: changes=ch
    return dict(bug=bug.name,project=bug.project,kind=bug.kind,works=bool(a.best),original=bool(a.best) and same_code(bug,root,F,cache),steps=getattr(a,"steps",0),seconds=round(getattr(a,"seconds",0)),still_failing=len(still),test=test.id,diff=edits.diff(ch),log=log,problem=err)
if __name__=="__main__":
    cache=Path(sys.argv[1]).resolve(); cfg=load(Path(sys.argv[2])); sec=float(sys.argv[3]); out=cache/sys.argv[4]; names=sys.argv[5:]
    for b in BUGS:
        if names and b.name not in names: continue
        r=measure2(b,cache,cfg,sec); open(out,"a").write(json.dumps(r)+"\n")
        print(f"{'original' if r['original'] else 'works' if r['works'] else 'NO':9}{b.name:24}{r['steps']:3} steps {r['seconds']:4} s still {r['still_failing']} {r['problem'] or ''}",flush=True)
