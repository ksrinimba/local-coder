import sys,json,difflib,re,time,threading
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
R=Path(__import__("os").path.expanduser("~/dev/local-coder/benchmark")); sys.path.insert(0,str(R))
from run import *
from local_coder.workflows import debug as D
from local_coder.testing import run_tests
from local_coder.workspace_copy import ProjectCopy
from local_coder.graph.derived import in_test_file
cache=Path(sys.argv[1]); cfg=load(DEFAULT_CONFIG_PATH)
import contextlib; gate=contextlib.nullcontext()
prev={r["bug"]:r for r in map(json.loads,open(cache/"results-20261223-231032.jsonl"))}
clean=lambda b:Bug(f"{b.name}-ref",b.project,b.kind,b.file,())
def faulty(b,root,ref,q):
    a=(ref/b.file).read_text().split("\n"); c=(root/b.file).read_text().split("\n"); L=set()
    for t,i1,i2,j1,j2 in difflib.SequenceMatcher(None,a,c,autojunk=False).get_opcodes():
        if t!="equal": L.add(max(j1,1) if j1==j2 else j1+1)
    out=[]
    for l in L:
        n=[x for x in q.nodes.values() if x.file==b.file and x.kind in("function","method") and x.start_line<=l<=x.end_line]
        if n: out.append(max(n,key=lambda x:x.start_line))
    return out
DESC={
"copy-shares-sizes":"I made a copy of a Cache that uses getsizeof. After I deleted an item from the copy, deleting the same item from the original raises KeyError.",
"evicts-own-key":"In a Cache with getsizeof, currsize becomes wrong when I replace an existing item with a bigger one and the cache is so full that the item itself is evicted to make room.",
"empty-link-stays":"After I delete the only item of an LFUCache and add others, popitem() raises StopIteration.",
"exponent-digits":"_afterpoint('123e45') returns -1, but it should count the characters after the e, so 2.",
"thousands-as-float":"_type('1,000') says float, but this is a whole number.",
"loop-not-remembered":"sqlparse.split() does not split correctly after a CREATE PROCEDURE with two FOR loops between BEGIN and END: the statement after it is kept in the same piece.",
"comment-eats-newline":"sqlparse.format(sql, strip_comments=True) joins two lines when the first one ends with a -- comment. The line break should stay.",
"between-and-splits":"sqlparse.format with reindent=True puts the AND of 'a between 1 and 2' on a new line. It should stay on the same line.",
"evicted-value-stays":"An LRI with max_size=2 has 3 items after I add 3 of them. The oldest should be gone.",
"aligned-range-too-long":"chunk_ranges(input_offset=2, input_size=2, chunk_size=5, align=True) yields a second range after the first one, although the first already covers everything.",
"wrong-line-ends":"edits.make() cannot find text of two lines in a file that has Windows line ends.",
"attempts":"The agent stops after a single reply of the model, so when the first reply is a tool call, ask() never returns the final answer.",
}
def job(b):
    out={"bug":b.name}; root=plant(b,cache); ref=plant(clean(b),cache); how=tester(root)
    with open_workspace(root,cfg,cache/"graphs-diag"/b.name) as w:
        q=w.queries; bad=faulty(b,root,ref,q); out["faulty"]=[n.qualified_name for n in bad]
        if not prev[b.name].get("original"):
            before=run_all(how); test=next(x for x in before.failures if x.id==prev[b.name]["test"])
            fail,ran=D.investigate(how,test,q)
            p=D.prepare(fail,[n for n in ran if in_test_file(n.file)]+bad,q,12000)
            case=D.Case(how,before,test.id,p,w.client,cfg,lambda _:0,lambda _:0,lambda _:False)
            with gate:
                try: r=case.solve(); out|={"oracle":r.problem or "WORKS","orig":r.problem is None and same_code(b,root,r,cache),"still":len(r.still_failing),"diff":edits.diff(r.changes),"cause":r.cause,"tok":p.tokens}
                except Exception as e: out["oracle"]=repr(e)
        if b.name in DESC:
            tf=root/prev[b.name]["test"].split("::")[0]; head="\n".join(l for l in tf.read_text().split("\n")[:60])
            code="\n\n".join(f"### {n.qualified_name} ({n.file})\n{q.source(n)}" for n in bad)
            msg=[{"role":"system","content":"You write one pytest test that reproduces a problem in Python code. The test must fail now and pass once the problem is fixed, so it asserts the correct behavior. Use only the public behavior described. Reply with one complete Python file in a ```python block, with all imports, and nothing else."},
                 {"role":"user","content":f"# Start of an existing test file ({tf.relative_to(root)}), to see how the code is imported\n```python\n{head}\n```\n\n# Code\n{code}\n\n# Problem\n{DESC[b.name]}\n\n# Task\nWrite the test."}]
            with gate: ans="".join(c.text for c in w.client.chat(msg,8192,max_thinking=512) if c.kind=="text")
            m=re.search(r"```(?:python)?\n(.*?)```",ans,re.S); src=m[1] if m else ans
            res=[]
            for r0 in (root,ref):
                rel=str(tf.relative_to(root).parent/"test_reproduce_it.py")
                with ProjectCopy(Project(r0)) as c:
                    c.write(rel,src.encode()); run=run_tests(c,Path(sys.executable),[rel])
                res.append((sorted({x.outcome for x in run.results.values()}),run.problem,[x.text.strip().split("\n")[-1][:150] for x in run.failures][:2]))
            good=res[0][0] and "failed" in res[0][0] and res[1][0]==["passed"] and res[0][1] is None
            out|={"test":"GOOD" if good else "BAD","on_bug":res[0],"on_right":res[1],"src":src}
    return out
def safe(b):
    try: return job(b)
    except Exception as e:
        import traceback; return {"bug":b.name,"error":traceback.format_exc()[-400:]}
if __name__=="__main__":
    T=time.time(); names=sys.argv[2:]; O=open(cache/("diag-one.jsonl" if names else "diag.jsonl"),"w")
    with ProcessPoolExecutor(3) as ex:
        for o in ex.map(safe,[b for b in BUGS if not names or b.name in names]):
            O.write(json.dumps(o)+"\n"); O.flush()
            first="error" if o.get("error") else o.get("oracle","(was right before)")
            print(f"{o['bug']:24} only faulty code: {first[:70]:70} original {o.get('orig')} still failing {o.get('still')} | written test: {o.get('test','-')} {o.get('error','')}",flush=True)
    print(round(time.time()-T),"s")
