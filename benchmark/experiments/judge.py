import sys,json,subprocess,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,__import__("os").path.expanduser("~/dev/local-coder/benchmark"))
from run import *
cache=Path(sys.argv[1]); by={b.name:b for b in BUGS}
files={a:a for a in sys.argv[2:]}
def j(a):
    who,r=a; b=by[r["bug"]]; tag=f"{b.name}-{who.replace('.','_')}-judge"
    root=plant(Bug(tag,b.project,b.kind,b.file,b.edits),cache)
    subprocess.run(["patch","-s","-p1"],input=r["diff"],text=True,cwd=root,check=True)
    ref=plant(Bug(tag+"-ref",b.project,b.kind,b.file,()),cache)
    f=lambda x:{t.id for t in run_all(tester(x)).failures}
    bad=f(root)-f(ref)
    return who,b.name,sorted(bad),r["diff"]
jobs=[(w,r) for w,f in files.items() for r in map(json.loads,open(cache/f)) if r["works"]]
with ThreadPoolExecutor(3) as ex:
    for w,n,bad,d in ex.map(j,jobs): print(f"{w:22}{n:24} failing only because of bug/fix: {len(bad)} {bad[:3]}",flush=True); print(d)
