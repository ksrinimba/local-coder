import json,sys,subprocess,hashlib,tarfile,pathlib
B=pathlib.Path(sys.argv[1])
def one(p):
    j=json.loads(subprocess.run(["curl","-sSf","-m","30",f"https://pypi.org/pypi/{p}/json"],capture_output=True,check=True).stdout)
    u=[x for x in j["urls"] if x["packagetype"]=="sdist"]
    if not u: return f"{p}: no sdist"
    u=u[0]; f=B/"dl"/pathlib.Path(u["filename"]).name
    subprocess.run(["curl","-sSf","-m","60","-o",str(f),u["url"]],check=True)
    if hashlib.sha256(f.read_bytes()).hexdigest()!=u["digests"]["sha256"]: f.unlink(); return f"{p}: BAD HASH"
    d=B/"proj"/p; d.mkdir(exist_ok=True)
    with tarfile.open(f) as t: t.extractall(d,filter="data")
    r=next(d.iterdir()); py=list(r.rglob("*.py")); tests=[x for x in py if x.name.startswith("test") or "tests" in x.parts]
    return f"{p} {j['info']['version']} -> {r.name}: {len(py)} py, {len(tests)} test files, {j['info'].get('license') or ''}"[:160]
from concurrent.futures import ThreadPoolExecutor
def safe(p):
    try: return one(p)
    except Exception as e: return f"{p}: {type(e).__name__} {e}"[:200]
print("\n".join(ThreadPoolExecutor(5).map(safe,sys.argv[2:])))
