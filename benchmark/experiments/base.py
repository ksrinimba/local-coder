import sys,json
from pathlib import Path
from local_coder.project import Project
from local_coder.workspace_copy import ProjectCopy
from local_coder.testing import run_tests,can_confine
B=Path(sys.argv[1]); name=sys.argv[2]
root=Path(sys.argv[3]) if len(sys.argv)>3 else next((B/"proj"/name).iterdir())
with ProjectCopy(Project(root)) as c:
    r=run_tests(c,Path(sys.executable))
lines=sum(len((root/f).read_text(errors="replace").splitlines()) for f in Project(root).python_files() if "test" not in f)
print(f"{name}: {len(r.results)} results, {len(r.failures)} failing, {r.seconds:.1f}s, {lines} lines; problem={r.problem} original={r.original_files[:2]}")
for f in r.failures[:4]: print("   ",f.id,"|",f.text.strip().splitlines()[-1][:140] if f.text.strip() else "")
if r.problem: print(r.output[-500:])
