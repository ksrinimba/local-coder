import sys; sys.path.insert(0,__import__("os").path.expanduser("~/dev/local-coder/benchmark"))
from run import *
cache=Path(sys.argv[1]); cfg=load(Path(sys.argv[2])); b=next(x for x in BUGS if x.name=="wrong-line-ends")
root=plant(Bug("peek",b.project,b.kind,b.file,b.edits),cache); how=tester(root)
with open_workspace(root,cfg,cache/"graphs") as w:
    before=run_all(how); test=before.failures[0]
    case=open_case(how,before,test,w.queries,w.client,cfg,lambda _:0,lambda _:0,lambda _:False)
    s="".join(c.text for c in w.client.chat(case.prompt.messages,1800) if c.kind=="text")
    print(len(s)); print(s[:2600]); print("\n.....\n"); print(s[-1500:])
