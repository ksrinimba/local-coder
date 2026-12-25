import json,sys
for l in open(sys.argv[1]):
    r=json.loads(l)
    if len(sys.argv)>2 and r["bug"] not in sys.argv[2:]: continue
    print("#######",r["bug"],r["works"],r["steps"],r["problem"] or "")
    for t,s,o in r["log"]: print(f"--- {t}s\n{s[-1100:]}\n>>> {o[:450]}")
