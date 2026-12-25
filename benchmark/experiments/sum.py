import json,sys
from collections import Counter
for l in open(sys.argv[1]):
    r=json.loads(l); c=Counter()
    for t,s,o in r["log"]:
        k=s.rpartition("\nCALL ")[2].split()[0] if "\nCALL " in s else "text"
        k+=":"+("still fails" if "still fails:" in o else "format" if o.startswith("No function") else "repeat" if o.startswith("You did") else o[:60].replace("\n"," ") if k=="edit" else "")
        c[k]+=1
    print("==",r["bug"],r["works"],r["seconds"],dict(c),r["problem"] or "")
