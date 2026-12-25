import sys,subprocess,json,glob
w=__import__("os").path.expanduser("~/dev/local-coder/.benchmark/cache/work/")
sql='''import sqlparse
L=["CREATE PROCEDURE p() BEGIN FOR i IN 1..3 LOOP SELECT 1; END LOOP; END; SELECT 2;","FOR r IN (SELECT 1) LOOP a; END LOOP; SELECT 3;","CREATE FUNCTION f() BEGIN WHILE x LOOP a; b; END LOOP; c; END; SELECT 2;","CREATE PROCEDURE p AS BEGIN LOOP a; END LOOP; IF x THEN b; END IF; END; SELECT 1;","CREATE FUNCTION f() BEGIN FOR i IN a LOOP FOR j IN b LOOP c; END LOOP; d; END LOOP; e; END; SELECT 9;","BEGIN TRANSACTION; SELECT 1; COMMIT; SELECT 2;","BEGIN; SELECT 1; END; SELECT 2;","BEGIN WORK; a; END; b;","BEGIN; UPDATE t SET a=1; COMMIT; SELECT 2;","CREATE PROCEDURE p AS BEGIN BEGIN TRANSACTION; a; COMMIT; END; SELECT 1;","CREATE TRIGGER t AFTER INSERT ON x BEGIN a; b; END; SELECT 1;","BEGIN IMMEDIATE; a; COMMIT; b;","CREATE PROCEDURE p AS BEGIN WHILE x DO a; END WHILE; b; END; SELECT 1;"]
for s in L: print([str(x).strip() for x in sqlparse.split(s)])'''
tab='''import tabulate as t
R="\\x1b[31m%s\\x1b[0m"
for rows in ([[R%"1.5"],[R%"10.25"]],[["1.5"],["10.25"]],[[R%"1e5"],["2.75"]],[[R%"abc"],["1.0"]],[["\\x1b]8;;http://a.b\\x1b\\\\1.55\\x1b]8;;\\x1b\\\\"],["2.5"]],[[R%"1,000.55"],["2.5"]]):
  for f in ("plain","grid"): print(repr(t.tabulate(rows,tablefmt=f)),repr(t.tabulate(rows,tablefmt=f,colalign=["decimal"])))'''
def run(d,c,src=""): 
    r=subprocess.run([sys.executable,"-c",f"import sys;sys.path.insert(0,{glob.glob(w+d+"/*/")[0]!r})\n"+c],capture_output=True,text=True,cwd=w); r.returncode and sys.exit(d+r.stderr); return (r.stdout+r.stderr[-300:]).splitlines()
import glob,os
for bug,c in (("loop-not-remembered",sql),("transaction-as-block",sql),("colored-decimals",tab)):
    for d in map(os.path.basename,glob.glob(w+bug+"*judge")):
        a,b=run(d,c),run(d+"-ref",c); print(d,"same on",sum(x==y for x,y in zip(a,b)),"of",len(b))
        for x,y in zip(a,b):
            if x!=y: print("  fix  ",x,"\n  right",y)
