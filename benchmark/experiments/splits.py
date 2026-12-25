import sys; sys.path.insert(0,sys.argv[1]); import sqlparse
for s in ["BEGIN; select 1; COMMIT; select 2;","BEGIN TRANSACTION; select 1; COMMIT;","BEGIN WORK; select 1; END; select 2;","BEGIN ISOLATION LEVEL SERIALIZABLE; select 1; commit;","BEGIN\n; select 1; select 2;","BEGIN TRAN t1; update x set a=1; COMMIT TRAN t1;"]: print(len(sqlparse.split(s)),sqlparse.split(s))
