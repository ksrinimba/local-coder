import json,time,urllib.request
src=open(__import__("os").path.expanduser("~/dev/local-coder/src/local_coder/workflows/debug.py")).read()
for n in (2000,40000):
    body={"model":"devstral-small-2-24b-instruct-2512","temperature":0.2,"max_tokens":150,"messages":[{"role":"user","content":f"# {n}\n"+src[:n]+"\n\nExplain this code in detail."}],"stream":True,"stream_options":{"include_usage":True}}
    t=time.time(); first=None; u=None
    r=urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:1235/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=100)
    for l in r:
        if l.startswith(b"data: {"):
            d=json.loads(l[6:]); u=d.get("usage") or u
            if d.get("error"): print(d)
            if d.get("choices") and d["choices"][0]["delta"].get("content") and not first: first=time.time()
    e=time.time(); print("prompt",u["prompt_tokens"],f"read {first-t:.1f}s = {u['prompt_tokens']/(first-t):.0f} tok/s; write {u['completion_tokens']/(e-first):.0f} tok/s")
