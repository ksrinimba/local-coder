import json,time,urllib.request
def ask(tag,**k):
    msg="A function returns text[start:end] but should skip the opening tag. Give the corrected slice expression and one sentence why. Case "+tag+k.pop("suffix","")
    b={"model":"qwen3-14b","temperature":0.2,"max_tokens":1500,"messages":[{"role":"user","content":msg}],**k}
    t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:1235/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=200))
    m=r["choices"][0]["message"]; print(f"{tag:16}{time.time()-t:5.1f}s", "thinking tokens",r["usage"].get("completion_tokens_details"),"all",r["usage"]["completion_tokens"],"thinking chars",len(m.get("reasoning_content") or m.get("reasoning") or ""),r["choices"][0]["finish_reason"],"|",m["content"][:150].replace("\n"," "),flush=True)
ask("unlimited"); ask("budget 100",thinking_budget_tokens=100); ask("no_think",suffix=" /no_think"); ask("effort none",reasoning_effort="none"); ask("template",chat_template_kwargs={"enable_thinking":False}); ask("budget 1",thinking_budget_tokens=1)
