import json, urllib.request, sys
P=["Explain in three sentences why the sky is blue.","List the first 12 Fibonacci numbers, comma separated, then nothing else."]
out=[]
for p in P:
    b={"model":"local","messages":[{"role":"user","content":p}],"max_tokens":200,"temperature":0.0,"reasoning_effort":"off"}
    url=sys.argv[1]
    r=json.load(urllib.request.urlopen(urllib.request.Request(url,data=json.dumps(b).encode(),headers={"Content-Type":"application/json"}),timeout=600))
    out.append(r["choices"][0]["message"].get("content") or "")
json.dump(out,open(sys.argv[2],"w"),indent=1); print(json.dumps(out,indent=1))
