import json, urllib.request, re, sys
def ask(p, mt=4000):
    b={"model":"local","messages":[{"role":"user","content":p}],"max_tokens":mt,"temperature":0.0}
    r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions",data=json.dumps(b).encode(),headers={"Content-Type":"application/json"}),timeout=600))
    return r["choices"][0]["message"].get("content") or ""
a=ask("Write a Python function that returns the n-th prime number efficiently (sieve with a growing bound), with a short docstring and 3 asserts. Output only code.")
code=re.search(r"```python\n(.*?)```",a,re.S).group(1); exec(code,{}); print("CODE: asserts passed")
q="A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Then: if 5 machines take 5 minutes to make 5 widgets, how long do 100 machines take to make 100 widgets? Answer both with the final numbers."
print("REASONING:", ask(q)[-400:])
q2="Alice has 3 brothers and 2 sisters. How many sisters does Alice's brother have? Give the number and one sentence."
print("REASONING2:", ask(q2)[-300:])
