"""reb-dual3090 bench: OpenAI-compatible streaming client. Decode tok/s = completion tokens after the first / time after the first token;
prefill tok/s = prompt tokens / time to first token.
  python strata_bench.py PORT gen [max_tokens] [greedy]
  python strata_bench.py PORT long N_FACTS [max_tokens]
  python strata_bench.py PORT ask "prompt" [max_tokens]
"""
import json, sys, time, urllib.request, random, re, os
PORT = int(sys.argv[1]); URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
def chat(msgs, max_tokens=512, **kw):
    body = {"model": "local", "messages": msgs, "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}}
    body.update(kw)
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); tf = None; n_delta = 0; text = ""; reasoning = ""; usage = None
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": break
            j = json.loads(d)
            if j.get("usage"): usage = j["usage"]
            for c in j.get("choices") or []:
                dl = c.get("delta") or {}
                piece = (dl.get("content") or "") + (dl.get("reasoning_content") or dl.get("reasoning") or "")
                if piece:
                    if tf is None: tf = time.time()
                    n_delta += 1
                text += dl.get("content") or ""; reasoning += dl.get("reasoning_content") or dl.get("reasoning") or ""
    t1 = time.time()
    ct = (usage or {}).get("completion_tokens", n_delta); pt = (usage or {}).get("prompt_tokens", 0)
    dec = (ct - 1) / (t1 - tf) if tf and t1 > tf and ct > 1 else 0
    return {"prompt_tokens": pt, "completion_tokens": ct, "ttft_s": round((tf or t1) - t0, 2), "prefill_tps": round(pt / ((tf or t1) - t0), 1) if pt else 0,
            "decode_tps": round(dec, 1), "wall_s": round(t1 - t0, 1)}, text, reasoning
def longdoc(n, seed=1):
    rnd = random.Random(seed); cities = ['Avalon','Brixton','Cobalt','Dunmore','Elgin','Fairview','Granton','Halcyon','Ironwood','Juniper']
    lines = [f"Record {i}: In {rnd.choice(cities)} district, warehouse {rnd.randint(100,999)} logged {rnd.randint(1,9999)} crates of item code {rnd.choice('ABCDEFGHJK')}{rnd.randint(1000,9999)} on day {rnd.randint(1,365)}." for i in range(n)]
    lines.insert(int(n * 0.37), "Special note: the secret vault passphrase for this ledger is BLUE-HERON-4471.")
    return "\n".join(lines)
mode = sys.argv[2]
if mode == "gen":
    mt = int(sys.argv[3]) if len(sys.argv) > 3 else 1000; greedy = len(sys.argv) > 4
    P = {"code": "Implement a complete, well-commented Python module for an LRU cache with TTL expiry, thread safety, and a decorator interface, followed by thorough pytest tests. Be exhaustive.",
         "prose": "Write a long, detailed essay on the history of the printing press and its effects on European society, with many sections."}
    for k, p in P.items():
        kw = {"temperature": 0.0} if greedy else {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
        s, t, rs = chat([{"role": "user", "content": p}], mt, **kw)
        print(k, json.dumps(s), flush=True)
elif mode == "long":
    n = int(sys.argv[3]); mt = int(sys.argv[4]) if len(sys.argv) > 4 else 400
    doc = longdoc(n)
    s, t, rs = chat([{"role": "user", "content": doc + "\n\n" + os.environ.get("BENCH_Q", "Question: What is the secret vault passphrase mentioned in the ledger above? Also, how many crates did Record 5 log? Answer briefly.")}], mt, temperature=0.7, top_p=0.8, top_k=20, reasoning_effort="none")
    print(json.dumps(s)); print("ANSWER:", t.strip()[:400]); print("truth:", [l for l in doc.split("\n") if l.startswith("Record 5:")][0])
elif mode == "ask":
    mt = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
    s, t, rs = chat([{"role": "user", "content": sys.argv[3]}], mt, temperature=0.0)
    print(json.dumps(s)); print("REASONING:", rs[:1500]); print("ANSWER:", t[:4000])

