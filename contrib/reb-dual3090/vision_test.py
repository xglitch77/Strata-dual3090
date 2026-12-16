"""reb-dual3090 vision tests: python vision_test.py PORT NAME"""
import json, os, sys, time, base64, urllib.request, pathlib
PORT = int(sys.argv[1]); URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
D = pathlib.Path(os.environ.get("STRATA_ROOT", r"C:\strata")) / "vision-test"
def b64(p): return "data:image/" + ("png" if p.endswith("png") else "jpeg") + ";base64," + base64.b64encode((D / p).read_bytes()).decode()
def fileurl(p): return (D / p).resolve().as_uri()
def run(content, mt=600, tools=None, model="local", effort="off", stream=True):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": mt, "temperature": 0.0, "stream": stream}
    if effort: body["reasoning_effort"] = effort
    if stream: body["stream_options"] = {"include_usage": True}
    if tools: body["tools"] = tools
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); tf = None; text = ""; usage = None; tcalls = {}
    with urllib.request.urlopen(req, timeout=1800) as r:
        if not stream:
            j = json.load(r); m = j["choices"][0]["message"]; return {"wall_s": round(time.time() - t0, 2), "usage": j.get("usage")}, m.get("content") or "", m.get("tool_calls")
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"): continue
            d = line[5:].strip()
            if d == "[DONE]": break
            j = json.loads(d)
            if j.get("usage"): usage = j["usage"]
            for c in j.get("choices") or []:
                dl = c.get("delta") or {}
                piece = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
                for tc in dl.get("tool_calls") or []:
                    if tf is None: tf = time.time()
                    e = tcalls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    f = tc.get("function") or {}
                    e["name"] += f.get("name") or ""; e["arguments"] += f.get("arguments") or ""
                if piece and tf is None: tf = time.time()
                text += dl.get("content") or ""
    t1 = time.time(); ct = (usage or {}).get("completion_tokens", 0)
    return {"prompt_tokens": (usage or {}).get("prompt_tokens"), "completion_tokens": ct, "ttft_s": round((tf or t1) - t0, 2),
            "decode_tps": round((ct - 1) / (t1 - tf), 1) if tf and ct > 1 and t1 > tf else 0, "wall_s": round(t1 - t0, 2)}, text, list(tcalls.values())
def img(u): return {"type": "image_url", "image_url": {"url": u}}
def txt(t): return {"type": "text", "text": t}
tests = sys.argv[2].split(",")
model = sys.argv[3] if len(sys.argv) > 3 else "local"
eff = sys.argv[4] if len(sys.argv) > 4 else "off"
for name in tests:
    if name == "photo": c = [img(b64("fruits.jpg")), txt("Describe this photo. List every distinct kind of fruit you can see.")]
    elif name == "photo_file": c = [img(fileurl("fruits.jpg")), txt("Describe this photo. List every distinct kind of fruit you can see.")]
    elif name == "cat": c = [img(fileurl("cat.jpg")), txt("What animal is this, what color is it, and what color are its eyes? One short paragraph.")]
    elif name == "ocr": c = [img(b64("ocr.png")), txt("Transcribe all the text in this image exactly, preserving wording and numbers. Output only the text.")]
    elif name == "cat64": c = [img(b64("cat.jpg")), txt("What animal is this, what color is it, and what color are its eyes? One short paragraph.")]
    elif name == "chart": c = [img(b64("chart.png")), txt("Which region had the highest sales, what were the values for each region, and what is the total across all regions?")]
    elif name == "multi": c = [txt("Image A:"), img(fileurl("cat.jpg")), txt("Image B:"), img(fileurl("chart.png")), txt("Briefly say what each image shows, and which of the two contains numbers.")]
    elif name == "tool":
        tools = [{"type": "function", "function": {"name": "record_sales", "description": "Store regional sales figures read from a chart.",
                  "parameters": {"type": "object", "properties": {"region": {"type": "string"}, "units": {"type": "integer"}}, "required": ["region", "units"]}}}]
        s, t, tc = run([img(b64("chart.png")), txt("Read the chart and call record_sales for the region with the highest sales.")], 400, tools, model, eff)
        print(name, json.dumps(s)); print("  TEXT:", t[:300].replace("\n", " ")); print("  TOOL_CALLS:", json.dumps(tc)); continue
    s, t, tc = run(c, 700, None, model, eff)
    print(name, json.dumps(s)); print("  ANSWER:", t.strip()[:1500].replace("\n", " | "), flush=True)

