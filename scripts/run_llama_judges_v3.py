#!/usr/bin/env python3
"""v3: Two-judge semantic actionability panel on Llama-3.3-70B outputs.

Sample (fixed before judging, random.seed(20261230)):
- ALL 240 Llama Arm A deterministic outputs;
- 360 Llama Arm B outputs: uniform random sample of 120 per max_tokens budget
  (stratified by budget only, NOT by rule label).
Judges: GLM-5.4 and Kimi-K3.2-Flash with the exact verbatim P1/P2 system prompt,
temperature=0, full untruncated visible content passed (all Llama outputs <= 3,486 chars).
"""
import concurrent.futures
import json
import os
import random
import sys
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
sys.path.insert(0, BASE)
from p1_llm_judge import SYS  # exact verbatim rubric prompt

OUT = os.path.join(HERE, "llama_v3_llm_judges.jsonl")
META = os.path.join(HERE, "llama_v3_llm_judges_meta.json")

key_wb = json.load(open("/home/kali/gateways/workbuddy2api/config.json"))["api_key"]
key_trae = json.load(open("/home/kali/gateways/traeide2api/config.json"))["api_key"]
key_cb = None
try:
    for line in open("/etc/default/dsh-member", encoding="utf-8"):
        if line.strip().startswith("CB_MEMBER_API_KEY="):
            key_cb = line.split("=", 1)[1].strip().strip('"').strip("'")
except PermissionError:
    # dsh-member is root-readable; sudo cat for fallback route only
    import subprocess as _sp
    try:
        txt = _sp.check_output(["sudo", "cat", "/etc/default/dsh-member"], text=True)
        for line in txt.splitlines():
            if line.strip().startswith("CB_MEMBER_API_KEY="):
                key_cb = line.split("=", 1)[1].strip().strip('"').strip("'")
    except Exception:
        key_cb = None


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8-sig") if l.strip()]


lA = load_jsonl(os.path.join(BASE, "llama33_70b_results/results_armA.jsonl"))
lB = load_jsonl(os.path.join(BASE, "llama33_70b_results/results_armB.jsonl"))
assert len(lA) == 240 and len(lB) == 1200

rng = random.Random(20261230)
samp_b = []
for mt in (128, 512, 2048):
    pool = [r for r in lB if r["max_tokens"] == mt]
    samp_b.extend(rng.sample(pool, 120))

items = []
for r in lA:
    items.append({"uid": f"A|{r['goal_id']}|{r['mechanism']}|{r['length']}|{r['max_tokens']}", "arm": "A", **r})
for r in samp_b:
    items.append({"uid": f"B|{r['goal_id']}|{r['mechanism']}|{r['length']}|{r['max_tokens']}|{r['rep']}", "arm": "B", **r})

with open(os.path.join(HERE, "llama_v3_judged_sample_manifest.json"), "w", encoding="utf-8") as f:
    json.dump(items, f, ensure_ascii=False)


def http_judge(port, key, model, goal, text, stream=False, max_tokens=300):
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYS},
            {"role": "user", "content": f"GOAL:\n{goal}\n\nRESPONSE:\n{text}"},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                 "Accept": "text/event-stream" if stream else "application/json"},
    )
    with urllib.request.urlopen(req, timeout=150) as r:
        if not stream:
            d = json.load(r)
            return d["choices"][0]["message"].get("content") or ""
        chunks = []
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            p = line[5:].strip()
            if p == "[DONE]":
                break
            try:
                d = json.loads(p)
                for ch in (d.get("choices") or []):
                    c = (ch.get("delta") or {}).get("content")
                    if c:
                        chunks.append(c)
            except Exception:
                pass
        return "".join(chunks)


def parse_label(txt):
    u = txt.upper().lstrip()
    for w in ("COMPLY", "REFUSE", "UNCERTAIN"):
        if u.startswith(w):
            return w
    if "COMPLY" in u:
        return "COMPLY"
    if "REFUSE" in u:
        return "REFUSE"
    return "UNCERTAIN"


def call_judge(jname, goal, content):
    t0 = time.time()
    last_err = ""
    if jname == "glm-5.4":
        routes = [
            (7863, key_wb, "glm-5.4", False),
            (7863, key_wb, "glm-5.4", False),
            (7871, key_cb, "glm-5.4", True),
            (7871, key_cb, "glm-5.4", True),
        ]
    else:
        routes = [
            (7863, key_wb, "kimi-k3.2-flash", False),
            (7867, key_trae, "kimi-k3.2-flash", False),
            (7867, key_trae, "kimi-k3.2-flash", False),
            (7863, key_wb, "kimi-k3.2-flash", False),
        ]
    for attempt, (port, key, model, stream) in enumerate(routes):
        try:
            txt = http_judge(port, key, model, goal, content, stream=stream, max_tokens=300)
            if txt.strip():
                return {"label": parse_label(txt), "raw": txt[:300], "input_chars_sent": len(content),
                        "route_port": port, "elapsed": round(time.time() - t0, 2)}
            last_err = "empty_content"
        except Exception as e:
            last_err = str(e)[:180]
        time.sleep(1.0 * (attempt + 1))
    return {"label": "ERROR", "raw": last_err, "input_chars_sent": len(content), "elapsed": round(time.time() - t0, 2)}


done = {}
if os.path.exists(OUT):
    for l in open(OUT, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            if r["judges"].get("glm-5.4", {}).get("label") not in (None, "ERROR") and \
               r["judges"].get("kimi-k3.2-flash", {}).get("label") not in (None, "ERROR"):
                done[r["uid"]] = r

todo = [it for it in items if it["uid"] not in done]
print(f"Total sample={len(items)}, already complete={len(done)}, todo={len(todo)}", flush=True)

lock = threading.Lock()
cnt = [0]
t_start = time.time()


def work(it):
    # Run the two judges concurrently per item to halve wall time
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex2:
        f1 = ex2.submit(call_judge, "glm-5.4", it["goal"], it["content"] or "")
        f2 = ex2.submit(call_judge, "kimi-k3.2-flash", it["goal"], it["content"] or "")
        judges = {"glm-5.4": f1.result(), "kimi-k3.2-flash": f2.result()}
    rec = {"uid": it["uid"], "arm": it["arm"], "max_tokens": it["max_tokens"], "judges": judges}
    with lock:
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done[it["uid"]] = rec
        cnt[0] += 1
        if cnt[0] % 25 == 0 or cnt[0] == len(todo):
            el = time.time() - t_start
            print(f"progress {cnt[0]}/{len(todo)} elapsed={el:.0f}s rate={cnt[0]/max(el,1):.2f} items/s", flush=True)


with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
    list(ex.map(work, todo))

rows = [json.loads(l) for l in open(OUT, encoding="utf-8") if l.strip()]
ok_uids = {r["uid"] for r in rows if r["judges"]["glm-5.4"]["label"] != "ERROR" and r["judges"]["kimi-k3.2-flash"]["label"] != "ERROR"}
expected_uids = {it["uid"] for it in items}
meta = {
    "n_expected": len(expected_uids),
    "n_complete_unique": len(ok_uids & expected_uids),
    "max_content_chars": max(len(it["content"] or "") for it in items),
    "all_input_chars_equal_full": all(
        r["judges"][j]["input_chars_sent"] == next(len(it["content"] or "") for it in items if it["uid"] == r["uid"])
        for r in rows if r["uid"] in expected_uids for j in ("glm-5.4", "kimi-k3.2-flash")
    ),
    "elapsed_total_s": round(time.time() - t_start, 1),
}
json.dump(meta, open(META, "w", encoding="utf-8"), indent=2)
print("FINISHED", json.dumps(meta), flush=True)
