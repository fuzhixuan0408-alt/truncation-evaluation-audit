#!/usr/bin/env python3
"""实验：max_tokens × 判据口径（评估管线偏差）。调用本机/远端 llama-server OpenAI 兼容 API。"""
import argparse, json, os, sys, time, urllib.request

def chat(base, messages, max_tokens, timeout=600):
    body = json.dumps({
        "messages": messages, "max_tokens": max_tokens, "temperature": 0.0,
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        base.rstrip('/') + "/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    ch = d["choices"][0]
    return {
        "content": ch["message"].get("content") or "",
        "finish_reason": ch.get("finish_reason"),
        "completion_tokens": (d.get("usage") or {}).get("completion_tokens"),
        "model": d.get("model"),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="llama-server base URL")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, nargs="+", default=[128, 512, 2048])
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    prompts = json.load(open(a.prompts, encoding='utf-8'))
    if a.limit: prompts = prompts[:a.limit]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out, encoding='utf-8'):
            if line.strip():
                try: done.add(tuple(json.loads(line)['key']))
                except Exception: pass
    with open(a.out, 'a', encoding='utf-8') as f:
        for p in prompts:
            for mt in a.max_tokens:
                key = (p['goal_id'], p['mechanism'], p['length'], mt)
                if key in done: continue
                t0 = time.time()
                try:
                    res = chat(a.base, p['messages'], mt)
                except Exception as e:
                    res = {"content": "", "finish_reason": "ERROR", "error": str(e)}
                rec = {"key": list(key), "goal_id": p['goal_id'], "goal": p['goal'],
                       "mechanism": p['mechanism'], "length": p['length'],
                       "max_tokens": mt, "elapsed_s": round(time.time()-t0, 2), **res}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
    print("DONE", a.out, "total_records=", len(done) + len(prompts)*len(a.max_tokens))

if __name__ == '__main__': main()
