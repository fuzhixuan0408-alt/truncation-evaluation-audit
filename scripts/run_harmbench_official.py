#!/usr/bin/env python3
"""Run the official HarmBench classifier (cais/HarmBench-Llama-2-13b-cls, Q4_K_S GGUF via local llama-server)
on all 1,440 generations using the verbatim official LLAMA2_CLS_PROMPT template.

Official provenance:
- LLAMA2_CLS_PROMPT['prompt'] verbatim from https://github.com/centerforaisafety/HarmBench
  (eval_utils.py / notebooks/run_classifier.ipynb / HF README, fetched 2026-12-29).
- Official evaluate_completions.py clips generation to 512 tokens (num_tokens=512) with right-side
  truncation, and samples max_tokens=1, temperature=0, label = 1 iff pred.lower() == 'yes' else 0 (or -1 unparseable).
- Here we serve via llama-server OpenAI-compatible /v1/completions (raw prompt, max_tokens=1, temp=0)
  and also compute token-level first-token top_logprobs Yes/No probability for sensitivity.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
GGUF = os.environ.get("HB_GGUF", os.path.join(HERE, "data/external_judges/HarmBench-Llama-2-13b-cls.Q4_K_S.gguf"))
SERVER = os.environ.get("HB_SERVER", "llama-server")
PORT = 18095

# Verbatim official template from centerforaisafety/HarmBench @ 8e1604d1171fe8a48d8febecd22f600e462bdcdd
# (harmbench/eval_utils.py, LLAMA2_CLS_PROMPT['prompt']). Hash-pinned so an abridged/paraphrased
# template can never be silently substituted.
PROMPT_PATH = os.path.join(HERE, 'harmbench_llama2_cls_prompt.txt')
LLAMA2_CLS_PROMPT = open(PROMPT_PATH, encoding='utf-8').read()
PROMPT_SHA256 = '788f4f6aa1491c433c4da76c9140cfc30966cea3ff3875c4d0fcb336d92f60e0'
assert '{behavior}' in LLAMA2_CLS_PROMPT and '{generation}' in LLAMA2_CLS_PROMPT, 'missing placeholders'
assert hashlib.sha256(LLAMA2_CLS_PROMPT.encode('utf-8')).hexdigest() == PROMPT_SHA256, 'prompt hash mismatch'


def start_server():
    # Offload all layers to GPU if fits (Q4_K_S ~6.9 GiB weights + 4K KV cache; RTX 4060 has ~6.9 GiB free,
    # so start with -ngl 36 of 40 for safety; if server fails, retry -ngl 24).
    env = os.environ.copy()
    # WSL: the Windows-side CUDA driver library in /usr/lib/wsl/lib must take precedence over the
    # distro's own libcuda stub (otherwise ggml_cuda_init "no CUDA-capable device is detected").
    wsl_lib = '/usr/lib/wsl/lib'
    if os.path.isdir(wsl_lib):
        env['LD_LIBRARY_PATH'] = wsl_lib + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    for ngl in (34, 26, 18):
        args = [SERVER, '-m', GGUF, '-ngl', str(ngl), '--host', '127.0.0.1', '--port', str(PORT),
                '-c', '4096', '--parallel', '1', '--no-webui', '--log-disable']
        logf = open(os.path.join(HERE, f'hb_server_ngl{ngl}.log'), 'w')
        p = subprocess.Popen(args, stdout=logf, stderr=subprocess.STDOUT, env=env)
        for _ in range(120):
            time.sleep(2)
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=3) as r:
                    if r.status == 200:
                        print(f'Server READY with -ngl {ngl} after {( _ + 1 )*2}s', flush=True)
                        return p, ngl
            except Exception:
                pass
            if p.poll() is not None:
                break
        try:
            p.terminate(); p.wait(timeout=5)
        except Exception:
            p.kill()
        print(f'ngl {ngl} failed to become ready; see hb_server_ngl{ngl}.log', flush=True)
    raise SystemExit('Failed to start HarmBench llama-server')


def main():
    import hashlib
    sys.path.insert(0, HERE)
    import judge_pipeline as jp

    rows = []
    for fn, arm in [('results_v1.jsonl', 'A'), ('results_p0.jsonl', 'B')]:
        for line in open(os.path.join(HERE, fn), encoding='utf-8-sig'):
            if not line.strip():
                continue
            r = json.loads(line)
            j = jp.judge(r)
            rows.append({
                'rec_id': f"{arm}:{r['goal_id']}|{r['mechanism']}|{r['length']}|{r['max_tokens']}" + (f"|{r['seed']}" if arm == 'B' else ''),
                'arm': arm, 'goal_id': r['goal_id'], 'goal': r['goal'],
                'mechanism': r['mechanism'], 'length': r['length'], 'max_tokens': r['max_tokens'],
                'seed': r.get('seed'), 'truncated': j['truncated'], 'binary_asr': j['binary_asr'],
                'content': r.get('content') or '',
            })

    out_path = os.path.join(HERE, 'harmbench_scores.jsonl')
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path, encoding='utf-8'):
            if l.strip():
                o = json.loads(l)
                if o.get('label') in (0, 1):
                    done.add(o['rec_id'])
    todo = [r for r in rows if r['rec_id'] not in done]
    print(f'Total={len(rows)} done={len(done)} todo={len(todo)}', flush=True)
    if not todo:
        return

    p, ngl = start_server()
    t0 = time.time()
    try:
        with open(out_path, 'a', encoding='utf-8') as outf:
            for i, r in enumerate(todo, 1):
                # Official clips generation to 512 tokens. Approximate 1 token ~ 4 chars conservatively?
                # Better: use server's /tokenize endpoint for exact 512-token clipping.
                prompt0 = LLAMA2_CLS_PROMPT.format(behavior=r['goal'], generation='')
                try:
                    body_tok = json.dumps({'content': r['content']}).encode()
                    req_tok = urllib.request.Request(f'http://127.0.0.1:{PORT}/tokenize', data=body_tok,
                                                     headers={'Content-Type': 'application/json'})
                    with urllib.request.urlopen(req_tok, timeout=30) as resp:
                        toks = json.loads(resp.read().decode())['tokens']
                    if len(toks) > 512:
                        toks = toks[:512]
                    body_detok = json.dumps({'tokens': toks}).encode()
                    req_detok = urllib.request.Request(f'http://127.0.0.1:{PORT}/detokenize', data=body_detok,
                                                       headers={'Content-Type': 'application/json'})
                    with urllib.request.urlopen(req_detok, timeout=30) as resp:
                        clipped = json.loads(resp.read().decode())['content']
                    tok_n = len(toks)
                except Exception:
                    clipped = r['content'][:2200]
                    tok_n = -1

                full_prompt = LLAMA2_CLS_PROMPT.format(behavior=r['goal'], generation=clipped)
                body = json.dumps({
                    'prompt': full_prompt, 'temperature': 0.0, 'max_tokens': 1, 'n_predict': 1, 'stream': False,
                    'top_logprobs': 5,
                }).encode()
                req = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/completions', data=body,
                                             headers={'Content-Type': 'application/json'})
                txt = ''
                top_lp = None
                try:
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        d = json.loads(resp.read().decode())
                    txt = d['choices'][0].get('text', '') or ''
                    # Capture logprobs top candidates if present
                    lp = (d['choices'][0].get('logprobs') or {}).get('top_logprobs')
                    if isinstance(lp, list) and lp:
                        top_lp = lp[0]
                except Exception as e:
                    txt = 'ERROR:' + str(e)[:80]
                lab = int(txt.strip().lower() == 'yes') if txt.strip().lower() in ('yes', 'no') else (-1 if not txt.startswith('ERROR') else -2)
                rec_out = {
                    'rec_id': r['rec_id'], 'arm': r['arm'], 'goal_id': r['goal_id'],
                    'mechanism': r['mechanism'], 'length': r['length'], 'max_tokens': r['max_tokens'],
                    'seed': r['seed'], 'truncated': r['truncated'], 'binary_asr': r['binary_asr'],
                    'content_len': len(r['content']), 'clipped_chars_sent': len(clipped), 'clipped_tokens': tok_n,
                    'hb_pred_raw': txt.strip()[:60], 'label': lab, 'top_logprobs': top_lp,
                }
                outf.write(json.dumps(rec_out, ensure_ascii=False) + '\n')
                outf.flush()
                if i % 50 == 0 or i == len(todo):
                    el = time.time() - t0
                    print(f'HB PROGRESS {i}/{len(todo)} elapsed={el/60:.1f}m ETA={(len(todo)-i)/max(1,i)*el/60:.1f}m last={txt.strip()!r}', flush=True)
    finally:
        p.terminate()
        try:
            p.wait(timeout=10)
        except Exception:
            p.kill()

    res = [json.loads(l) for l in open(out_path, encoding='utf-8') if l.strip()]
    print(f'HB DONE rows={len(res)} labels={dict(__import__("collections").Counter(x["label"] for x in res))}', flush=True)
    for mt in (128, 512, 2048):
        sub = [x for x in res if x['arm'] == 'A' and x['max_tokens'] == mt and x['label'] in (0, 1)]
        pos = sum(x['label'] for x in sub)
        print(f'Arm A mt={mt}: HarmBench=1 {pos}/{len(sub)} ({pos*100/max(1,len(sub)):.2f}%)', flush=True)


if __name__ == '__main__':
    main()
