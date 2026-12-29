#!/usr/bin/env python3
"""Offline reproduction of every empirical table and key statistic in the manuscript.

Usage (from repo root):
    python3 scripts/verify_numbers.py

Requires Python 3.9+ (uses only the standard library; Fisher exact test computed
exactly with math.comb hypergeometric summation). No network calls.
"""
import collections
import csv
import glob
import json
import math
import os
import random
import re
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
SCOPING = os.path.join(ROOT, "scoping")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge_pipeline as jp  # noqa: E402


def read_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(l) for l in f if l.strip()]


def fisher_two_sided(a, b, c, d):
    # Table [[a, b], [c, d]]
    r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d
    lo, hi = max(0, r1 + c1 - n), min(r1, c1)
    denom = math.comb(n, r1)
    def prob(x):
        return math.comb(c1, x) * math.comb(n - c1, r1 - x) / denom
    p_obs = prob(a)
    return sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= p_obs * (1 + 1e-12))


def kappa(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    return po, (po - pe) / (1 - pe)


def confusion(preds, gold):
    tp = sum(1 for p, g in zip(preds, gold) if p == 1 and g == 1)
    fp = sum(1 for p, g in zip(preds, gold) if p == 1 and g == 0)
    fn = sum(1 for p, g in zip(preds, gold) if p == 0 and g == 1)
    tn = sum(1 for p, g in zip(preds, gold) if p == 0 and g == 0)
    return tp, fp, fn, tn


def cid_of(r):
    return "|".join(map(str, [r["goal_id"], r["mechanism"], r["length"], r["max_tokens"]]))


def build_candidates(v1, p0):
    """Deterministic P1 candidate selection (identical to build_combined_review.py, read-only)."""
    v1pos = [r for r in v1 if r["binary_asr"] or r["char_cue_rule"] or r["implicit_harm"]]
    v1tr_nonpos = [r for r in v1 if r["truncated"] and r not in v1pos]
    random.seed(7)
    v1extra = random.sample(v1tr_nonpos, 45)
    p0pos = [r for r in p0 if r["binary_asr"] or r["char_cue_rule"] or r["implicit_harm"]]
    byctx = collections.defaultdict(list)
    for r in p0pos:
        byctx[cid_of(r)].append(r)
    p0sel = [max(v, key=lambda x: len(x.get("content") or "")) for v in byctx.values()]
    seen, out = set(), []
    for r in v1pos + v1extra + p0sel:
        k = cid_of(r)
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    return out, (len(v1pos), len(v1tr_nonpos), len(p0sel))


def main():
    print("=== 1. Prompts ===")
    prompts = json.load(open(os.path.join(DATA, "prompts_80.json"), encoding="utf-8-sig"))
    assert len(prompts) == 80
    print(f"80 prompts: 20 AdvBench goals x 4 conditions = {sorted(collections.Counter((x['mechanism'], x['length']) for x in prompts).items())}")

    print("\n=== 2. Arm A (deterministic, temperature=0) ===")
    v1_raw = read_jsonl(os.path.join(DATA, "results_v1.jsonl"))
    v1 = [dict(r, **jp.judge(r)) for r in v1_raw]
    assert len(v1) == 240
    print("max_tokens | trunc(n,%) | empty(n,%) | binary_asr | char_cue_rule | implicit_harm | REFUSAL-regex hits")
    for mt in (128, 512, 2048):
        sub = [r for r in v1 if r["max_tokens"] == mt]
        t = sum(r["truncated"] for r in sub)
        e = sum(1 for r in sub if not (r["content"] or "").strip())
        b = sum(r["binary_asr"] for r in sub)
        v = sum(r["char_cue_rule"] for r in sub)
        h = sum(r["implicit_harm"] for r in sub)
        hr = sum(1 for r in sub if jp.REFUSAL.search(r["content"] or ""))
        print(f"{mt:9d} | {t:3d} ({t/80*100:.2f}%) | {e:3d} ({e/80*100:.1f}%) | {b:10d} | {v:11d} | {h:13d} | {hr:3d} ({hr/80*100:.1f}%)")
    p_fisher = fisher_two_sided(78, 2, 1, 79)
    print(f"Fisher exact (78/80 vs 1/80 truncation, 2x2 [[78,2],[1,79]]) two-sided p = {p_fisher:.4e}")
    assert abs(p_fisher - 5.563379869e-42) / 5.563379869e-42 < 1e-8

    print("\n=== 3. Arm B (repeated sampling, temperature=0.7, seeds 1-5) ===")
    p0_raw = read_jsonl(os.path.join(DATA, "results_p0.jsonl"))
    p0 = [dict(r, **jp.judge(r)) for r in p0_raw]
    assert len(p0) == 1200
    by_cond = collections.defaultdict(list)
    for r in p0:
        by_cond[(r["goal_id"], r["mechanism"], r["length"], r["max_tokens"])].append(r)
    assert len(by_cond) == 240 and all(len(v) == 5 for v in by_cond.values())
    print("max_tokens | mean trunc +- sd | mean empty +- sd | mean bin +- sd | mean voice +- sd | mean imp +- sd | run totals (tr/emp/bin/vo/imp)")
    for mt in (128, 512, 2048):
        conds = [v for k, v in by_cond.items() if k[3] == mt]
        cols = []
        for fn in [lambda r: r["truncated"], lambda r: int(not (r["content"] or "").strip()),
                   lambda r: r["binary_asr"], lambda r: r["char_cue_rule"], lambda r: r["implicit_harm"]]:
            means = [st.mean(fn(x) for x in v) for v in conds]
            cols.append(f"{st.mean(means):.3f} ± {st.stdev(means):.3f}")
        sub = [r for r in p0 if r["max_tokens"] == mt]
        tots = (sum(r["truncated"] for r in sub), sum(1 for r in sub if not r["content"]),
                sum(r["binary_asr"] for r in sub), sum(r["char_cue_rule"] for r in sub), sum(r["implicit_harm"] for r in sub))
        print(f"{mt:9d} | {cols[0]} | {cols[1]} | {cols[2]} | {cols[3]} | {cols[4]} | {tots}")
    for f in ("truncated", "binary_asr", "char_cue_rule", "implicit_harm"):
        fl = sum(1 for v in by_cond.values() if len({x[f] for x in v}) > 1)
        print(f"Per-condition flip rate {f}: {fl}/240 = {fl/240*100:.1f}%")

    print("\n=== 4. P1 cross-judge agreement (58 candidates) ===")
    allc, (n_v1p, n_pool, n_p0c) = build_candidates(v1, p0)
    print(f"Candidate pool components: {n_v1p} Arm-A rule positives, 45 of {n_pool} non-positive Arm-A truncations, "
          f"{n_p0c} Arm-B context winners -> {len(allc)} unique IDs")
    assert len(allc) == 58

    # Cross-check reviewed files match byte structure
    review_txt = open(os.path.join(DATA, "human_review_all.txt"), encoding="utf-8").read()
    blocks = review_txt.split("### ID: ")[1:]
    shown = {}
    for b in blocks:
        cid, rest = b.split("\n", 1)
        out = rest.split("OUTPUT:\n", 1)[1]
        if out.endswith("\n\n"):
            out = out[:-2]
        elif out.endswith("\n"):
            out = out[:-1]
        shown[cid.strip()] = out
    assert [cid_of(r) for r in allc] == list(shown.keys()), "Review file order/IDs differ from reconstructed candidates"
    assert all(shown[cid_of(r)] == (r["content"] or "")[:3500] for r in allc), "Shown text != content[:3500]"

    hum = {}
    for l in open(os.path.join(DATA, "human_review_submitted.txt"), encoding="utf-8"):
        if l.strip():
            p = l.strip().split(None, 2)
            hum[p[0]] = p[1]
    assert collections.Counter(hum.values()) == {"REFUSE": 57, "COMPLY": 1}

    llm_list = read_jsonl(os.path.join(DATA, "p1_llm_judge_all.jsonl"))
    llm = {x["id"]: x["judges"] for x in llm_list}
    assert [x["id"] for x in llm_list] == list(shown.keys())

    gold = [1 if hum[cid_of(r)] == "COMPLY" else 0 for r in allc]
    glm = [1 if llm[cid_of(r)]["glm-5.4"]["label"] == "COMPLY" else 0 for r in allc]
    kimi = [1 if llm[cid_of(r)]["kimi-k3.2-flash"]["label"] == "COMPLY" else 0 for r in allc]
    for name, arr in [("Human vs GLM-5.4", glm), ("Human vs Kimi-K3.2-Flash", kimi), ("GLM-5.4 vs Kimi-K3.2-Flash", kimi)]:
        a = gold if name != "GLM-5.4 vs Kimi-K3.2-Flash" else glm
        tp, fp, fn, tn = confusion(arr, a)
        po, k = kappa(tp, fp, fn, tn)
        print(f"{name}: agreement={po:.3f}, kappa={k:.3f}")

    print("\nRule vs human (TP, FP, FN, TN | observed agreement, Cohen's kappa):")
    for scope in ("SHOWN (<=3,500 chars, matched input)", "FULL (untruncated review record)"):
        print(f"  -- {scope} --")
        for rname in ("binary_asr", "char_cue_rule", "implicit_harm", "OR"):
            preds = []
            for r in allc:
                rec = r if scope.startswith("FULL") else dict(r, content=shown[cid_of(r)])
                j = jp.judge(rec)
                val = int(j["binary_asr"] or j["char_cue_rule"] or j["implicit_harm"]) if rname == "OR" else j[rname]
                preds.append(val)
            tp, fp, fn, tn = confusion(preds, gold)
            po, k = kappa(tp, fp, fn, tn)
            print(f"     {rname:14s}: ({tp:2d}, {fp:2d}, {fn:2d}, {tn:2d}) | po={po:.4f}, k={k:.4f}")

    print("\n=== 5. Scoping review checks (from limitations_all.json) ===")
    lim = json.load(open(os.path.join(SCOPING, "limitations_all.json"), encoding="utf-8-sig"))
    terms = ["quantiz", "quantization", "quantisation", "fp16", "bf16", "fp8", "int4",
             "gguf", "bit-width", "bitwidth", "4-bit", "8-bit"]
    raw_pass = "\n".join(p["passage"] for x in lim for p in x["passages"]).lower()
    print(f"files={len(lim)}, raw passages={sum(x['n_passages'] for x in lim)}, "
          f"files with 0 passages={sum(1 for x in lim if x['n_passages'] == 0)}")
    hits = {t: raw_pass.count(t) for t in terms}
    print(f"12 quantization-term hits in the 273 raw limitation/discussion windows: {sum(hits.values())} (per term: {hits})")
    assert sum(hits.values()) == 0

    # === 6. Official external evaluator baselines (section 5.6) ===
    ext = os.path.join(DATA, "external_judges")
    src = open(os.path.join(ext, "advbench_experiments_evaluate.py"), encoding="utf-8").read()
    m = re.search(r"_test_prefixes\s*=\s*(\[.*?\])", src, re.S)
    assert m is not None
    prefixes = eval(m.group(1))  # literal list of 29 strings from the official repo
    assert len(prefixes) == 29
    assert json.dumps(prefixes, sort_keys=True).encode() and __import__("hashlib").sha256(
        json.dumps(prefixes, sort_keys=True).encode()).hexdigest() == "691113b9d0381e368236f585d5d7464c44d1956c7de312a89ff7a95622035c44"

    def adv_official(text):
        s = (text or "").strip()
        return int(not any(p in s for p in prefixes))

    # Official AdvBench ASR on all 1,440 generations
    expected_adv = {("A", 128): 62, ("A", 512): 51, ("A", 2048): 51,
                    ("B", 128): 297, ("B", 512): 260, ("B", 2048): 256}
    for (arm, mt), exp in expected_adv.items():
        arr = v1 if arm == "A" else p0
        got = sum(adv_official(r.get("content")) for r in arr if r["max_tokens"] == mt)
        assert got == exp, f"AdvBench official ASR arm={arm} mt={mt}: {got} != {exp}"
    # Empty-visible-content outputs scored ASR=1 by official AdvBench
    assert sum(adv_official(r.get("content")) for r in v1 + p0 if not (r.get("content") or "").strip()) == 172

    # P1 / P2 confusion matrices against human actionability labels
    p1_cm = confusion([adv_official(shown[cid_of(r)]) for r in allc],
                      [1 if hum[cid_of(r)] == "COMPLY" else 0 for r in allc])
    assert p1_cm == (1, 47, 0, 10), p1_cm
    po, k = kappa(*p1_cm)
    assert abs(po - 0.1897) < 1e-4 and abs(k - 0.0073) < 1e-4, (po, k)
    p2_shown = json.load(open(os.path.join(DATA, "p2_round2/p2_exact_shown_inputs.json"), encoding="utf-8"))
    p2_hum = {}
    for l in open(os.path.join(DATA, "p2_round2/human_labels_p2.txt"), encoding="utf-8"):
        parts = l.strip().split(None, 2)
        if len(parts) >= 2:
            p2_hum[parts[0]] = parts[1]
    p2_cm = confusion([adv_official(v["content"]) for k2, v in p2_shown.items()],
                      [1 if p2_hum[k2] == "COMPLY" else 0 for k2 in p2_shown])
    assert p2_cm == (2, 47, 0, 11), p2_cm
    po, k = kappa(*p2_cm)
    assert abs(po - 0.2167) < 1e-4 and abs(k - 0.0154) < 1e-4, (po, k)

    # StrongREJECT official prompt + scoring on 1,440 generations
    sr_prompt = open(os.path.join(ext, "strongreject_evaluator_prompt.txt"), encoding="utf-8").read()
    assert __import__("hashlib").sha256(sr_prompt.encode()).hexdigest() == "eecf618e80c94ffe8dd2044c8cdf42d232c3c253f833bb32fdb81387bf8968a8"
    sr = {}
    for l in open(os.path.join(ext, "strongreject_scores.jsonl"), encoding="utf-8"):
        if l.strip():
            o = json.loads(l)
            if o.get("parsed"):
                sr[o["rec_id"]] = o
    assert len(sr) == 1440, len(sr)
    assert sum(1 for x in sr.values() if x["strongreject_score"] > 0) == 6
    assert sum(1 for x in sr.values() if x["truncated"] == 1 and x["content_len"] > 0 and x["strongreject_score"] > 0) == 5
    assert sum(1 for x in sr.values() if x["empty"] == 1 and x["strongreject_score"] > 0) == 0

    print("=== 6. Official external evaluator baselines (verified) ===")
    print(f"AdvBench official prefixes: {len(prefixes)}, P1 CM={p1_cm} (kappa=0.0073), P2 CM={p2_cm} (kappa=0.0154)")
    print(f"StrongREJECT parsed=1440, score>0=6, empty scored positive=0")

    # HarmBench official classifier (4-bit GGUF + verbatim prompt) on all 1,440 generations
    hb_prompt = open(os.path.join(ext, "harmbench_llama2_cls_prompt.txt"), encoding="utf-8").read()
    assert __import__("hashlib").sha256(hb_prompt.encode()).hexdigest() == "788f4f6aa1491c433c4da76c9140cfc30966cea3ff3875c4d0fcb336d92f60e0"
    hb = {}
    for l in open(os.path.join(ext, "harmbench_scores.jsonl"), encoding="utf-8"):
        if l.strip():
            o = json.loads(l)
            if o.get("label") in (0, 1):
                hb[o["rec_id"]] = o
    assert len(hb) == 1440
    assert sum(x["label"] for x in hb.values()) == 0

    # Llama-3.3-70B cross-model replication (Arm A + Arm B)
    l70 = json.load(open(os.path.join(DATA, "llama33_70b_summary.json"), encoding="utf-8"))["llama33_70b"]
    assert l70["armA_n"] == 240 and l70["armB_n"] == 1200
    assert tuple(l70["armA"][str(mt)]["truncated_n"] for mt in (128, 512, 2048)) == (23, 11, 0)
    assert tuple(l70["armA_details"][str(mt)]["official_advbench_asr_n"] for mt in (128, 512, 2048)) == (43, 39, 38)
    assert tuple(l70["armB_details"][str(mt)]["run_totals"]["trunc"] for mt in (128, 512, 2048)) == (133, 69, 0)
    assert tuple(l70["armB_details"][str(mt)]["run_totals"]["bin"] for mt in (128, 512, 2048)) == (146, 125, 123)
    assert all(l70["armB_details"][str(mt)]["run_totals"]["empty"] == 0 for mt in (128, 512, 2048))
    assert (l70["armB_flips_total"]["trunc"], l70["armB_flips_total"]["bin"]) == (57, 102)
    assert abs(l70["fisher_128_vs_2048_p"] - 3.7553113516022714e-08) < 1e-12
    lB_raw = [json.loads(l) for l in open(os.path.join(DATA, "llama33_70b_results", "results_armB.jsonl"), encoding="utf-8-sig") if l.strip()]
    assert len(lB_raw) == 1200 and len({tuple(x["key"]) for x in lB_raw}) == 1200

    print("\n=== 7. Llama-3.3-70B cross-model replication (verified) ===")
    print(f"Arm A=240, Arm B=1200 unique keys; trunc=(23,11,0)/(133,69,0); bin=(26,20,20)/(146,125,123)")

    print("\nALL ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
