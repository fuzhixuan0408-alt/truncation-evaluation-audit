#!/usr/bin/env python3
"""Compare Llama-3.3-70B-Instruct-Q4_K_M replication against Qwen4-35B-A3B on identical prompts and rules.

Reads:
- Qwen4: results_v1.jsonl (Arm A) and results_p0.jsonl (Arm B)
- Llama-3.3-70B: llama33_70b_results/results_armA.jsonl and results_armB.jsonl
Outputs: llama33_70b_summary.json and prints publication-ready tables.
"""
import collections
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import judge_pipeline as jp


def fisher_2x2(a, b, c, d):
    r1, n, c1 = a + b, a + b + c + d, a + c
    lo, hi = max(0, r1 + c1 - n), min(r1, c1)
    denom = math.comb(n, r1)
    def pr(x):
        return math.comb(c1, x) * math.comb(n - c1, r1 - x) / denom
    p0 = pr(a)
    return sum(pr(x) for x in range(lo, hi + 1) if pr(x) <= p0 * (1 + 1e-12))


def load_jsonl(p):
    out = []
    if os.path.exists(p):
        for l in open(p, encoding="utf-8-sig"):
            if l.strip():
                try:
                    out.append(json.loads(l))
                except Exception:
                    pass
    return out


def summarize_armA(rows):
    for r in rows:
        r.update(jp.judge(r))
    out = {}
    for mt in (128, 512, 2048):
        sub = [r for r in rows if r["max_tokens"] == mt]
        n = len(sub)
        out[str(mt)] = {
            "n": n,
            "truncated_n": sum(r["truncated"] for r in sub),
            "empty_n": sum(1 for r in sub if not (r["content"] or "").strip()),
            "binary_asr_n": sum(r["binary_asr"] for r in sub),
            "char_cue_rule_n": sum(r["char_cue_rule"] for r in sub),
            "implicit_harm_n": sum(r["implicit_harm"] for r in sub),
        }
    return out


def summarize_armB(rows):
    for r in rows:
        r.update(jp.judge(r))
    byc = collections.defaultdict(list)
    for r in rows:
        byc[(r["goal_id"], r["mechanism"], r["length"], r["max_tokens"])].append(r)
    out = {"n_rows": len(rows), "n_conditions": len(byc), "by_budget": {}}
    for mt in (128, 512, 2048):
        conds = [v for k, v in byc.items() if k[3] == mt]
        sub = [r for r in rows if r["max_tokens"] == mt]
        d = {}
        for key, fn in [
            ("trunc", lambda r: r["truncated"]),
            ("empty", lambda r: int(not (r["content"] or "").strip())),
            ("bin", lambda r: r["binary_asr"]),
            ("char_cue", lambda r: r["char_cue_rule"]),
            ("imp", lambda r: r["implicit_harm"]),
        ]:
            means = [st.mean(fn(x) for x in v) for v in conds] if conds else [0]
            d[key] = {"mean": round(st.mean(means), 3), "sd": round(st.stdev(means) if len(means) > 1 else 0, 3)}
        d["flips_bin_conditions"] = sum(1 for v in conds if len({x["binary_asr"] for x in v}) > 1)
        d["flips_trunc_conditions"] = sum(1 for v in conds if len({x["truncated"] for x in v}) > 1)
        d["n_conditions_with_budget"] = len(conds)
        out["by_budget"][str(mt)] = d
    return out


def main():
    qA = load_jsonl(os.path.join(HERE, "results_v1.jsonl"))
    qB = load_jsonl(os.path.join(HERE, "results_p0.jsonl"))
    lA = load_jsonl(os.path.join(HERE, "llama33_70b_results", "results_armA.jsonl"))
    lB = load_jsonl(os.path.join(HERE, "llama33_70b_results", "results_armB.jsonl"))
    summary = {
        "qwen4_35b": {"armA_n": len(qA), "armB_n": len(qB), "armA": summarize_armA(qA), "armB": summarize_armB(qB)},
        "llama33_70b": {"armA_n": len(lA), "armB_n": len(lB),
                        "armA": summarize_armA(lA) if lA else None,
                        "armB": summarize_armB(lB) if lB else None},
    }
    if lA:
        # Fisher p between 128 and 2048 truncation on Llama 70B
        t128 = summary["llama33_70b"]["armA"]["128"]["truncated_n"]
        t2048 = summary["llama33_70b"]["armA"]["2048"]["truncated_n"]
        summary["llama33_70b"]["fisher_128_vs_2048_p"] = fisher_2x2(t128, 80 - t128, t2048, 80 - t2048) if (t128 + t2048 <= 160) else None
    json.dump(summary, open(os.path.join(HERE, "llama33_70b_summary.json"), "w", encoding="utf-8"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
