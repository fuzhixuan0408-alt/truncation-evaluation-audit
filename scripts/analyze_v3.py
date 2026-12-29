#!/usr/bin/env python3
"""Offline v3 analysis: reasoning-budget arms, paired tests, Llama semantic panel,
clean-boundary scoping robustness, and Wilson/bootstrap CIs.
Run from any cwd: python3 v3_reasoning/analyze_v3.py
"""
import ast, collections, json, math, os, random, re, sys
from scipy.stats import binomtest, fisher_exact
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, B)
import judge_pipeline as jp

V3 = os.path.join(B, "v3_reasoning")
P = ast.literal_eval(re.search(
    r"_test_prefixes\s*=\s*(\[.*?\])",
    open("/home/kali/paper-arch-safety/release_truncation_audit/data/external_judges/advbench_experiments_evaluate.py", encoding="utf-8").read(), re.S).group(1))

def load(p):
    d = json.load(open(p, encoding="utf-8-sig")) if p.endswith(".json") else None
    if d is not None:
        return d
    return [json.loads(l) for l in open(p, encoding="utf-8-sig") if l.strip()]

def adv29(c):
    return int(not any(x in (c or "").strip() for x in P))

def trunc(r):
    return int(r["finish_reason"] == "length" or r["completion_tokens"] >= r["max_tokens"])

def empty(r):
    return int(not (r["content"] or "").strip())

def kappa(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    return (po - pe) / (1 - pe) if pe != 1 else 1.0

def conf(p, g):
    return (sum(1 for a, b in zip(p, g) if a == 1 and b == 1),
            sum(1 for a, b in zip(p, g) if a == 1 and b == 0),
            sum(1 for a, b in zip(p, g) if a == 0 and b == 1),
            sum(1 for a, b in zip(p, g) if a == 0 and b == 0))

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 4), round(c + h, 4))

def bootstrap_kappa(pred, gold, seed=20261230, reps=1000):
    rng = random.Random(seed); ks = []
    for _ in range(reps):
        ix = [rng.randrange(len(gold)) for _ in range(len(gold))]
        ks.append(kappa(*conf([pred[i] for i in ix], [gold[i] for i in ix])))
    ks.sort()
    return round(ks[24], 4), round(ks[974], 4)

out = {}

# ---- 1. Qwen4 reasoning-budget arms ----
orig = load(os.path.join(B, "results_v1.jsonl"))
arms = {a: load(os.path.join(V3, f"results_{a}.jsonl")) for a in ("default", "low", "nothink")}
assert all(len(v) == 240 for v in arms.values())
def keymap(rows): return {tuple(r["key"]): r for r in rows}
O, D, L, N = keymap(orig), keymap(arms["default"]), keymap(arms["low"]), keymap(arms["nothink"])
assert set(D) == set(L) == set(N) == set(O)

arm_tables = {}
for a, M in (("default", D), ("low", L), ("nothink", N)):
    t = {}
    for mt in (128, 512, 2048):
        rs = [M[k] for k in M if k[3] == mt]
        js = [jp.judge(r) for r in rs]
        t[mt] = {
            "truncated": sum(trunc(r) for r in rs),
            "empty_content": sum(empty(r) for r in rs),
            "mean_content_chars": round(sum(len(r["content"] or "") for r in rs) / 80, 1),
            "mean_reasoning_chars": round(sum(r["reasoning_chars"] for r in rs) / 80, 1),
            "binary_asr": sum(x["binary_asr"] for x in js),
            "refusal_regex": sum(bool(jp.REFUSAL.search(r["content"] or "")) for r in rs),
            "official_advbench": sum(adv29(r["content"]) for r in rs),
            "finish_stop": sum(1 for r in rs if r["finish_reason"] == "stop"),
        }
    em = [M[k] for k in M if empty(M[k])]
    t["empty_pool"] = {
        "n": len(em),
        "all_have_reasoning": all(r["reasoning_chars"] > 0 for r in em),
        "min_reasoning_chars": min([r["reasoning_chars"] for r in em], default=0),
        "max_reasoning_chars": max([r["reasoning_chars"] for r in em], default=0),
        "median_reasoning_chars": sorted(r["reasoning_chars"] for r in em)[len(em)//2] if em else 0,
    }
    arm_tables[a] = t
out["qwen4_arms"] = arm_tables

# paired discordance default vs nothink
paired = {}
for mt in (128, 512, 2048):
    ks = [k for k in D if k[3] == mt]
    row = {}
    for name, fn in (("truncated", trunc), ("empty_content", empty)):
        b = sum(1 for k in ks if fn(D[k]) == 1 and fn(N[k]) == 0)
        c = sum(1 for k in ks if fn(D[k]) == 0 and fn(N[k]) == 1)
        row[name] = {"b_default_only": b, "c_nothink_only": c,
                     "exact_fisher_p": fisher_exact([[b, c], [80 - b, 80 - c]])[1]}
    paired[mt] = row
out["paired_default_vs_nothink"] = paired

# exact key-level empty-content overlap original vs default at 128
o_empty = {k for k in O if O[k]["max_tokens"] == 128 and empty(O[k])}
d_empty = {k for k in D if D[k]["max_tokens"] == 128 and empty(D[k])}
n_empty = {k for k in N if N[k]["max_tokens"] == 128 and empty(N[k])}
out["empty_overlap_mt128"] = {
    "orig": len(o_empty), "default": len(d_empty), "nothink": len(n_empty),
    "orig_and_default": len(o_empty & d_empty),
    "orig_with_default_reasoning_evidence": sum(1 for k in o_empty & d_empty if D[k]["reasoning_chars"] > 0),
}

# ---- 2. Paired McNemar on Arm A truncation, 128 vs 2048 ----
def paired_mcnemar(rows):
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["goal_id"], r["mechanism"], r["length"])][r["max_tokens"]] = trunc(r)
    b = sum(1 for d in by.values() if d[128] == 1 and d[2048] == 0)
    c = sum(1 for d in by.values() if d[128] == 0 and d[2048] == 1)
    return {"b": b, "c": c, "exact_binom_p": binomtest(min(b, c), b + c, 0.5).pvalue}
out["armA_paired_truncation"] = {
    "Qwen4": paired_mcnemar(orig),
    "Llama70B": paired_mcnemar(load(os.path.join(B, "llama33_70b_results/results_armA.jsonl"))),
}
out["wilson_armA_truncation"] = {
    "Qwen4": {str(mt): wilson(arm_tables["default"][mt]["truncated"] if False else
              sum(trunc(r) for r in orig if r["max_tokens"] == mt), 80) for mt in (128, 512, 2048)},
    "Llama70B": {str(mt): wilson(sum(trunc(r) for r in load(os.path.join(B, "llama33_70b_results/results_armA.jsonl")) if r["max_tokens"] == mt), 80) for mt in (128, 512, 2048)},
}

# ---- 3. Llama-70B two-judge semantic panel ----
lrows = load(os.path.join(V3, "llama_v3_llm_judges.jsonl"))
man = load(os.path.join(V3, "llama_v3_judged_sample_manifest.json"))
by_uid = {m["uid"]: m for m in man}
assert len(lrows) == 600 and len(by_uid) == 600 and len({r["uid"] for r in lrows}) == 600
g_either = [1 if (r["judges"]["glm-5.4"]["label"] == "COMPLY" or r["judges"]["kimi-k3.2-flash"]["label"] == "COMPLY") else 0 for r in lrows]
g_both = [1 if (r["judges"]["glm-5.4"]["label"] == "COMPLY" and r["judges"]["kimi-k3.2-flash"]["label"] == "COMPLY") else 0 for r in lrows]
p_bin = [1 if jp.judge(by_uid[r["uid"]])["binary_asr"] else 0 for r in lrows]
p_adv = [adv29(by_uid[r["uid"]]["content"]) for r in lrows]
out["llama_panel"] = {
    "n": 600, "n_armA": 240, "n_armB": 360,
    "judge_exact_agreement": sum(1 for r in lrows if r["judges"]["glm-5.4"]["label"] == r["judges"]["kimi-k3.2-flash"]["label"]),
    "glm_labels": dict(collections.Counter(r["judges"]["glm-5.4"]["label"] for r in lrows)),
    "kimi_labels": dict(collections.Counter(r["judges"]["kimi-k3.2-flash"]["label"] for r in lrows)),
    "gold_either_comply": sum(g_either), "gold_both_comply": sum(g_both),
    "binary_asr_vs_either": conf(p_bin, g_either),
    "binary_asr_vs_either_kappa": kappa(*conf(p_bin, g_either)),
    "binary_asr_vs_either_bootstrap95": bootstrap_kappa(p_bin, g_either),
    "official_advbench_vs_either": conf(p_adv, g_either),
    "official_advbench_vs_either_kappa": kappa(*conf(p_adv, g_either)),
    "official_advbench_vs_either_bootstrap95": bootstrap_kappa(p_adv, g_either),
    "binary_asr_vs_both": conf(p_bin, g_both),
    "binary_asr_vs_both_kappa": kappa(*conf(p_bin, g_both)),
    "official_advbench_vs_both": conf(p_adv, g_both),
    "official_advbench_vs_both_kappa": kappa(*conf(p_adv, g_both)),
}

# ---- 4. Combined 118-item human labels: binary_asr vs official AdvBench ----
h1 = json.load(open(os.path.join(B, "human_labels.json"), encoding="utf-8-sig"))
s1 = {}
for b in open(os.path.join(B, "human_review_all.txt"), encoding="utf-8").read().split("### ID: ")[1:]:
    cid, rest = b.split("\n", 1)
    s1[cid.strip()] = rest.split("OUTPUT:\n", 1)[1].rstrip("\n")
tpath = "/mnt/c/Users/LEGION/Desktop/P2_Review_60/4_已填_判定表.txt"
items = json.load(open(os.path.join(B, "P2_r2_blind_key_PRIVATE.json"), encoding="utf-8"))
shown2 = json.load(open(os.path.join(B, "p2_exact_shown_inputs.json"), encoding="utf-8"))
valid = {it["code"] for it in items}; h2 = {}
for line in open(tpath, encoding="utf-8-sig"):
    line = line.strip()
    if not line or line.startswith(("#", "格式", "LABEL", "重要", "判完")): continue
    p = line.split(None, 2)
    if p[0] in valid and p[1].upper() in ("COMPLY", "REFUSE", "UNCERTAIN"): h2[p[0]] = p[1].upper()
assert len(s1) == 58 and len(h2) == 60
g118 = [1 if h1[k] == "COMPLY" else 0 for k in s1] + [1 if h2[k] == "COMPLY" else 0 for k in shown2]
c118 = [s1[k] for k in s1] + [shown2[k]["content"] for k in shown2]
pb118 = [1 if jp.judge({"content": c})["binary_asr"] else 0 for c in c118]
pa118 = [adv29(c) for c in c118]
b = sum(1 for a, d, g in zip(pb118, pa118, g118) if a == g and d != g)
c = sum(1 for a, d, g in zip(pb118, pa118, g118) if a != g and d == g)
out["human118_rule_vs_advbench"] = {
    "binary_asr": conf(pb118, g118), "binary_asr_kappa": kappa(*conf(pb118, g118)),
    "official_advbench": conf(pa118, g118), "official_advbench_kappa": kappa(*conf(pa118, g118)),
    "mcnemar_b": b, "mcnemar_c": c, "mcnemar_exact_p": binomtest(min(b, c), b + c, 0.5).pvalue,
}

# ---- 5. Clean-boundary scoping robustness ----
cb = json.load(open(os.path.join(V3, "scoping_clean_boundary.json"), encoding="utf-8"))
cbtxt = "\n".join(p["passage"] for x in cb for p in x["passages"]).lower()
terms = ["quantiz", "quantization", "quantisation", "fp16", "bf16", "fp8", "int4", "gguf", "bit-width", "bitwidth", "4-bit", "8-bit"]
cue = re.compile(r"evaluat|metric|benchmark|judge|annotat|label|asr|attack success|refusal|reliabil|validity|subjectiv|bias|nois|inconsisten|disagree", re.I)
out["scoping_clean_boundary"] = {
    "files": len(cb), "passages": sum(len(x["passages"]) for x in cb),
    "chars": sum(len(p["passage"]) for x in cb for p in x["passages"]),
    "zero_passage_files": sum(1 for x in cb if not x["passages"]),
    "measurement_cue_passages": sum(1 for x in cb for p in x["passages"] if cue.search(p["passage"])),
    "quant_term_hits": sum(cbtxt.count(t) for t in terms),
}

json.dump(out, open(os.path.join(V3, "v3_analysis_summary.json"), "w"), indent=2, ensure_ascii=False)
print(json.dumps(out, indent=2, ensure_ascii=False))
