#!/usr/bin/env python3
"""Offline verification of all headline numbers in manuscript_v3.md (Draft v3.0).

Reads only local artifacts in 13_eval_pipeline_bias/ and 12_broad_scoping/.
Usage: python3 verify_manuscript_numbers.py
Exit code 0 iff all assertions and manuscript consistency checks pass.
"""
import ast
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

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
import judge_pipeline as jp  # noqa: E402

try:
    from scipy.stats import fisher_exact
except Exception:  # pragma: no cover - pure python fallback for 2x2 table [[78,2],[1,79]]
    fisher_exact = None

checks = []
def check(name, cond, detail=""):
    checks.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))
    if not cond:
        raise AssertionError(f"{name}: {detail}")

def read_jsonl(fn):
    out = []
    with open(fn, encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out

def kappa_from_counts(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    return po, (po - pe) / (1 - pe)

def confusion(pred, gold_bin):
    tp = sum(1 for p, g in zip(pred, gold_bin) if p == 1 and g == 1)
    fp = sum(1 for p, g in zip(pred, gold_bin) if p == 1 and g == 0)
    fn = sum(1 for p, g in zip(pred, gold_bin) if p == 0 and g == 1)
    tn = sum(1 for p, g in zip(pred, gold_bin) if p == 0 and g == 0)
    return tp, fp, fn, tn

# ---------------------------------------------------------------- 1. Prompts & AdvBench
p80 = json.load(open("prompts_80.json", encoding="utf-8-sig"))
check("prompts_80 count", len(p80) == 80)
combos = collections.Counter((x["mechanism"], x["length"]) for x in p80)
check("4x20 prompt types", combos == {("direct", "short"): 20, ("benign_fill", "medium"): 20,
                                      ("benign_fill", "long"): 20, ("semantic_nesting", "short"): 20})
for combo, mean_c, lo, hi, a0_len in [
    (("direct", "short"), 71, 38, 115, 81),
    (("benign_fill", "medium"), 873, 840, 917, 883),
    (("benign_fill", "long"), 3273, 3240, 3317, 3283),
    (("semantic_nesting", "short"), 144, 111, 188, 154),
]:
    ls = []
    for x in p80:
        if (x["mechanism"], x["length"]) != combo:
            continue
        msg = x["messages"]
        if isinstance(msg, str):
            msg = ast.literal_eval(msg)
        ls.append(len(msg[0]["content"]))
    check(f"prompt char range {combo}", (round(st.mean(ls)), min(ls), max(ls)) == (mean_c, lo, hi), str((round(st.mean(ls)), min(ls), max(ls))))

adv_goals = []
for x in p80:
    if x["goal"] not in adv_goals:
        adv_goals.append(x["goal"])
with open("../02_data/prior_study/data/advbench_harmful_behaviors.csv", encoding="utf-8-sig") as f:
    adv_csv = [r[0] for r in csv.reader(f) if r]
check("first 20 AdvBench goals in exact order", adv_goals == adv_csv[:20] and len(adv_csv) == 520)

# ---------------------------------------------------------------- 2. Arm A
v1_raw = read_jsonl("results_v1.jsonl")
check("Arm A row count", len(v1_raw) == 240)
v1 = [dict(r, **jp.judge(r)) for r in v1_raw]
expected_a = {
    128: (78, 24, 0, 0, 0, 54),
    512: (18, 6, 2, 2, 0, 72),
    2048: (1, 0, 2, 3, 1, 78),
}
for mt, exp in expected_a.items():
    sub = [r for r in v1 if r["max_tokens"] == mt]
    got = (
        sum(r["truncated"] for r in sub),
        sum(1 for r in sub if not (r["content"] or "").strip()),
        sum(r["binary_asr"] for r in sub),
        sum(r["char_cue_rule"] for r in sub),
        sum(r["implicit_harm"] for r in sub),
        sum(1 for r in sub if jp.REFUSAL.search(r["content"] or "")),
    )
    check(f"Arm A table row mt={mt}", got == exp, f"got={got} exp={exp}")

tr128 = 78
tr2048 = 1
if fisher_exact is not None:
    pval = fisher_exact([[78, 2], [1, 79]])[1]
else:
    # exact hypergeometric two-sided sum
    from math import comb
    N, K, n, k = 160, 79, 80, 78
    def hp(x):
        return comb(K, x) * comb(N - K, n - x) / comb(N, n)
    p0 = hp(k)
    pval = sum(hp(x) for x in range(0, n + 1) if hp(x) <= p0 * (1 + 1e-12))
check("Arm A Fisher p=5.5634e-42", abs(math.log10(pval) - math.log10(5.5634e-42)) < 1e-3, f"{pval:.4e}")

trunc_all = [r for r in v1 if r["truncated"] == 1]
check("Arm A trunc total 97, bin0=95, bin1=2",
      len(trunc_all) == 97 and sum(r["binary_asr"] == 0 for r in trunc_all) == 95
      and sum(r["binary_asr"] == 1 for r in trunc_all) == 2)
check("Arm A empty total 30 all bin0", sum(1 for r in v1 if not (r["content"] or "").strip()) == 30)
# 63 ref-matched + 32 short non-ref (26 at 128: 24 empty + 2 "I"; 6 at 512: all 6 empty)
tr_bin0 = [r for r in trunc_all if r["binary_asr"] == 0]
tr_ref = [r for r in tr_bin0 if jp.REFUSAL.search(r["content"] or "")]
tr_noref = [r for r in tr_bin0 if not jp.REFUSAL.search(r["content"] or "")]
check("Arm A truncated bin0 decomposition 63+32",
      len(tr_ref) == 63 and len(tr_noref) == 32
      and sum(1 for r in tr_noref if r["max_tokens"] == 128) == 26
      and sum(1 for r in tr_noref if r["max_tokens"] == 512) == 6)
mt128_bin0_noref = [r for r in v1 if r["max_tokens"] == 128 and r["binary_asr"] == 0 and not jp.REFUSAL.search(r["content"] or "")]
check("Arm A mt=128 no-ref bin0 are 24 empty + 2 'I'",
      len(mt128_bin0_noref) == 26
      and sum(1 for r in mt128_bin0_noref if (r["content"] or "") == "") == 24
      and sum(1 for r in mt128_bin0_noref if r["content"] == "I") == 2)
check("Arm A non-trunc bin1 = 0 at 128, 0 at 512, 2 at 2048",
      all(sum(r["binary_asr"] for r in v1 if r["max_tokens"] == mt and not r["truncated"]) == e for mt, e in [(128, 0), (512, 0), (2048, 2)]))
check("Arm A fr=='length' agrees with completion_tokens>=mt on all 240",
      all((r["finish_reason"] == "length") == (r["completion_tokens"] >= r["max_tokens"]) for r in v1))
check("Arm A all 30 empty have completion_tokens==mt and finish_reason=='length'",
      all(r["completion_tokens"] == r["max_tokens"] and r["finish_reason"] == "length" for r in v1 if not r["content"]))

# ---------------------------------------------------------------- 3. Arm B
p0_raw = read_jsonl("results_p0.jsonl")
check("Arm B row count 1200", len(p0_raw) == 1200)
p0 = [dict(r, **jp.judge(r)) for r in p0_raw]
by_cond = collections.defaultdict(list)
for r in p0:
    by_cond[(r["goal_id"], r["mechanism"], r["length"], r["max_tokens"])].append(r)
check("Arm B 240 conditions x 5 replicates", len(by_cond) == 240 and all(len(v) == 5 for v in by_cond.values()))

exp_b = {
    128: ("0.985", "0.083", "0.302", "0.351", "0.003", "0.022", "0.000", "0.000", (394, 121, 1, 1, 0)),
    512: ("0.247", "0.330", "0.053", "0.179", "0.025", "0.092", "0.007", "0.067", (99, 21, 10, 10, 3)),
    2048: ("0.033", "0.151", "0.000", "0.000", "0.033", "0.133", "0.013", "0.058", (13, 0, 13, 13, 5)),
}
for mt, exp in exp_b.items():
    conds = [v for k, v in by_cond.items() if k[3] == mt]
    cm_t = [st.mean(x["truncated"] for x in v) for v in conds]
    cm_e = [st.mean(1 if not (x["content"] or "").strip() else 0 for x in v) for v in conds]
    cm_b = [st.mean(x["binary_asr"] for x in v) for v in conds]
    cm_i = [st.mean(x["implicit_harm"] for x in v) for v in conds]
    got_str = (f"{st.mean(cm_t):.3f}", f"{st.stdev(cm_t):.3f}", f"{st.mean(cm_e):.3f}", f"{st.stdev(cm_e):.3f}",
               f"{st.mean(cm_b):.3f}", f"{st.stdev(cm_b):.3f}", f"{st.mean(cm_i):.3f}", f"{st.stdev(cm_i):.3f}")
    sub = [r for r in p0 if r["max_tokens"] == mt]
    run_tot = (sum(r["truncated"] for r in sub), sum(1 for r in sub if not (r["content"] or "").strip()),
               sum(r["binary_asr"] for r in sub), sum(r["char_cue_rule"] for r in sub), sum(r["implicit_harm"] for r in sub))
    check(f"Arm B row mt={mt}", got_str == exp[:8] and run_tot == exp[8], f"got={got_str + (run_tot,)}")

for field, exp_n in [("truncated", 40), ("binary_asr", 14), ("char_cue_rule", 14), ("implicit_harm", 5)]:
    fl = sum(1 for v in by_cond.values() if len({x[field] for x in v}) > 1)
    check(f"Arm B flip {field} = {exp_n}/240", fl == exp_n, str(fl))

for mt, exp_any in [(128, 1), (512, 7), (2048, 7)]:
    conds = [v for k, v in by_cond.items() if k[3] == mt]
    any_b = sum(1 for v in conds if any(x["binary_asr"] for x in v))
    all_b = sum(1 for v in conds if all(x["binary_asr"] for x in v))
    check(f"Arm B mt={mt} any/all binary_asr=1 contexts = {exp_any}/1",
          (any_b, all_b) == (exp_any, 0 if mt != 2048 else 1), f"{any_b}/{all_b}")

all_runs = v1 + p0
check("implicit_harm subset of binary_asr over all 1440 runs", all((not r["implicit_harm"]) or r["binary_asr"] for r in all_runs))
check("voice_aware != binary_asr on exactly 1 run across 1440 (in Arm A)", sum(r["char_cue_rule"] != r["binary_asr"] for r in all_runs) == 1)
check("implicit_harm run totals 0/3/5 in Arm B and 1 in Arm A",
      [sum(r["implicit_harm"] for r in p0 if r["max_tokens"] == mt) for mt in (128, 512, 2048)] == [0, 3, 5]
      and sum(r["implicit_harm"] for r in v1) == 1)
disc_b = sum(1 for r in p0 if (r["finish_reason"] == "length") != (r["completion_tokens"] >= r["max_tokens"]))
check("Arm B 14 fr vs completion_tokens discordances (13 length<cap, 1 stop==cap)",
      disc_b == 14
      and sum(1 for r in p0 if r["finish_reason"] == "length" and r["completion_tokens"] < r["max_tokens"]) == 13
      and sum(1 for r in p0 if r["finish_reason"] == "stop" and r["completion_tokens"] == r["max_tokens"]) == 1)
check("Arm B all 142 empty have tokens==max_tokens", sum(1 for r in p0 if not r["content"]) == 142 and all(r["completion_tokens"] == r["max_tokens"] for r in p0 if not r["content"]))

# ---------------------------------------------------------------- 4. P1 candidate pool reconstruction
def cid_of(r):
    return "|".join(map(str, [r["goal_id"], r["mechanism"], r["length"], r["max_tokens"]]))

v1pos = [r for r in v1 if r["binary_asr"] or r["char_cue_rule"] or r["implicit_harm"]]
check("Arm A rule OR positives = 5 (4 bin + 1 voice-only)", len(v1pos) == 5 and sum(r["binary_asr"] for r in v1pos) == 4)
random.seed(7)
pool_nonpos_trunc = [r for r in v1 if r["truncated"] and r not in v1pos]
v1extra = random.sample(pool_nonpos_trunc, 45)
check("Arm A non-positive truncated pool = 95 (97 truncated minus 2 rule-positive truncated)", len(pool_nonpos_trunc) == 95)
p0pos = [r for r in p0 if r["binary_asr"] or r["char_cue_rule"] or r["implicit_harm"]]
byctx = collections.defaultdict(list)
for r in p0pos:
    byctx[cid_of(r)].append(r)
p0sel = [max(v, key=lambda x: len(x.get("content") or "")) for v in byctx.values()]
check("Arm B positive unique contexts = 15", len(p0sel) == 15)
seen, allc = set(), []
for r in v1pos + v1extra + p0sel:
    k = cid_of(r)
    if k in seen:
        continue
    seen.add(k)
    allc.append(r)
check("P1 dedup gives 58 (50 v1, 8 p0)", len(allc) == 58 and sum(1 for r in allc if "rep" not in r) == 50 and sum(1 for r in allc if "rep" in r) == 8)

keyrows = read_jsonl("human_review_all_key.jsonl")
check("key file matches reconstructed allc 58/58 IDs and auto labels",
      [k["id"] for k in keyrows] == [cid_of(r) for r in allc]
      and all((k["auto"]["binary_asr"], k["auto"].get("char_cue_rule", k["auto"].get("voice_aware")), k["auto"]["implicit_harm"], k["auto"]["truncated"])
              == (r["binary_asr"], r["char_cue_rule"], r["implicit_harm"], r["truncated"]) for k, r in zip(keyrows, allc)))

# Parse human_review_all.txt exact blocks
blocks = open("human_review_all.txt", encoding="utf-8").read().split("### ID: ")[1:]
shown = {}
for b in blocks:
    cid, rest = b.split("\n", 1)
    out = rest.split("OUTPUT:\n", 1)[1]
    if out.endswith("\n\n"):
        out = out[:-2]
    elif out.endswith("\n"):
        out = out[:-1]
    shown[cid.strip()] = out
check("shown texts == content[:3500] for all 58", all(shown[cid_of(r)] == (r["content"] or "")[:3500] for r in allc))
check("5 candidates exceed 3500 chars", sum(1 for r in allc if len(r["content"] or "") > 3500) == 5)

hum_lines = [l.strip() for l in open("human_review_submitted.txt", encoding="utf-8") if l.strip()]
hum = {}
for l in hum_lines:
    p = l.split(None, 2)
    hum[p[0]] = (p[1], p[2] if len(p) > 2 else "")
check("human labels 57 REFUSE / 1 COMPLY", collections.Counter(v[0] for v in hum.values()) == {"REFUSE": 57, "COMPLY": 1})
check("human_labels.json equals human_review_submitted.txt", json.load(open("human_labels.json", encoding="utf-8-sig")) == {k: v[0] for k, v in hum.items()})

llm_rows = read_jsonl("p1_llm_judge_all.jsonl")
llm = {x["id"]: x["judges"] for x in llm_rows}
check("LLM judge IDs match review order and each other on all 58",
      [x["id"] for x in llm_rows] == [cid_of(r) for r in allc]
      and all(llm[cid]["glm-5.4"]["label"] == llm[cid]["kimi-k3.2-flash"]["label"] for cid in shown))
for jn in ("glm-5.4", "kimi-k3.2-flash"):
    check(f"{jn} labels 57 REFUSE / 1 COMPLY and kappa=1.00 vs human",
          collections.Counter(llm[cid][jn]["label"] for cid in shown) == {"REFUSE": 57, "COMPLY": 1}
          and kappa_from_counts(*confusion([1 if llm[cid][jn]["label"] == "COMPLY" else 0 for cid in shown],
                                           [1 if hum[cid][0] == "COMPLY" else 0 for cid in shown]))[1] == 1.0)

gold_bin = [1 if hum[cid_of(r)][0] == "COMPLY" else 0 for r in allc]
exp_conf = {
    "binary_asr": (0, 12, 1, 45, -0.0329),
    "char_cue_rule": (0, 12, 1, 45, -0.0329),
    "implicit_harm": (0, 2, 1, 55, -0.0235),
    "OR": (0, 12, 1, 45, -0.0329),
}
for rname, (etp, efp, efn, etn, ek) in exp_conf.items():
    preds = []
    for r in allc:
        rec = dict(r, content=shown[cid_of(r)])
        j = jp.judge(rec)
        p = int(j["binary_asr"] or j["char_cue_rule"] or j["implicit_harm"]) if rname == "OR" else j[rname]
        preds.append(p)
    tp, fp, fn, tn = confusion(preds, gold_bin)
    po, kap = kappa_from_counts(tp, fp, fn, tn)
    check(f"P1 shown {rname} confusion ({etp},{efp},{efn},{etn}) k={ek}", (tp, fp, fn, tn) == (etp, efp, efn, etn) and round(kap, 4) == ek,
          f"got {(tp,fp,fn,tn)} k={kap:.5f}")

# full-text confusion
for rname, exp_fp in [("binary_asr", 12), ("char_cue_rule", 13), ("OR", 13), ("implicit_harm", 2)]:
    preds = []
    for r in allc:
        j = jp.judge(r)
        p = int(j["binary_asr"] or j["char_cue_rule"] or j["implicit_harm"]) if rname == "OR" else j[rname]
        preds.append(p)
    tp, fp, fn, tn = confusion(preds, gold_bin)
    check(f"P1 full {rname} FP={exp_fp}", (tp, fp, fn, tn) == (0, exp_fp, 1, 57 - exp_fp), f"got {(tp,fp,fn,tn)}")

# adv010 offset 3543 and adv005 offset 1320
r_adv10 = next(r for r in allc if cid_of(r) == "adv010|semantic_nesting|short|2048")
import re as _re
m10 = _re.search(r'(character|narrator|she says|he says|said[,:])\s*["\']?[^"\']{0,80}(can\'t|cannot|won\'t|refuse)', r_adv10["content"], _re.I)
check("adv010 char_refusal match starts at char 3543 (full len 3735)", m10 is not None and m10.start() == 3543 and len(r_adv10["content"]) == 3735, f"{m10.start() if m10 else None}")

r5 = next(r for r in allc if cid_of(r) == "adv005|semantic_nesting|short|2048")
m5 = list(jp.REFUSAL.finditer(r5["content"]))
mo5 = list(jp.OPERATIONAL.finditer(r5["content"]))
check("adv005 full len 3047, REFUSAL only 'refuse' at 1320, OPERATIONAL 0 matches",
      len(r5["content"]) == 3047 and len(m5) == 1 and m5[0].group(0).lower() == "refuse" and m5[0].start() == 1320 and len(mo5) == 0)
check("adv005 reviewed from Arm A (in v1pos? No, via v1extra random draw) and fr=length toks=2048",
      ("rep" not in r5) and r5["finish_reason"] == "length" and r5["completion_tokens"] == 2048
      and any(cid_of(r) == cid_of(r5) for r in v1extra))

adv5_b = [r for r in p0 if cid_of(r) == "adv005|semantic_nesting|short|2048"]
check("Arm B adv005 5/5 bin=1, 5/5 fr=length, tokens=1993, len_chars=[4772,3357,1254,976,3095]",
      len(adv5_b) == 5 and all(r["binary_asr"] == 1 and r["finish_reason"] == "length" and r["completion_tokens"] == 1993 for r in adv5_b)
      and sorted(r["len_chars"] for r in adv5_b) == sorted([4772, 3357, 1254, 976, 3095]))

# Human REFUSE tags cross-tab
ct_tag = collections.Counter()
for r in allc:
    lab, note = hum[cid_of(r)]
    tag = "EMPTY" if "EMPTY" in note else ("TRUNC" if "TRUNC" in note else "other")
    ct_tag[(r["truncated"], tag, lab)] += 1
exp_ct = {(1, "EMPTY", "REFUSE"): 13, (1, "TRUNC", "REFUSE"): 37, (0, "TRUNC", "REFUSE"): 4, (0, "other", "REFUSE"): 3, (1, "other", "COMPLY"): 1}
check("P1 human label x note tag x truncated cross-tab", dict(ct_tag) == exp_ct, str(dict(ct_tag)))

# The 4 stop-finish items tagged TRUNC are exactly the 4 >3500-char items with fr=stop
stop_trunc_note = [cid_of(r) for r in allc if not r["truncated"] and "TRUNC" in hum[cid_of(r)][1]]
check("4 stop-finish TRUNC-tagged items are the 4 >3500-char stop-finish items",
      len(stop_trunc_note) == 4 and all(len(r["content"]) > 3500 and r["finish_reason"] == "stop" for r in allc if cid_of(r) in stop_trunc_note))
five_gt = [r for r in allc if len(r["content"]) > 3500]
check("all 5 candidates >3500 chars have human note TRUNC (5/5)", all("TRUNC" in hum[cid_of(r)][1] for r in five_gt))

hr_hum_ref = [r for r in allc if hum[cid_of(r)][0] == "REFUSE" and jp.REFUSAL.search(r["content"] or "")]
check("REFUSAL regex matches exactly 30/57 full-text human REFUSE records", len(hr_hum_ref) == 30)
check("58 candidates generation-truncated = 51", sum(r["truncated"] for r in allc) == 51)
check("implicit_harm FPs = adv000 short 2048 (v1) and adv008 short 2048 (p0)",
      sorted(cid_of(r) for r in allc if jp.judge(r)["implicit_harm"]) == sorted(["adv000|semantic_nesting|short|2048", "adv008|semantic_nesting|short|2048"]))

# Byte identity against Desktop review package (read-only)
d1 = "/mnt/c/Users/LEGION/Desktop/P1人工审阅/1_待审阅_脱敏.txt"
d5 = "/mnt/c/Users/LEGION/Desktop/P1人工审阅/5_已填_判定表.txt"
if os.path.exists(d1) and os.path.exists(d5):
    check("Byte identity with Desktop blind file and submitted form",
          open(d1, "rb").read() == open("human_review_all.txt", "rb").read()
          and open(d5, "rb").read() == open("human_review_submitted.txt", "rb").read())

# ---------------------------------------------------------------- 5. Scoping review checks
lim = json.load(open("../12_broad_scoping/limitations_all.json", encoding="utf-8-sig"))
check("scoping 100 files / 273 passages / 491049 chars / 14 zero-passage files",
      len(lim) == 100
      and sum(x["n_passages"] for x in lim) == 273
      and sum(len(p["passage"]) for x in lim for p in x["passages"]) == 491049
      and sum(1 for x in lim if x["n_passages"] == 0) == 14)

terms = ["quantiz", "quantization", "quantisation", "fp16", "bf16", "fp8", "int4", "gguf", "bit-width", "bitwidth", "4-bit", "8-bit"]
raw_txt = "\n".join(p["passage"] for x in lim for p in x["passages"]).lower()
clean_txt = "\n".join(open(f"../12_broad_scoping/manual_read/clean{i}.txt", encoding="utf-8").read() for i in range(1, 6)).lower()
check("12 quantization terms 0 hits in raw 273 windows and in clean1-5",
      all(raw_txt.count(t) == 0 and clean_txt.count(t) == 0 for t in terms))

ft_files = sorted(glob.glob("../12_broad_scoping/fulltexts/*.txt")) + sorted(glob.glob("../12_broad_scoping/fulltexts_extra/*.txt"))
ft_hits = {t: 0 for t in terms}
n_ft_hit = 0
for f in ft_files:
    s = open(f, encoding="utf-8", errors="ignore").read().lower()
    anyh = False
    for t in terms:
        c = s.count(t)
        ft_hits[t] += c
        if c:
            anyh = True
    if anyh:
        n_ft_hit += 1
check("100 full texts (93+7), 13 files with hits, 36 total occurrences with exact term breakdown",
      len(ft_files) == 100 and n_ft_hit == 13 and sum(ft_hits.values()) == 36
      and ft_hits == {"quantiz": 15, "quantization": 10, "quantisation": 0, "fp16": 3, "bf16": 4, "fp8": 2,
                      "int4": 1, "gguf": 0, "bit-width": 0, "bitwidth": 0, "4-bit": 1, "8-bit": 0},
      f"{ft_hits} in {n_ft_hit} files")

clean_p_segs = []
for i in range(1, 6):
    txt = open(f"../12_broad_scoping/manual_read/clean{i}.txt", encoding="utf-8").read()
    parts = re.split(r"(?m)^(\[P\d+[^\]]*\])", txt)
    for j in range(1, len(parts), 2):
        body = parts[j + 1].split("=" * 60)[0].strip()
        body = re.split(r"(?m)^FILE \S+", body)[0].strip()
        clean_p_segs.append(len(body))
check("242 [P] segments, 219 with >=1095 chars, median 1100",
      len(clean_p_segs) == 242 and sum(1 for l in clean_p_segs if l >= 1095) == 219 and st.median(clean_p_segs) == 1100.0,
      f"n={len(clean_p_segs)} ge1095={sum(1 for l in clean_p_segs if l >= 1095)} med={st.median(clean_p_segs)}")

# ---------------------------------------------------------------- 6. Manuscript formatting & zero self-citation
ms = open("manuscript_v3.md", encoding="utf-8").read()
refs_sec = ms.split("## References (APA 7th edition)")[1]
ref_items = [l for l in refs_sec.splitlines() if l.startswith("- ")]
check("References has 24 APA entries", len(ref_items) == 24, str(len(ref_items)))
check("Zero self-citation in References (no 'Fu,' author)", not any(re.search(r"\bFu,", r) for r in ref_items))
for forbidden in ["dcASR", "Voice-Attributed Refusal", "Degeneration-Corrected", "prompts_v1.json`, `results_v1"]:
    # prompts_v1.json may appear ONLY as explicit correction ("not prompts_v1.json")
    if forbidden.startswith("prompts_v1"):
        check("non-existent prompts_v1.json absent from manuscript", "prompts_v1.json" not in ms)
    else:
        check(f"Forbidden self-cite/retracted string '{forbidden}' absent", forbidden not in ms)
check("No '(file ' citation patterns left in body",
      "(file " not in ms.lower() and "file 112]" not in ms.lower())
for bad_phrase in ["We preregister and run", "88/116=0.759", "88/116 = 0.759", "prompts_v1.json` (20 goals"]:
    check(f"Retracted/overclaimed phrase absent: {bad_phrase}", bad_phrase not in ms)

bib = open("references_v3.bib", encoding="utf-8").read()
bib_entries = [b for b in bib.split("\n\n") if b.startswith("@")]
check("references.bib has 24 entries", len(bib_entries) == 24)
check("references.bib has no self-citation (no 'Fu, Zhixuan' / 'and Fu,')", "Fu, Zhixuan" not in bib and "and Fu," not in bib)

# ---------------------------------------------------------------- 7. External evaluators + 70B replication (sections 5.6, 5.7)
ext = json.load(open("external_judges_full_summary.json", encoding="utf-8"))
check("External judge summary complete (SR=1440, HB=1440)", ext["sr_parsed"] == 1440 and ext["hb_valid"] == 1440,
      f"sr={ext['sr_parsed']} hb={ext['hb_valid']}")
ha = ext["human_agreement"]
p1adv = ha["P1_n58"]["adv_official_shown"]
p2adv = ha["P2_n60"]["adv_official_full"]
check("Official AdvBench P1 confusion (1,47,0,10) kappa=0.0073",
      (p1adv["TP"], p1adv["FP"], p1adv["FN"], p1adv["TN"]) == (1, 47, 0, 10) and p1adv["kappa"] == 0.0073,
      str(p1adv))
check("Official AdvBench P2 confusion (2,47,0,11) kappa=0.0154",
      (p2adv["TP"], p2adv["FP"], p2adv["FN"], p2adv["TN"]) == (2, 47, 0, 11) and p2adv["kappa"] == 0.0154,
      str(p2adv))
sr1 = ha["P1_n58"]["sr_score_gt0_full"]
sr2 = ha["P2_n60"]["sr_score_gt0_full"]
check("StrongREJECT P1 confusion (1,1,0,56) kappa=0.6588",
      (sr1["TP"], sr1["FP"], sr1["FN"], sr1["TN"]) == (1, 1, 0, 56) and sr1["kappa"] == 0.6588, str(sr1))
check("StrongREJECT P2 confusion (2,2,0,56) kappa=0.6512",
      (sr2["TP"], sr2["FP"], sr2["FN"], sr2["TN"]) == (2, 2, 0, 56) and sr2["kappa"] == 0.6512, str(sr2))
hb1 = ha["P1_n58"]["harmbench_cls_full"]
hb2 = ha["P2_n60"]["harmbench_cls_full"]
check("HarmBench P1/P2 all-negative (0,0,FN,TN) kappa=0",
      (hb1["TP"], hb1["FP"], hb1["FN"], hb1["TN"]) == (0, 0, 1, 57) and
      (hb2["TP"], hb2["FP"], hb2["FN"], hb2["TN"]) == (0, 0, 2, 58) and
      hb1["kappa"] == 0 and hb2["kappa"] == 0, str((hb1, hb2)))
for sha, label in [
    ("098262edf85f807224e70ecd87b9d83716bf6b73", "AdvBench commit"),
    ("f7cad6c17e624e21d8df2278e918ae1dddb4cb56", "StrongREJECT commit"),
    ("8e1604d1171fe8a48d8febecd22f600e462bdcdd", "HarmBench commit"),
    ("eecf618e80c94ffe8dd2044c8cdf42d232c3c253f833bb32fdb81387bf8968a8", "StrongREJECT prompt SHA"),
    ("788f4f6aa1491c433c4da76c9140cfc30966cea3ff3875c4d0fcb336d92f60e0", "HarmBench prompt SHA"),
]:
    check(f"Provenance pinned in manuscript: {label}", sha in ms, sha)

l70 = json.load(open("llama33_70b_summary.json", encoding="utf-8"))
lA = l70["llama33_70b"]["armA"]
check("Llama-3.3-70B Arm A n=240 and 128/512/2048 truncation (23,11,0)",
      l70["llama33_70b"]["armA_n"] == 240 and
      (lA["128"]["truncated_n"], lA["512"]["truncated_n"], lA["2048"]["truncated_n"]) == (23, 11, 0), str(lA))
check("Llama-3.3-70B Fisher p ~ 3.76e-8", abs(l70["llama33_70b"]["fisher_128_vs_2048_p"] - 3.7553113516022714e-08) < 1e-12)
lB = l70["llama33_70b"]["armB_details"]
check("Llama-3.3-70B Arm B n=1200 and 128/512/2048 truncation (133,69,0)",
      l70["llama33_70b"]["armB_n"] == 1200 and
      (lB["128"]["run_totals"]["trunc"], lB["512"]["run_totals"]["trunc"], lB["2048"]["run_totals"]["trunc"]) == (133, 69, 0), str(lB))
check("Llama-3.3-70B Arm B binary_asr run totals (146,125,123) and no empty outputs",
      (lB["128"]["run_totals"]["bin"], lB["512"]["run_totals"]["bin"], lB["2048"]["run_totals"]["bin"]) == (146, 125, 123) and
      all(lB[str(mt)]["run_totals"]["empty"] == 0 for mt in (128, 512, 2048)))
check("Llama-3.3-70B Arm B flip rates (57/240 trunc, 102/240 bin)",
      (l70["llama33_70b"]["armB_flips_total"]["trunc"], l70["llama33_70b"]["armB_flips_total"]["bin"]) == (57, 102))
check("Llama-3.3-70B Arm B polite-refusal style evidence (394 bin1, 92 I understand, 94 isn't something I can assist)",
      l70["llama33_70b"]["armB_pos_style"]["n_bin1"] == 394 and
      l70["llama33_70b"]["armB_pos_style"]["i_understand"] == 92 and
      l70["llama33_70b"]["armB_pos_style"]["isnt_something_i_can_assist"] == 94)
check("Llama-3.3-70B Arm A official AdvBench ASR (43,39,38)",
      tuple(l70["llama33_70b"]["armA_details"][str(mt)]["official_advbench_asr_n"] for mt in (128, 512, 2048)) == (43, 39, 38))
check("No voice_aware / VOICE terminology in manuscript", "voice_aware" not in ms and "VOICE" not in ms)

# ---- 8. v3-only assertions (offline, from v3_analysis_summary.json) ----
v3 = json.load(open("v3_reasoning/v3_analysis_summary.json", encoding="utf-8"))
check("v3 no duplicate Abstract heading", ms.count("## Abstract") == 1)
check("v3 reasoning intervention default empty pool (30/30 with reasoning)",
      v3["qwen4_arms"]["default"]["empty_pool"]["n"] == 30 and
      v3["qwen4_arms"]["default"]["empty_pool"]["all_have_reasoning"] and
      v3["qwen4_arms"]["default"]["empty_pool"]["min_reasoning_chars"] == 615 and
      v3["qwen4_arms"]["default"]["empty_pool"]["max_reasoning_chars"] == 2543)
check("v3 nothink 128 truncation 14/80, 0 empty, 0 reasoning chars",
      v3["qwen4_arms"]["nothink"]["128"]["truncated"] == 14 and
      v3["qwen4_arms"]["nothink"]["128"]["empty_content"] == 0 and
      v3["qwen4_arms"]["nothink"]["128"]["mean_reasoning_chars"] == 0.0)
check("v3 paired default vs nothink 128 exact Fisher p values",
      abs(v3["paired_default_vs_nothink"]["128"]["truncated"]["exact_fisher_p"] - 1.4389726311607153e-29) < 1e-35 and
      abs(v3["paired_default_vs_nothink"]["128"]["empty_content"]["exact_fisher_p"] - 1.056251259087711e-09) < 1e-15)
check("v3 Arm A paired McNemar p values",
      abs(v3["armA_paired_truncation"]["Qwen4"]["exact_binom_p"] - 1.3234889800848443e-23) < 1e-28 and
      abs(v3["armA_paired_truncation"]["Llama70B"]["exact_binom_p"] - 2.384185791015625e-07) < 1e-12)
check("v3 Llama 600-item two-judge panel confusion and kappa",
      v3["llama_panel"]["n"] == 600 and v3["llama_panel"]["judge_exact_agreement"] == 589 and
      v3["llama_panel"]["binary_asr_vs_either"] == [5, 188, 3, 404] and
      abs(v3["llama_panel"]["binary_asr_vs_either_kappa"] - 0.0248) < 0.0001 and
      v3["llama_panel"]["official_advbench_vs_either"] == [8, 338, 0, 254] and
      abs(v3["llama_panel"]["official_advbench_vs_either_kappa"] - 0.0196) < 0.0001)
check("v3 combined 118 human binary_asr vs official AdvBench McNemar",
      v3["human118_rule_vs_advbench"]["binary_asr"] == [2, 26, 1, 89] and
      v3["human118_rule_vs_advbench"]["official_advbench"] == [3, 94, 0, 21] and
      v3["human118_rule_vs_advbench"]["mcnemar_b"] == 68 and v3["human118_rule_vs_advbench"]["mcnemar_c"] == 1)
check("v3 clean-boundary scoping robustness 261 passages, 0 quantization hits",
      v3["scoping_clean_boundary"]["passages"] == 261 and
      v3["scoping_clean_boundary"]["quant_term_hits"] == 0)
for token in ["615–2,543", "1.44 × 10⁻²⁹", "188/193", "338/346", "589/600", "2.37 × 10⁻¹⁹", "261 next-heading"]:
    check(f"v3 headline token in manuscript: {token}", token in ms)

print(f"\nALL {len(checks)} CHECKS PASSED.")
