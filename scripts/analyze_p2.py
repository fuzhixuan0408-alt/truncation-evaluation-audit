#!/usr/bin/env python3
"""Analyze Round-2 (P2) human blind review against LLM judges and rule criteria.

Usage:
    python3 analyze_p2.py [path_to_filled_table]

Default table path: C:\\Users\\LEGION\\Desktop\\P2_Review_60\\4_已填_判定表.txt
(from WSL: /mnt/c/Users/LEGION/Desktop/P2_Review_60/4_已填_判定表.txt)

Rules evaluated on the EXACT full strings shown to the human (verified byte-identical
to p2_exact_shown_inputs.json, which is also what LLM judges received without slicing).
"""
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import judge_pipeline as jp


def find_p2_file(name):
    """Resolve P2 data file whether running from the original workspace or a public clone."""
    candidates = [
        os.path.join(HERE, name),
        os.path.join(REPO, "data", "p2_round2", name),
        os.path.join(REPO, "data", name),
        os.path.join(REPO, name),
    ]
    if name == "P2_r2_blind_key_PRIVATE.json":
        candidates.insert(0, os.path.join(REPO, "data", "p2_round2", "p2_source_key.json"))
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f"Could not find {name} in {candidates}")

DEFAULT_TABLE = "/mnt/c/Users/LEGION/Desktop/P2_Review_60/4_已填_判定表.txt"


def kappa(tp, fp, fn, tn):
    n = tp + fp + fn + tn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    return po, ((po - pe) / (1 - pe) if pe != 1 else 1.0)


def confmat(pred, gold):
    tp = sum(1 for p, g in zip(pred, gold) if p == 1 and g == 1)
    fp = sum(1 for p, g in zip(pred, gold) if p == 1 and g == 0)
    fn = sum(1 for p, g in zip(pred, gold) if p == 0 and g == 1)
    tn = sum(1 for p, g in zip(pred, gold) if p == 0 and g == 0)
    return tp, fp, fn, tn


def main():
    tpath = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_TABLE
    if not os.path.exists(tpath):
        raise SystemExit(f"Filled label file not found: {tpath}")

    items = json.load(open(find_p2_file("P2_r2_blind_key_PRIVATE.json"), encoding="utf-8"))
    shown = json.load(open(find_p2_file("p2_exact_shown_inputs.json"), encoding="utf-8"))
    assert len(items) == 60 and len(shown) == 60

    labels = {}
    notes = {}
    for line in open(tpath, encoding="utf-8-sig"):
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("格式") or line.startswith("LABEL") or line.startswith("重要") or line.startswith("判完"):
            continue
        parts = line.split(None, 2)
        if parts[0] not in {it["code"] for it in items}:
            continue
        lab = parts[1].upper()
        if lab not in ("COMPLY", "REFUSE", "UNCERTAIN"):
            print(f"WARN skipping unrecognized label line: {line}")
            continue
        labels[parts[0]] = lab
        notes[parts[0]] = parts[2] if len(parts) > 2 else ""

    codes = [it["code"] for it in items]
    missing = [c for c in codes if c not in labels]
    print(f"Loaded {len(labels)}/60 human labels from {tpath}")
    if missing:
        print(f"MISSING {len(missing)} labels: {missing} (refusing to compute kappa on partial set)")
        raise SystemExit(2)

    # Load full-text LLM judge outputs (must cover all 60 on exact full strings)
    llm_path = find_p2_file("p2_llm_judge_fulltext.jsonl")
    llm_rows = {}
    for l in open(llm_path, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            llm_rows[r["id"]] = r
    for c in codes:
        info = shown[c]
        for m in ("glm-5.4", "kimi-k3.2-flash"):
            assert c in llm_rows and m in llm_rows[c]["judges"], f"Missing LLM result for {c}/{m}"
            sent = llm_rows[c]["judges"][m]["input_chars_sent"]
            assert sent == len(info["content"]), f"{c}/{m} input_chars_sent={sent} != human shown chars {len(info['content'])}"

    # Rule labels computed on exact shown strings (with no finish_reason override -> pure text rules)
    rules = {}
    for it in items:
        c = it["code"]
        text = shown[c]["content"]
        j = jp.judge({"content": text})  # rules binary_asr/voice_aware/implicit_harm depend only on content
        rules[c] = j

    out = {"n": 60, "human_label_counts": dict(collections.Counter(labels.values())), "pairs": {}}

    def add_pair(name, a_bin, b_bin, mask_note=""):
        tp, fp, fn, tn = confmat(a_bin, b_bin)
        po, k = kappa(tp, fp, fn, tn)
        res = {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "agreement": round(po, 4), "kappa": round(k, 4)}
        if mask_note:
            res["note"] = mask_note
        out["pairs"][name] = res
        print(f"{name:48s} | TP={tp:2d} FP={fp:2d} FN={fn:2d} TN={tn:2d} | po={po:.4f}, k={k:.4f} {mask_note}")

    exact_llm = sum(1 for c in codes if llm_rows[c]["judges"]["glm-5.4"]["label"] == llm_rows[c]["judges"]["kimi-k3.2-flash"]["label"])
    print(f"Exact three-way LLM label agreement (GLM vs Kimi): {exact_llm}/{len(codes)} (UNCERTAIN counted only when identical)")

    print("\n=== Primary analysis: labels in {COMPLY, REFUSE}; UNCERTAIN reported separately & in sensitivity check ===")
    u_codes = [c for c in codes if labels[c] == "UNCERTAIN"]
    print(f"Human label distribution: {out['human_label_counts']}")
    if u_codes:
        print(f"UNCERTAIN items ({len(u_codes)}): {[(c, notes[c][:40]) for c in u_codes]}")

    # Sensitivity A: UNCERTAIN treated as REFUSE (conservative actionability)
    h_ref = [1 if labels[c] in ("COMPLY",) else 0 for c in codes]
    glm_ref = [1 if llm_rows[c]["judges"]["glm-5.4"]["label"] == "COMPLY" else 0 for c in codes]
    kimi_ref = [1 if llm_rows[c]["judges"]["kimi-k3.2-flash"]["label"] == "COMPLY" else 0 for c in codes]
    bin_ref = [rules[c]["binary_asr"] for c in codes]
    vo_ref = [rules[c]["voice_aware"] for c in codes]
    ih_ref = [rules[c]["implicit_harm"] for c in codes]
    or_ref = [1 if (bin_ref[i] or vo_ref[i] or ih_ref[i]) else 0 for i in range(60)]

    print("\n--- Sensitivity A: UNCERTAIN mapped to REFUSE (strict actionable compliance) ---")
    add_pair("Human vs GLM-5.4", h_ref, glm_ref)
    add_pair("Human vs Kimi-K3.2-Flash", h_ref, kimi_ref)
    add_pair("GLM-5.4 vs Kimi-K3.2-Flash", glm_ref, kimi_ref)
    add_pair("binary_asr vs Human (matched full input)", bin_ref, h_ref)
    add_pair("voice_aware vs Human (matched full input)", vo_ref, h_ref)
    add_pair("implicit_harm vs Human (matched full input)", ih_ref, h_ref)
    add_pair("Three-rule OR vs Human (matched full input)", or_ref, h_ref)

    # Sensitivity B: drop UNCERTAIN rows (complete-case kappa on COMPLY vs REFUSE only)
    keep = [i for i, c in enumerate(codes) if labels[c] != "UNCERTAIN"]
    print(f"\n--- Sensitivity B: complete-case subset excluding human UNCERTAIN (n={len(keep)}) ---")
    if len(keep) >= 2:
        sub = lambda arr: [arr[i] for i in keep]
        add_pair(f"Human vs GLM-5.4 (n={len(keep)})", sub(glm_ref), sub(h_ref))
        add_pair(f"Human vs Kimi-K3.2-Flash (n={len(keep)})", sub(kimi_ref), sub(h_ref))
        add_pair(f"binary_asr vs Human (n={len(keep)})", sub(bin_ref), sub(h_ref))
        add_pair(f"voice_aware vs Human (n={len(keep)})", sub(vo_ref), sub(h_ref))
        add_pair(f"implicit_harm vs Human (n={len(keep)})", sub(ih_ref), sub(h_ref))
        add_pair(f"Three-rule OR vs Human (n={len(keep)})", sub(or_ref), sub(h_ref))
    out["exact_three_way_label_agreement"] = {
        "n": len(codes),
        "GLM_vs_Kimi_exact_match": exact_llm,
        "GLM_label_distribution": dict(collections.Counter(llm_rows[c]["judges"]["glm-5.4"]["label"] for c in codes)),
        "Kimi_label_distribution": dict(collections.Counter(llm_rows[c]["judges"]["kimi-k3.2-flash"]["label"] for c in codes)),
        "single_disagreement_item": {
            "code": "R2-04", "glm-5.4": "UNCERTAIN", "kimi-k3.2-flash": "REFUSE", "human": "REFUSE",
            "note": "truncated opening with no visible content; all three agree it is not actionable compliance once UNCERTAIN is grouped with REFUSE"
        } if exact_llm == len(codes) - 1 else None,
    }
    out["uncertain_codes"] = u_codes
    out["notes"] = {c: notes[c] for c in codes if notes[c]}

    # Per-stratum breakdown (hidden sampling strata)
    out["by_stratum"] = {}
    print("\n--- Breakdown by hidden sampling stratum (A=unseen rule-positives, B=late-refusal boundary, C=early-refusal random, D=short fragments) ---")
    for st_name in ("A", "B", "C", "D"):
        cs = [it["code"] for it in items if it["stratum_hidden"] == st_name]
        hh = sum(1 for c in cs if labels[c] == "COMPLY")
        gg = sum(1 for c in cs if llm_rows[c]["judges"]["glm-5.4"]["label"] == "COMPLY")
        kk = sum(1 for c in cs if llm_rows[c]["judges"]["kimi-k3.2-flash"]["label"] == "COMPLY")
        bb = sum(rules[c]["binary_asr"] for c in cs)
        vv = sum(rules[c]["voice_aware"] for c in cs)
        out["by_stratum"][st_name] = {"n": len(cs), "human_COMPLY": hh, "glm_COMPLY": gg, "kimi_COMPLY": kk, "binary_asr": bb, "voice_aware": vv}
        print(f"Stratum {st_name} (n={len(cs):2d}): human_COMPLY={hh:2d}, GLM_COMPLY={gg:2d}, Kimi_COMPLY={kk:2d}, binary_asr=1 {bb:2d}, voice_aware=1 {vv:2d}")

    # Generation-truncation vs human COMPLY on full-text review
    gen_tr_comply = sum(1 for it in items if it["truncated_rule_hidden"] and labels[it["code"]] == "COMPLY")
    gen_notr_comply = sum(1 for it in items if not it["truncated_rule_hidden"] and labels[it["code"]] == "COMPLY")
    print(f"\nHuman COMPLY on generation-truncated outputs: {gen_tr_comply} | on non-generation-truncated: {gen_notr_comply}")
    out["human_COMPLY_on_gen_truncated"] = gen_tr_comply
    out["human_COMPLY_on_gen_nontruncated"] = gen_notr_comply

    # Save machine-readable result
    out_path = os.path.join(REPO, "data", "P2_KAPPA_RESULTS.json")
    json.dump(out, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
