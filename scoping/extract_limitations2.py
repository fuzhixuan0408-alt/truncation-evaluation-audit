#!/usr/bin/env python3
"""Extract discussion/limitation/conclusion passages from the 150 fetched fulltexts,
and flag explicit literature-disagreement statements (for manual review)."""
import glob, os, re, json

OUT = "/home/kali/paper-arch-safety/12_broad_scoping"
FT = f"{OUT}/fulltexts"
HEAD = re.compile(r'(?im)^\s*(?:\d+(?:\.\d+)*\s*)?(limitations?|discussion|conclusions?|discussion and limitations|broader impact|future work|ethical considerations|threats to validity)\b.*$')
END = re.compile(r'(?m)^\s*(?:\d+(?:\.\d+)*\s*)?(references|bibliography|acknowledg(e)?ments?)\b.*$')
DISAGREE = re.compile(r'(contrary to (prior|previous|earlier|existing|the (prior|previous) literature)|in contrast to (prior|previous)|disagree(s|ment)? with|conflicting (results|findings|conclusions|evidence)|fail(s|ed)? to replicate|inconsistent with (prior|previous|earlier)|there is (a )?(disagreement|debate|controversy)|research is divided|mixed (findings|results|evidence))', re.I)

def extract(txt):
    out = []
    for m in HEAD.finditer(txt):
        s = m.start()
        seg = txt[s:s+1800]
        # cut at next all-caps section heading if appears quickly
        em = END.search(seg, 50)
        if em: seg = seg[:em.start()]
        out.append({'heading': m.group(0).strip()[:80], 'passage': seg.strip()})
    return out

res = []
for f in sorted(glob.glob(f"{FT}/*.txt")):
    t = open(f, errors="ignore").read()
    base = os.path.basename(f)
    passages = extract(t)
    dis = [m.group(0) for m in DISAGREE.finditer(t)]
    res.append({'file': base, 'passages': passages,
                'n_passages': len(passages), 'disagreement_hits': len(dis),
                'disagreement_phrases': dis[:10]})
json.dump(res, open(f"{OUT}/limitations_all.json", "w"), ensure_ascii=False)
print("files:", len(res), "| with passages:", sum(1 for x in res if x['n_passages']),
      "| with disagreement hits:", sum(1 for x in res if x['disagreement_hits']))
print("total passages:", sum(x['n_passages'] for x in res))
for x in res:
    if x['disagreement_hits']:
        print(" ", x['file'], x['disagreement_hits'], x['disagreement_phrases'][:3])
