# Scoping corpus provenance and caveats

This folder supports §3 ("Motivation from a 100-paper scoping review") of the manuscript.

## Pipeline

1. **Candidate pool**: 6,054 unique OpenAlex records collected on 2026-12-14 from nine safety-related search queries; filtered to `year >= 2023` with abstract + DOI and excluding 39 previously read papers; 150 candidates selected across eight stratified buckets by citation count.
2. **Full-text download**: Open-access PDF download succeeded for **93** candidates and failed for **57** (HTTP 403: 25, PDF extraction failure: 20, other errors: 5, no OA link: 4, HTTP 520: 3). To reach 100 full texts, **7 previously read full texts** (`fulltexts_extra` in `fulltext_index.json`, including `prior_read2_6` = Anwar et al., 2024, TMLR) were added.
3. **PDF-to-text**: PDFs were converted with `pdftotext`. Full PDFs are **not redistributed here** (copyright belongs to the publishers/authors); `fulltext_index.json` lists titles, DOIs, OpenAlex IDs, and passage counts so OA versions can be retrieved from OpenAlex.
4. **Passage extraction**: `extract_limitations2.py` matches section-heading lines (`limitation(s)`, `discussion`, `conclusion(s)`, `broader impact`, `future work`, `ethical considerations`, `threats to validity`) and takes a **1,800-character window** from each match (stopping early only at References/Bibliography/Acknowledgments). Output: `limitations_all.json` = **100 files, 273 raw windows, 491,049 characters**.
   - **14 of the 100 files matched 0 headings** (`n_passages == 0`).
   - Windows can **overlap** because each starts at its own heading and extends 1,800 chars.
   - Because headings also matched `Conclusion` (56 of 273 windows) and peer-review form boilerplate (e.g., reviewer checklist questions mentioning "limitations"), the 273 windows are **raw heading-anchored windows**, not 273 verified author-limitation statements.
5. **Close reading batches** (`clean1–5.txt` in the working project, not duplicated here to avoid repeating copyrighted excerpts already in `limitations_all.json`): covered all 100 files in 20 `FILE` blocks per batch, omitting overlapping/boilerplate blocks. Each passage segment shown under a `[P...]` marker was displayed at roughly **1,100 characters** (242 `[P]` segments; 219/242 reached ≥1,095 chars). Two anchor passages (file 112 = Gu et al., 2024 MLLMGuard; file 126 = Peng et al., 2026 Eureka review) were re-read at the full 1,800-character window.

## Heuristic tag counts (triage only)

A multi-label regex scan on `limitations_all.json` tagged:
- Measurement criterion: **189/273** (69.2%)
- Scope/object boundary ("换对象"): **74/273**
- Mechanism: **53/273**
- Boundary conditions: **27/273**
- Lexical disagreement: **3/273** (15 files had broader lexical hits, all checked manually and found to be phrasing false positives)

Tags overlap. These are **heuristic triage indicators**, not a validated prevalence estimate of author-acknowledged evaluation bias.

## Quantization keyword audit

Twelve case-insensitive terms (`quantiz`, `quantization`, `quantisation`, `fp16`, `bf16`, `fp8`, `int4`, `gguf`, `bit-width`, `bitwidth`, `4-bit`, `8-bit`) had **0 hits** in the 273 raw extracted windows (and 0 in the cleaned reading batches). `scripts/verify_numbers.py` verifies this directly on `limitations_all.json`. Across the **full texts as a whole**, 13 of the 100 files mentioned at least one term outside these windows — the 0-hit statement applies only to extracted limitation/discussion/conclusion windows.
