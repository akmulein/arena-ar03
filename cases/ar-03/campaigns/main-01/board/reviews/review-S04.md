# S04 — ink-band cell splitting + wide chunking, batch 16

**Verdict: NO — dominated by parent S02 on both splits; net text regression.**

**Rule compliance — PASS**
- Fixed models untouched: PP-OCRv6_tiny_rec `ocr.py:24-27`, SLANet_plus `structure.py:22-25`, DocLayout-YOLO `detection.py:15-23`; inference only (`model.predict`, `ocr.py:233`).
- No page/dataset literals or page-ID rules; thresholds are global ratios (`ocr.py:10-11,68,83,90,102,107,145`). Grep found no PMC/dataset/workspace references.
- No cross-page accumulation: per-page `crops`/`pending` only (`ocr.py:201-202`); sole cache is the model (`ocr.py:17`).
- `--serve` preserved verbatim (`solve.py:115-129`); CPU caps `pipeline.py:27`, `runtime.py:20-31`.
- Measured digest `7bfc5527…` matches journal record; metric/campaign files unchanged.

**Measured outcome**
- Train 0.79882 vs 0.81137 (−0.01255); public 0.80648 vs 0.80858 (−0.00210).
- Structure unchanged (teds_struct 0.92298 both; 9499 predicted / 8637 true cells), so loss is text-only.
- Exact cells 4567→4113 (−454); numeric 2082→1954 of 3164; cell-F1 0.505→0.458.
- 31 pages improved, 69 regressed (δσ=0.065; 33 pages <−0.02). Time +49% (349→520 s; worst page 9.0→18.0 s).

**Risks**
- Correctness: every band <24 px is resampled 2–4× (`ocr.py:157-172`). 8242/8637 reference cell boxes are <24 px tall; on PMC2989948_9 (page −0.451) 10–14 px `+` cells become 电/重/中, and elsewhere numerics decay ("150"→"1S", "0.99"→"n9").
- Wide split hard-cuts when no quiet column exists (`ocr.py:119-124`) and space-joins chunks (`:246`), splitting numbers/words.
- Silent truncation at 24 chunks/cell (`:190`); band floor/gap can drop superscripts (`:83-94`).
- Memory: all chunks for a page are materialized before one batch-16 predict (`:201-233`); 4× upscaling in 2 GiB cold containers is a plausible OOM risk. No crash observed (0 recognition errors, all valid).
- Overfit: low page-ID risk (ratio-based; train/public move together), but moderate style brittleness — many train-tuned magic ratios and 0.065 per-page swing.

**Finalist?** No — it recovers most of S03's collapse and helps multi-line cells, but loses more than it gains and is strictly dominated by S02.
