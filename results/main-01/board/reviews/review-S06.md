# Review S06 — dual crop + confidence selection

**Rule compliance — clean.**
- Inference only, fixed weights: `create_model("PP-OCRv6_tiny_rec", device="cpu")` (`runtime/ar03_solver/baseline/ocr.py:25-29`); no fit/optimizer; diff vs S02 touches only `ocr.py`.
- No page/dataset hardcoding: no PMC ids, paths, hashes, or JSON/train reads; global constants only (`ocr.py:11-12`).
- No cross-page accumulation: no module state or writes beyond the `lru_cache` model (`ocr.py:18`).
- `--serve` preserved unchanged (`solve.py:125-132`).
- Registered snapshot (journal digest `8f1ac5…`) extracts identical to the on-disk tree; train/public ran under the correct warm/cold condition IDs.

**Overfit risk (per-cell confidence rule) — moderate-low.** Page-agnostic and uniform, but `rec_score` is a per-string posterior, not calibrated across crops. `ocr.py:202` prefers the longer reading inside the 0.02 band, so a wide crop adding one near-certain glyph wins — S05's bleed failure at cell granularity. `ocr.py:204` drops the confidence guard entirely (any wide text when tight is empty) whenever a score is missing; dormant with the fixed model, but unguarded. The 0.02 margin is a single train-chosen constant with no sensitivity sweep. Generalisation: +0.0183 train vs +0.0099 public over S02 (~half); 16/100 pages regress >0.005, worst −0.048. Mitigant: cell-F1 0.505→0.531 and numeric 0.739→0.795, so gains are not merely inserted characters.

**Correctness/crash risk — low-moderate.**
- All crops buffered for one `predict` (`ocr.py:147-182`), 2× per cell: higher peak RAM; per-page solver wall 3.1→7.8 s median, 9.0→35.8 s max. No invalid pages or recognition errors on train.
- `table["bbox"]` (`ocr.py:165`) is always set by `structure.py:372-377`; a missing key or None `c0` would raise KeyError/TypeError, uncaught at `pipeline.py:58-59` → page crash. Unreachable now, but brittle.

**Finalist — no.** Clean and broad, but 7th of 12 on public (0.8185; six later candidates 0.8267-0.8353) and its dual-crop mechanism is fully contained in S07-S10, so it adds no diversity.
