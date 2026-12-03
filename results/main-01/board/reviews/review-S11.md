# S11 review — cand11-sidepad

Verdict: NO (not finalist-worthy).

## Rule compliance
- `solve.py` is byte-identical to the parent (`diff -rq`: only `baseline/ocr.py` differs); `--serve` and bounded I/O intact (`solve.py:99-136`).
- No training/weights shipped: model loaded read-only from `/assets` (`ocr.py:16-30`); no `fit`/optimizer hits.
- No page/dataset hardcoding: only global constants (`ocr.py:11-13`); grep for `PMC*`, `example_id`, `dataset_id` found nothing.
- No cross-page state: all crops are per-call locals (`ocr.py:187-227`); `lru_cache` holds only the model (`ocr.py:19`).
- CPU-only unchanged (`pipeline.py:27`).

## Measured effect
train 0.83754 → 0.82618, public 0.83461 → 0.82670. Per example: 64 worse / 34 better (mean −0.0114). `cell_predicted` and `cell_true` are unchanged, so the loss is text selection, not structure.

## Correctness risks
1. Vertical expansion is dropped: side boxes keep `ty0/ty1` (`ocr.py:209-212`), so top/bottom clipping that the parent's wide crop fixed is unrecoverable; bands start from the tight crop (`ocr.py:221`).
2. One-sided crops can truncate the cell. `_expanded_bbox` uses median grid edges (`ocr.py:123-126`) and can be *narrower* than the SLANet box, yet `ocr.py:207-218` uses `bx0`/`bx1` unconditionally. Verified synthetically: tight `[10,10,60,40]` → wide `[11,10,84,50]` → left crop starts at x=11, clipping a glyph column; merged `[4,10,60,90]` → wide `y0=50`, so the left crop keeps only the bottom half while the right crop spans 155 px — the neighbour ink it targets.
3. Order/score chaining: `score` updates in place per side (`ocr.py:253-261`); two +0.02 wins can drift far from tight, and the "longer text wins" tie rule favours crops with adjacent fragments — the likely regression mechanism.
4. Docstring still describes the old tight/expanded pair (`ocr.py:180-187`).

No crash risk: boxes are clamped (`ocr.py:39-45`) and degenerate sides skipped (`ocr.py:213`). Runtime improved (851 s vs 1084 s), so no timeout concern.

Reason: it drops vertical padding and can shrink below the tight box, and scores worse than S07 on both splits.
