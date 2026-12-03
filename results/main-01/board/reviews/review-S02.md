# S02 (cand02-structfix) review

**Verdict: finalist-worthy — yes.** Generic, non-crashing structure repair; no regressions.

## Rule compliance
- **Training: none.** Only `baseline/pipeline.py` and `baseline/structure.py` differ from baseline; `detection.py`/`ocr.py` and the model constants (structure.py:12, ocr.py:11, detection.py:11) are byte-identical. No fine-tuning, no new weights.
- **Page-specific hardcoding: none.** New constants are generic geometry only: 1.0 px minimum cell extent (structure.py:260,300) and a shift-right placement loop (structure.py:172). No ids, filenames, splits, hashes.
- **Cross-page accumulation: none.** No new module state; only pre-existing `lru_cache` model singletons (structure.py:15, ocr.py:15, detection.py:15). Per-page work is pure.
- **Deps: unchanged.** No new imports beyond already-used numpy; no requirements edit.
- **Interface: preserved.** `solve.py` byte-identical (empty diff); `--serve`, one JSON line in/out, empty `parameters`.

## Overfit risk: low–moderate
Gain comes from **one page**: 99/100 train pages score identically; only PMC3025843_4 goes 0.000→0.711 (+0.7105 = whole delta 0.8043→0.8114). Public +0.0289 (0.7796→0.8086) matches ~1 page. S01's failure there was `ValueError: grid must include empty cells`, exactly what `_fill_grid` repairs — principled, not fitted — but the effect size rests on a single example.

## Correctness / crash (executed)
- Per-table isolation (pipeline.py:47-51), OCR fallback keeping structure (57-63), invalid-table drop (83-86): all verified by running `solve()` with stubs.
- 20k-case fuzz of `_fill_grid`/`synthesize_bboxes`: 0 validation failures, 0 None bboxes, worst 4.25 ms.
- Detection counters unchanged (tp/fp/fn 114/1/0 both).
- **Latent:** `TypeError` is absent from catch tuples (pipeline.py:49,59; solve.py:64); `cell_image(None)` raises TypeError and would kill the `--serve` loop. Not reachable via current grid synthesis (fuzz), but one edit away.
- Duplicate-cell spans are relocated right instead of dropped (structure.py:172), risking invented columns on malformed HTML. No cap on rows*cols fillers (stdout 1 MB limit only).
- Stray `__pycache__/*.pyc` shipped (headers match source).
