# Review — S12 (exact 2-of-3 consensus + upscale third vote)

**Verdict: NOT finalist-worthy.** No measurable gain over S07; slightly negative on both splits, and the consensus path is largely inert.

**Rule compliance (clean).**
- Only `baseline/ocr.py` differs from the parent (`diff -rq cand07 cand12`); `solve.py` is byte-identical to S07, so `--serve` is preserved (`solve.py:115-126`) and parameters are still rejected (`solve.py:43-44`).
- Fixed models on CPU: `detection.py:10-11,38` (DocLayout-YOLO); `ocr.py:17,27-31` (PP-OCRv6_tiny_rec); `structure.py:12,22-26` (SLANet_plus).
- No training code, no page/dataset identifiers, no content-keyed caches; only `lru_cache(maxsize=1)` model loaders (`detection.py:15`, `ocr.py:20`, `structure.py:15`). Metric untouched.

**Overfit risk: low-moderate.** No train gain means it is not fitted to train, but `SCALE_CONFIDENCE_MARGIN=0.03` and `crop.shape[0] < 48` (`ocr.py:14,243`) are tuned magic constants from the S10–S13 sweep — noise-chasing risk, not page hardcoding.

**Correctness/robustness.**
- `_fuse` requires three same-length views (`ocr.py:192-194`); `band_text` is a multi-line join and almost never matches base length, so bands never vote. Only short, band-less cells with a valid expanded box can fuse.
- Docstring claims "independent crops" (`ocr.py:181`), but the third view is a 2x resize of the tight crop (`ocr.py:246`) — correlated, not independent.
- Base can be double-counted when it came from third/expanded (`ocr.py:293-297`); ties fall back to insertion order. A lower-confidence two-vote pair can override the highest-confidence reading — a plausible tail-loss mechanism.
- An extra 4x-pixel crop per short cell joins one batch predict (`ocr.py:242-248,261`); uncapped peak memory on 2 GiB cold pages. No crash path found: `score=None` and result-count are handled (`ocr.py:262`).

**Evidence.** Train 0.83618 vs S07 0.83754 (−0.00136; paired t=−1.61 over 100 pages: 38 up / 51 down / 11 same); public 0.83274 vs 0.83461 (−0.00188). Both inside the documented 0.003 noise band (`methods/independent-search-01.md`).
