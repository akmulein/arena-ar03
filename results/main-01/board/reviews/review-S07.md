# S07 (cand07-tripleview) review

## 1. Rule compliance
- Only `runtime/ar03_solver/baseline/ocr.py` differs from parent S06 (`diff -rq`); `solve.py` is byte-identical to baseline, so `--serve` is unchanged (`solve.py:115-126`), and `parameters` are rejected (`solve.py:43-44`).
- No training: fixed weights loaded read-only from `/assets/models/PP-OCRv6_tiny_rec` (`ocr.py:16-30`).
- No page-specific rules: grep found no `example_id`/filename/asset keying; banding is generic (`ocr.py:140-176`).
- No cross-page state: module constants plus `lru_cache(maxsize=1)` model only (`ocr.py:11-13,19`); no mutable accumulation.
- No model/dependency swap: new `cv2` use is a lazy import of an existing dependency (`ocr.py:143`).

## 2. Overfit risk (mild)
Selection is per-cell confidence only (`ocr.py:255-272`), never page-keyed. Constants `0.06` (`:13,269`) and band geometry (`:153,166,174`) were tuned on train, and train gain is concentrated: top page = 25% of gross gain, top 5 = 55%, 31 pages up / 9 down (max loss -0.008). However public 0.83461 vs parent 0.81848 (+0.0161) exceeds the train gain (+0.0079), so the rule generalizes rather than memorizing pages.

## 3. Correctness risks
- Band crops are vertical slices of the tight crop (`ocr.py:213-217`), inheriting its horizontal truncation; S07 outputs partial lines ("May hav", "No ver" on PMC4358703_2).
- Empty-text bands are omitted from `parts` (`:260-265`) while their score still feeds `floor_score`, so the gate can accept a reading with a silently missing line.
- `floor_score` skips `None` scores (`:262-266`), weakening the gate when only one band is scored.
- `0.012*width` threshold (`:153`) can split one line at wide word gaps, adding spurious spaces.
- No crash observed: 100/100 valid, no OCR errors, median wall 7.85→9.04 s, max 37.6 s.

## 4. Recommendation
**Finalist: yes** — rule-clean minimal generic change with a gain that replicates on public; only minor band-path truncation/drop edge cases.
