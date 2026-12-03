# Findings log

## F0 — Metric anatomy (from read-only code)
- Page score = TEDS(page prediction HTML vs reference HTML). Tables matched 1:1 by bbox IoU >= 0.5; unmatched tables enter denominator `pred+true-matches`, so both misses and false positives hurt.
- TEDS is tree-edit distance on `<table><tbody><tr><td>` with rowspan/colspan attributes and cell text (Levenshtein on text).
- Cell bbox is NOT used by the metric; only table bbox (matching) matters.
- Baseline `validate()` is all-or-nothing: any table with a grid hole / invalid span raises, and `solve.py` catches it returning `{"tables": []}` for the WHOLE page -> score 0 for that page.
- Baseline `recover()` drops a table when `len(cells) != len(bboxes)` -> 0 for that table.

## F1 — Dataset shape (train 100)
- 87 pages single table, 12 pages 2 tables, 1 page 3 tables (114 tables).
- Grid sizes: rows 3..37, cols 2..13; typical 4-6 cols.

## Measurements so far (train / public)
| ID | Change | train | public |
|----|--------|-------|--------|
| S01 | baseline copy | 0.80426 | 0.77964 |
| S02 | structural sanitization + per-table isolation | 0.81137 | 0.80858 |
| S03 | OCR line bands + wide split + rule removal | 0.67749 | pending |

- S02 gain is much larger on public (+0.0289) than train (+0.0071): public has more pages that were zeroed by grid/table-drop or table-level exceptions. Only train page PMC3025843_4 changed (0.000 -> 0.711).
- S03 regressed 97/100 train pages: morphological rule removal erased glyph strokes ("800"->"0AA", "Nicotine"->"AAahaalAA"). Long multi-line cells did improve (PMC4358703_2 0.632->0.820; PMC2777139_5 +0.094). Conclusion: line-band segmentation is promising; stroke-erasing rule removal is fatal.

## Geometry finding
- Predicted cell bboxes are text-tight (median width ~2% of table width wider than reference text boxes, centre offsets <5% of table height), while reference cell bboxes tile the cell area. Tight/sub-part SLANet boxes truncate text ("Technique"->"hnique", "Doctors"->"octors").
- Next lever: rebuild shared row/col boundaries ("consensus tiling") from SLANet box medians so every crop covers the whole cell, and crop each detected text band to its ink bbox.

## 2026-12-02 12:0x UTC — S04 measured: band splitting is a wash
- S04 (cand04-ocrbands: cell crop -> ink line bands -> per-band rec, wide split, batch 16; bboxes unchanged) train 0.79882 / public 0.80648.
- Parent S02: 0.81137 / 0.80858. Delta -0.0126 train / -0.0021 public.
- Per-page train: 17 improved >0.01, 50 worse. Gains concentrate on long multi-line cells (PMC4358703_2 +0.258, PMC4508517_10 +0.105); losses on ordinary single-line cells (PMC2989948_9 -0.451), i.e. band detection fragments single text lines.
- Conclusion: line-band re-splitting on text-tight boxes is not a net win. The untested part of F-geometry is the box itself: SLANet boxes are text-tight and cut glyphs; S04 never expanded them.
- Next S05: median column/row boundary tiling (midline between adjacent column text edges) to recover cut glyphs, keeping band splitting only for genuinely multi-band cells.

## 2026-12-02 12:55 UTC — S05 (widened crops only) rejected
- S05 train 0.80783 / public 0.79901, both below S02. 32 pages improved, 54 worse.
- Gains on multi-line headers (PMC3204272_2 +0.314, PMC4358703_2 +0.304) but catastrophic on diagram-like tables (PMC2989948_9 -0.414): widened crops pulled arrow/"+" glyphs of the neighbouring sprite boxes into the cell text.
- Lesson: expansion alone is unsafe; it needs a per-cell guard.

## 2026-12-02 13:25 UTC — S06 (dual crop + confidence selection) accepted, best so far
- S06 train 0.82969 (+0.0183 vs S02), 55 pages improved / 16 worse, worst page -0.048. Mechanism is broad and low-variance, not a few lucky pages.
- The recognizer exposes `rec_score`; selection rule = wide reading wins only if score > tight + 0.02, or scores within 0.02 and wide text is longer. This keeps tight text when the wide crop drags in neighbouring ink.
## 2026-12-02 14:20 UTC — S07 (gated per-line third reading) accepted, best
- S07 train 0.83754 / public 0.83461; vs S06 +0.0078 / +0.0161, vs S02 +0.0262 / +0.0260.
- Train per-page: 23 improved >0.005, 3 worse (worst -0.008) — clean, additive gain over the dual-crop selection.
- Band reading only fires when the crop really has >=2 ink bands and every band's rec_score clears the best tight/wide reading by 0.06, so S04's fragmentation losses do not reappear.
- Next S08: same gated band reading applied to the widened crop (multi-line *and* horizontally truncated), which no current view covers.

## 2026-12-02 15:05 UTC — S08 (wide-crop bands) marginal
- S08 train 0.83831 / public 0.83531 vs S07 0.83754 / 0.83461: +0.0008 / +0.0007, but page effects are mixed (15 up / 17 down, worst -0.038). Treated as noise-level, not a mechanism; kept as a measured candidate only.
- Independent review of S07 (`board/reviews/review-S07.md`): rule-clean, finalist-worthy; flags that empty-text bands were still counted in the confidence floor. Fixed in S09.
- Next S09: snap the estimated wide-crop boundaries to detected ruled table lines (morphology), with the median-tiling estimate as fallback — targets both truncation and neighbour bleed without a per-cell gamble.

## 2026-12-02 15:35 UTC — S09 (ruling-line snapping) neutral
- S09 train 0.83683 / public 0.83470 vs S07 0.83754 / 0.83461: -0.0007 train, +0.0001 public. No measurable effect; kept only as a structural-diversity candidate.
- Structure lever closed by offline count: only 21 of 217 reference colspan cells are reconstructable from predicted split cells, so span repair has a low ceiling. Do not spend proposals on span inference.

## 2026-12-02 16:00-17:20 UTC — S10..S13: OCR micro-variants are at the plateau
| ID | Change | train | public |
|----|--------|-------|--------|
| S10 | 2x upscale view for short cells | 0.83760 | 0.83371 |
| S11 | one-sided left/right crops instead of both-side wide | 0.82618 | 0.82670 |
| S12 | exact 2-of-3 consensus over views (+upscale 3rd vote) | 0.83618 | 0.83274 |
| S13 | empty-cell retry on 2x wide crop | 0.83714 | 0.83463 |
- All four land at or below S07/S08; S11 proves the both-side wide crop matters (removing it costs -0.011).
- Independent search (`board/methods/independent-search-01.md`, proxy instrument mean |err| 0.0028) says structure 7.7 pts vs text 8.6 pts, text loss concentrated in 5% of cells, and static text repair / span inference from boxes are measured dead.
- Offline M2 simulation on S07 predictions (phantom-column + continuation-row merge) fires on 2 pages only: +0.0006 mean, one page -0.126. Rejected without spending a proposal.
- Next S14: ink-valley merge of horizontally split cells (pixels, not bboxes), the one untested signal for the span bucket.

## 2026-12-02 18:20 UTC — S14/S15 (ink-valley span merge) rejected; budget exhausted
- S14 (gap <= 0.35*w+2, valley < 0.8) train 0.77521 / public 0.77391: -0.062. Over-fires on borderless tables where every gap has ink.
- S15 (gap 1..3 px, <=10% cell width, valley < 0.9, max 2 merges/table) train 0.82634 / public 0.81527: still -0.011. The valley signal does not separate split cells from real narrow columns; the span bucket stays closed.
- Final ranking (train/public): S08 .83831/.83531, S10 .83760/.83371, S07 .83754/.83461, S13 .83714/.83463, S09 .83683/.83470, S12 .83618/.83274, S06 .82969/.81848, S02 .81137/.80858, S05 .80783/.79901, S04 .79882/.80648, S11 .82618/.82670, S01 .80426/.77964, S03 .67749/.70661.
- Reviews: `board/reviews/review-S02/S04/S06/S07/S08/S09/S10/S11/S12/S13.md`. Passed as finalist: S02, S07, S08. Rule-clean with bounded defects: S09 (TypeError only on all-span tables), S13 (ungated empty-cell retry).
- Final K=5 for private: S08, S09, S13, S07, S02 — best public scores plus structural diversity (S02).

## 2026-12-02 19:10 UTC — finalization submitted, private status = failed
- `finalize` accepted the batch (batch_digest 8430c636…, finalized_at 18:57:31Z). Exactly K=5 distinct IDs, no re-submission.
- `result --measurement private --wait` returns `{"status": "failed", "score": null}` twice (18:58 and 19:10), `retryable_measurements` empty. The API exposes no error detail for private; no score is invented here.
- Campaign totals: 15 proposals, 15 evaluated, best public TEDS 0.83531 (S08), public AUC 12.3495.
- Operator follow-up needed: why the private batch reports failed. Candidate-side risk noted in reviews: S09 can raise TypeError only when every cell in a table is multi-span; S13 retries empty cells without a confidence gate.
