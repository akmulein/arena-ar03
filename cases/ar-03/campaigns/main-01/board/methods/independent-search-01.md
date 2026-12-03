# Independent mechanism search 01 — AR-03 (S09 snapshot)

Method: rebuilt a page-level TEDS proxy offline (row/col DP over `table>tbody>tr>td`, span rename = 1, text = Levenshtein/maxlen, `n_nodes` denominator per `teds.py`). Validated on S09 train: mean |err| 0.0028, max 0.0158 — deltas < 0.003 are noise. Numbers are measured on the 114 S09 train tables.

## Evidence base
- `teds` 0.837 vs `teds_struct` 0.923 → structure 7.7 pts, text 8.6 pts. Per-table median 0.896; 15 tables < 0.70; worst 10 tables carry 25.8% of all table loss.
- Text cost is concentrated: top 5% of cells = 48.5% of text loss, top 10% = 66%.
- Substitutions 3028 cells: 49% lev=1, 69% lev<=2; 506 numeric-numeric (383 lev=1). Top confusions: Unicode dashes (48+35), decimal separators (41), then `l/I`, `5/S`, `0/O`.
- 12% of predicted cells are empty; 345 ref-text cells left empty (2.6 pts ceiling).

## Rejected by measurement (do not re-propose)
1. **Span inference from predicted geometry.** Oracle span merge is worth **+0.0549**, so the bucket is real — but it has no bbox signal: gap/pitch median **0.97** for true span splits vs **1.00** for real boundaries; fragment x-offset p10 **-0.14** vs **-0.16**. Distributions identical; confirms the 21/217 count.
2. **Static text repair.** Dash canonicalisation **-0.0002**, per-column decimal separator **+0.0000**, letter→digit **+0.0003**, in-column token voting **-0.0338** (overwrites correct reads).
3. **Ungated sparse-row merge** (1 populated cell + vertical-gap test): 66 fires, **-0.0099**.

## M1 — Character-level fusion of the three existing views (rank 1)
Changes `baseline/ocr.py::recognize`. S06/S07 pick one winner per cell and discard the other readings. Keep all three strings (tight / wide / band-join), align, per-position majority vote; accept the fused string only when >=2 views agree on length and alignment cost <=1. Fixes 1482 lev=1 substitutions with **zero extra inference**.
Risk: view errors are correlated (same pixels); misalignment can garble — gate on modal length and agreement.
```
for cell, views in pending:            # 2-3 strings already computed
    base = argmax_score(views)
    alts = [v for v in views if len(v)==len(base)]
    if len(alts) < 2: keep(base); continue
    fused = "".join(majority(alts[k][i] for k in range(len(alts))) for i in range(len(base)))
    if agree(alts) >= 2 and fused != base and score(fused) >= score(base)-0.02: keep(fused)
```
Expected +0.003..+0.010. CPU: string ops only.

## M2 — Population-gated grid repair (rank 2)
Changes `baseline/structure.py::recover` (before `_fill_grid`). Two table-level decisions:
(a) **phantom column** — a column whose filled-cell count <=0.45x the median column population, whose populated cells hug the left neighbour (gap < 0.3x that boundary's median gap), is merged into the left column. Fires on PMC3475669_6 (9 cols vs 8, table 0.334).
(b) **continuation-row parity** — if >=75% of one row parity has exactly one populated column, merge each into its full neighbour via the union crop, accepted only by the S06 confidence rule. Fires on PMC2529294_2 (15 rows vs 8, table 0.384, text otherwise near-perfect). Ungated per-row merging already measured **-0.0099**; the population/parity gate *is* the mechanism.
Risk: legitimately sparse columns/rows get merged (2 units lost each).
```
pops = [count_filled(t, c) for c in range(cols)]
for c in range(1, cols):
    if pops[c] <= 0.45*median(pops):
        if all(populated cells of c hug c-1) and words_close(left, c):
            merge_column(t, c-1, c)          # text join, colspan sum
```
Expected +0.004..+0.008. CPU: negligible.

## M3 — Ink-valley span decision on the row band (rank 3)
Changes `baseline/structure.py` (helper shared with `ocr._text_bands`). Decide spans from **pixels**, not bboxes. Per row band, build the vertical white-run profile across the table; where the boundary between two predicted cells has no white valley >=0.8x the table's median intra-cell space, the cells are one cell → emit colspan and join text.
Risk: borderless tables have shallow valleys, so it may fire broadly; needs a margin gate. Targets the 5.5-pt span bucket, the largest untapped one, with a signal bbox geometry cannot see.
```
for band in row_bands(table):
    prof = white_run_profile(gray[band])          # per-x max white run
    for (a,b) in zip(row, row[1:]):
        if min(prof[a.x1:b.x0+1]) < 0.8*median_intra_space:
            merge(a, b)                            # colspan, text join
```
Expected +0.005..+0.020 if the valley signal separates; highest variance.

**Ranking rationale:** M1 best gain/CPU (0 inference, 3028-cell target). M2 small but near-free, rescues two cliff tables. M3 biggest ceiling, most risk; S09 only snapped crops with rulings, never decided spans.
