# S08 independent review

Snapshot `cand08-widebands`: only `runtime/ar03_solver/baseline/ocr.py` differs from S07 (added wide-crop text bands, ocr.py:219-231, 255-292); solve.py and solution.json are byte-identical.

**Rule compliance — pass**
- Fixed models, CPU only: detection.py:10-24,38; structure.py:12,22-26; ocr.py:16,26-30. No training, optimizer, fit, state_dict or save calls anywhere (grep clean).
- No page/dataset hardcoding: no PMC ids, dataset paths or per-example constants; thresholds are generic (ocr.py:11-13,153,166,174).
- No cross-page accumulation: all state is local to `recognize`/`solve` (ocr.py:187-231, pipeline.py:36-88); only model `lru_cache`s persist (detection.py:15, structure.py:15, ocr.py:19), which the rules allow. No file writes or network.
- `solve.py --serve` preserved unchanged (solve.py:115-132); candidate ships code only, no cached data.
- CPU threading follows cgroup quota (runtime.py:7-26); `cv2.setNumThreads(1)` pipeline.py:27.

**Correctness / crash / time**
- Per-table isolation intact (pipeline.py:45-88): bad tables skipped, validation rejects malformed grids (schema.py:6-46).
- New fan-out (tight + expanded + bands for both, ocr.py:201-227) enlarges the crops list and one batched predict. Large tables can allocate hundreds of crops under the 2 GiB cold limit; a result-count mismatch raises ValueError (ocr.py:243-247) and blanks that table's text. Graceful, but a silent regression path.
- Warm run: 760 s over 100 pages, mean 7.6 s, max 34.6 s — faster than S07 (10.8 s mean). No per-page timeout is specified.

**Overfit**
- Train 0.83831 vs S07 0.83754 (+0.00077); public 0.83531 vs 0.83461 (+0.00070). Train-public gap 0.0030, unchanged from S07 — no leakage signal.
- 22 pages improved, 25 regressed, 53 unchanged; max +0.090/-0.038. Gain is narrow, and the tie-break prefers longer text (ocr.py:276,289), which can capture neighbour ink on unseen layouts.
- teds_struct is identical (0.9230): text-only effect; cell_f1 +0.0014.

**Verdict: YES** — best public score with an unchanged train/public gap and no rule breach; the gain is real but small (+0.0007), so it is a low-risk finalist rather than a clear favourite.
