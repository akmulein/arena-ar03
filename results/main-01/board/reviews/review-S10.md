# Review S10 (cand10-upscale)

**Verdict: not finalist.** Train 0.83760 vs parent S08 0.83831 (-0.00071); public 0.83371 vs 0.83531 (-0.00160). `teds_struct` and cell counts are identical (8637 true / 9499 predicted); `cell_correct` 4908 vs 4944 (-36) — a pure text-level net loss.

## Rule compliance
- No training/weights: model dir `ocr.py:18`, `device="cpu"` `ocr.py:30` (also detection.py:38, structure.py:25).
- Interface intact: `diff -rq` shows only `ocr.py` differs from cand08; `--serve` untouched (`solve.py:115-127`).
- No page/dataset hardcoding: no PMC/example-id/file lookups in `runtime/`; only generic constants `ocr.py:14` (margin 0.03), `ocr.py:231` (height < 40), `ocr.py:234` (2.0x).
- No cross-page accumulation: `pending`/`crops` are function-local (`ocr.py:193-196`); only the model is `lru_cache`d (`ocr.py:20-30`); no module-level mutable containers (AST scan).
- CPU caps: `pipeline.py:27` `cv2.setNumThreads(1)`; `configure_cpu_threads()` at `solve.py:22`.

## Overfit risk: medium
Three constants, global but evidently train-tuned. Per-page churn is 47 up / 43 down with mean -0.00071 = noise, not signal. Mechanistically PP-OCR rec normalizes crop height (~48 px), so 2x pre-upscale is largely a resampling change — exactly this churn. No rule violation, but no generalizable mechanism.

## Correctness / crash / memory / time
- No crash path: `cell_image` guards empty crops before the resize (`ocr.py:198-202`); `cv2.resize` is safe for h>=1.
- Ordering leak: scaled text is applied before the expanded comparison (`ocr.py:280-286` then `287-293`), so a scaled win raises `score` and suppresses a better wide reading (needs +0.03 instead of +0.02). Line 286 can set `score=None`, blocking the wide fallback when text just became non-empty.
- Memory: one extra crop per short cell (~4x its pixels), bounded; 2 GiB ample.
- Time: solver sum 889.8 s vs 760.1 s (+17.1%); max 38.5 s vs 34.6 s. `RUNNER_TIMEOUT=604800` (`evaluator/reliability.py:9`), no hard breach.

**No** — 17% more CPU and loses on both splits with zero structural gain.
