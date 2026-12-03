# S13 — empty-cell retry (parent S07)

**Rule compliance: PASS.** Inference only, weights untouched (`runtime/ar03_solver/baseline/ocr.py:26-30`, `/assets/models/PP-OCRv6_tiny_rec`, `device="cpu"`). Single diff hunk vs S07 (ocr.py:243-295); no page/dataset literals in `runtime/` (grep for PMC/example_id clean). No cross-page state: `retry_cells`/`retry_crops` are function locals (ocr.py:243, 279-289); only the `lru_cache(maxsize=1)` model persists (ocr.py:19). `solve.py` byte-identical to S07; `--serve` intact (solve.py:115-121). Threads from cgroup quota (runtime.py:8-25).

**Overfit risk: HIGH — missing confidence gate.** ocr.py:276-295 retries *every* empty cell on the 2x-widened crop and accepts any non-empty string (ocr.py:294): no score floor, no length sanity check. Measured on the recorded train run: 25 cells newly filled over 10 pages — 1 exactly correct, 24 wrong; 16 of those cells are blank in gold and were filled with `R`, `)`, `0`, `。` hallucinations. Page TEDS delta vs S07: mean -0.00040, worst PMC1609117_4 -0.026 (9 fills, 0 correct), best +0.005, zero pages >+0.01.

**Correctness/crash.** The retry runs after all text is assigned and is not guarded: if the second `predict` raises, `recognize` aborts and `pipeline.py:57-62` wipes every cell's text in that table — a partial-loss path that did not exist before. `MemoryError` is caught nowhere (pipeline catches RuntimeError/ValueError/OSError only) → process death. Result-count mismatch silently drops the retry (ocr.py:291), inconsistent with the strict check at ocr.py:231.

**Memory:** low — largest cell 27k px, 2x copy ≈0.4 MB, ≤350 cells/page.

**Finalist: NO** — regresses its parent (train 0.83714 vs 0.83754; public 0.83463 vs 0.83461 is noise) with 24/25 retries wrong. A score-gated retry (≥0.5 and ≥2 chars) is the only version worth revisiting.
