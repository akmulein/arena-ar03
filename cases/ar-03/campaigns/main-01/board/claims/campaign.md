# Claims — AR-03 main-01

Budget: 15 proposals, K=5 finalists, N=1. All candidates evaluated on 100 train (warm) + 100 public (cold). Budget exhausted 2026-12-02; finalization submitted.

## Claims and outcomes
| ID | Claim | Status | Evidence |
|----|-------|--------|----------|
| C1 | Baseline reproduction establishes reference TEDS and failure modes | closed | S01 0.80426 / 0.77964 |
| C2 | Structural sanitization recovers pages zeroed by all-or-nothing validate() | closed (kept) | S02 0.81137 / 0.80858; review pass |
| C3 | Cell-crop preprocessing raises the text component of TEDS | closed (confirmed) | S06/S07/S08 gain +0.026 public; text-truncation cells 1551 -> 1122 |
| C4 | Detection/preprocess tuning raises table recall | cancelled | detection already matches 114/114 tables; predicted table boxes already >= reference (1.03x/1.08x) |
| C5 | Span inference can recover colspan cells | cancelled (measured dead) | only 21/217 reconstructable; valley merge S14/S15 both negative |

## Finalists sent to private (K=5)
| ID | Mechanism | train | public | Review |
|----|-----------|-------|--------|--------|
| S08 | tight/wide/band/wide-band views, gated by rec_score | 0.83831 | 0.83531 | pass |
| S09 | S07 + ruled-line boundary snapping | 0.83683 | 0.83470 | rule-clean, flat |
| S13 | S07 + empty-cell retry on 2x wide crop | 0.83714 | 0.83463 | rule-clean, bounded risk |
| S07 | tight/wide/band views, gated | 0.83754 | 0.83461 | pass |
| S02 | structural sanitization + per-table isolation | 0.81137 | 0.80858 | pass |

## Rules reminders
- No training, no page-specific rules, no model swaps. Every candidate: immutable snapshot via client.py propose, full train then full public. Independent reviews live in `board/reviews/`.
