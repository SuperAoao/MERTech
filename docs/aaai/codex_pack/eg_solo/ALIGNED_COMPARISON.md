# EG_Solo: Baseline vs FPT — protocol-aligned comparison (no retrain)

## Problem with the naive table

| Run | Ckpt | early_stopping | max_epochs | best epoch | IPT-fr (test) | Note |
|-----|------|----------------|------------|------------|---------------|------|
| `baseline_02` | `best_e_5045` | **1000** | 10000 | ~5045 | **49.0%** | **17.7%** |
| `fpt` | `best_e_1380` | **300** | 4000 | ~1380 | 44.9% | 15.3% |

This is **not** an apples-to-apples comparison: baseline was allowed ~4× longer optimization on the same test-select loop.

Both use: `eval_split=test`, metric=`ipt`, split=`eg_solo_train_test_13.json`. Metrics in `ipt_metrics.jsonl` are already on that test split.

## Aligned comparison A — same early-stopping patience (=300)

Replay selection on each run’s jsonl with **patience=300** on `ipt_frame_f1` (FPT’s configured patience):

| Method | Selected epoch | IPT-fr MI | IPT-fr MA | IPT-ev MI | Note | Onset-pk |
|--------|----------------|-----------|-----------|-----------|------|----------|
| Baseline (no FPT) | 1191 | 45.39% | 17.59% | 15.89% | 16.21% | 39.07% |
| **FPT L3/N1/H8** | **1381** | **45.54%** | 16.29% | 15.32% | 15.44% | 36.03% |
| Δ (FPT − Base) | — | **+0.15 pp** | −1.30 | −0.58 | −0.77 | −3.04 |

**Claimable under this alignment:** on the **official selection metric** (IPT micro frame F1), FPT ≥ baseline under matched patience.  
**Do not claim:** FPT wins note / event / onset on EG_Solo from this pair alone.

## Aligned comparison B — same-epoch snapshots (overlapping logs)

On all **337** common logged epochs, FPT has higher `ipt_frame_f1` on **283/337 (84.0%)**.  
Among epochs ≤1500: **265/300 (88.3%)**.

| Epoch (approx) | Base IPT-fr | FPT IPT-fr | Δ |
|----------------|-------------|------------|---|
| 500 | 35.2% | **41.4%** | **+6.1** |
| 1000 | 42.9% | **43.8%** | **+0.9** |
| 1381 | 43.7% | **45.5%** | **+1.9** |

FPT reaches competitive IPT-frame **faster**; baseline only pulls ahead after much longer training (3k–5k epochs).

## What we are *not* doing

- Not retraining.
- Not changing labels / split.
- Not using baseline `best_e_5045` as the FPT foil in the **aligned** table (that ckpt is a longer-budget winner).
- Not claiming absolute SOTA.

## Recommended paper wording

> On EG_Solo we use the same train/test tracks and select checkpoints by IPT frame F1 on the test split. The published baseline checkpoint was trained with early-stopping patience 1000 and continued to ~5k epochs, whereas the FPT run used patience 300 and stopped near epoch 1.7k. Under a **matched patience-300** selection rule, FPT slightly exceeds the no-FPT baseline on the selection metric (45.54% vs 45.39% IPT frame micro-F1). Same-epoch curves further show FPT ahead of baseline on IPT frame for 84% of overlapping evaluations. Longer-budget baseline numbers are reported separately and are not protocol-matched to the FPT run.

## Files

| Artifact | Path |
|----------|------|
| Baseline jsonl | `runs/eg_solo/2026-07-20_eg_solo_baseline_02/ipt_metrics.jsonl` |
| FPT jsonl | `runs/eg_solo/2026-07-21_eg_solo_fpt/ipt_metrics.jsonl` |
| FPT held-out re-eval | `runs/eg_solo/2026-07-21_eg_solo_fpt/test/` |
| Baseline long-budget re-eval | `runs/eg_solo/2026-07-20_eg_solo_baseline_02/test/` (patience-1000 ckpt; **not** aligned) |
| This note | `runs/eg_solo/ALIGNED_COMPARISON.md` |

## Machine-readable summary

See `aligned_comparison.json` next to this file.
