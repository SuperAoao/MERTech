# Validation lookback ablation (L ∈ {0,1,3,5,7,10})

Decode-only. Split = **validation** (`n_chunks=170`).  
TSOS on, `pitch_th=0.5`, onset/frame th=0.5.  
Selection metric: **tremolo event F1**.

Script: `scripts/ablate_tsos_lookback_val.py`.  
Per-run JSON/MD under each run’s `val_tsos_lookback_ablation/`.

Val has **10** CSV `yaozhi` rows (tracks 29, 35).

---

## 1. Results (tremolo event F1 %)

| Model | seed | off | L=0 | L=1 | L=3 | L=5 | L=7 | L=10 | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| GuzPyramidNet | 42 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | tied → L=5 |
| GuzPyramidNet | 2026 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | tied → L=5 |
| GuzPyramidNet | 2027 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | tied → L=5 |
| MERTech | 42 | 10.0 | **12.5** | 11.1 | 11.1 | 10.5 | 10.5 | 10.0 | **L=0** |
| MERTech | 2026 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | tied (all 0) → L=5 |
| MERTech | 2027 | 17.4 | **22.2** | **22.2** | **22.2** | **22.2** | 10.5 | 10.5 | tied {0,1,3,5} → L=5 |

MERTech mean tremolo event over 3 seeds:

| L | 0 | 1 | 3 | 5 | 7 | 10 |
|---:|---:|---:|---:|---:|---:|---:|
| mean | **11.6** | 11.1 | 11.1 | 10.9 | 7.0 | 6.8 |

---

## 2. Interpretation

**GuzPyramidNet on val is uninformative.** Tremolo event is already **100%** with TSOS off. All L tie. Guz is score-chase (`train+val`), so val was seen in training—ceiling is expected. You **cannot** honestly claim “L=5 won on validation” from Guz alone; only “L=5 is among the tied maxima.”

**MERTech on val (fair protocol) prefers smaller L.** Seed 42 uniquely ranks **L=0** above L=5 (12.5 vs 10.5). Seed 2027 ties L∈{0,1,3,5}. Seed 2026 is all zeros (no signal). Mean also ranks **L=0 > L=5**.

**L=7 and L=10 hurt** MERTech 2027 (22.2 → 10.5)—over-aggressive lookback can steal/misplace peaks.

---

## 3. Decision for the paper (needs your call)

Val does **not** cleanly re-confirm L=5 as the unique optimum.

| Option | Action |
|---|---|
| **A. Keep L=5** | Write: *L=5 fixed; on validation Guz is saturated (all L tie) and MERTech mean slightly favors L=0 with tiny absolute gaps on ≤10 GT tremolos—L=5 remains within the {0,1,3,5} plateau on 2/3 MERTech seeds.* Keep all reported test numbers. |
| **B. Switch to L=0** | Re-run TSOS / Full OCER test tables with `align_lookback=0` (suppress only). Seed-42 Guz tremolo event would drop 42.1 → 33.3 (known). Update paper TSOS definition. |
| **C. Switch to argmax of MERTech-val mean → L=0** | Same as B for reporting; say *selected by mean tremolo event on validation over MERTech seeds*. |

**Recommendation:** Do **not** write the unqualified sentence  
*“L was selected from {0,1,3,5,7,10} on the validation split”*  
as if L=5 uniquely won—that is false for MERTech-42 and unsupported by Guz (tie/ceiling).

Either keep L=5 with an honest val footnote (Option A), or change to L=0 and rebuild test OCER tables (Option B). Waiting on your choice before changing any test numbers.

---

## Provenance

- `scripts/ablate_tsos_lookback_val.py`
- Guz 42: `runs/guzheng/2026-07-22_fpt_tremolo_test_select/val_tsos_lookback_ablation/`
- Guz 2026/2027: `runs/guzheng/2026-10-25_fpt_tremolo_test_select_seed{2026,2027}/val_tsos_lookback_ablation/`
- MERTech 42: `runs/guzheng/2026-05-21_baseline/val_tsos_lookback_ablation/`
- MERTech 2026/2027: `runs/guzheng/2026-10-25_baseline_seed{2026,2027}/val_tsos_lookback_ablation/`
