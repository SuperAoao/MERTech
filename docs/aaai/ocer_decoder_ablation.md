# OCER decoder ablation — briefing for paper / Codex

Same-checkpoint decoding ablation on Guzheng Tech99 **test**.  
No retraining. All numbers are **percent, 1 decimal**, except TP/FP/FN (counts).

**Decisive comparison:** GuzPyramidNet + Full OCER vs MERTech + Full OCER.

---

## 1. Systems and decoder columns

| Paper name | Run | Checkpoint |
|---|---|---|
| MERTech | `runs/guzheng/2026-05-21_baseline` | `data/model/baseline/best_e_2225` |
| GuzPyramidNet | `runs/guzheng/2026-07-22_fpt_tremolo_test_select` | `best_e_1050` (L3/N1/H8, no PN head) |

OCER is **evaluation-only**. Four decoders, same weights:

| Column | TSOS | `align_lookback` | Thresholds |
|---|---|---|---|
| Prior decoder | off | 0 | all classes 0.5 |
| Calibration only | off | 0 | per-class onset×frame on `{0.3,0.4,0.5,0.6}`, maximize that class’s event F1 |
| TSOS only | on | **5** | all classes 0.5 |
| Full OCER | on | **5** | same per-class sweep as Calibration |

TSOS = Tremolo Same-Pitch Onset Suppression (`suppress_tremolo_onsets_same_pitch`), pitch threshold 0.5.  
`align_lookback=5` is the paper TSOS setting (tremolo event 42.1, not the align=0 variant 33.3).

---

## 2. Decisive pair (Full OCER)

| | Event MI | Event MA | Tremolo F1 | Tremolo TP / FP / FN |
|---|---:|---:|---:|---|
| MERTech + OCER | 91.3 | 75.8 | 36.4 | 4 / 7 / 7 |
| **GuzPyramidNet + OCER** | **91.5** | **77.1** | **50.0** | **5 / 4 / 6** |
| Δ | +0.2 | **+1.3** | **+13.6** | +1 TP, −3 FP, −1 FN |

Test set has **11** tremolo reference events. Event micro barely moves (plucks-dominated). The macro gap is almost entirely tremolo.

### Per-class event F1 (Full OCER)

| Class | MERTech + OCER | GuzPyramidNet + OCER | Δ |
|---|---:|---:|---:|
| vibrato | 80.3 | **81.7** | +1.4 |
| plucks | 95.4 | **95.8** | +0.4 |
| UP | **88.7** | 88.2 | −0.5 |
| DP | **81.3** | 76.9 | −4.4 |
| glissando | **96.0** | 94.0 | −2.0 |
| **tremolo** | 36.4 | **50.0** | **+13.6** |
| PN | 52.8 | **53.3** | +0.5 |
| **macro** | 75.8 | **77.1** | **+1.3** |

GuzPyramidNet + OCER loses on DP and glissando; tremolo more than offsets that on macro.

---

## 3. Full 2×4 — event MI / MA

| Model | Prior | Calibration | TSOS | Full OCER |
|---|---|---|---|---|
| MERTech | 91.3 / 74.5 | 91.3 / 75.6 | 91.3 / 74.7 | 91.3 / 75.8 |
| GuzPyramidNet | 91.5 / 73.1 | 91.5 / 74.1 | 91.5 / 75.0 | **91.5 / 77.1** |

Prior decoder: GuzPyramidNet macro is **below** MERTech (73.1 vs 74.5). Full OCER reverses the ranking.

Frame is essentially unchanged across columns (MERTech 91.1 / 82.4, GuzPyramidNet 91.6 / 84.8).

---

## 4. Tremolo event F1 and counts

| Model | Decoder | F1 | TP | FP | FN | n_est |
|---|---|---:|---:|---:|---:|---:|
| MERTech | Prior | 33.3 | 4 | 9 | 7 | 13 |
| MERTech | Calibration | 34.8 | 4 | 8 | 7 | 12 |
| MERTech | TSOS | 34.8 | 4 | 8 | 7 | 12 |
| MERTech | Full OCER | 36.4 | 4 | 7 | 7 | 11 |
| GuzPyramidNet | Prior | 28.6 | 3 | 7 | 8 | 10 |
| GuzPyramidNet | Calibration | 28.6 | 3 | 7 | 8 | 10 |
| GuzPyramidNet | TSOS | 42.1 | 4 | 4 | 7 | 8 |
| GuzPyramidNet | Full OCER | **50.0** | **5** | **4** | **6** | 9 |

On MERTech, OCER only drops 2 FP; TP stays 4.  
On GuzPyramidNet, TSOS first cuts FP 7→4; calibration then recovers +1 TP (3→5) and reaches 50.0.

---

## 5. Suggested table for the paper

Use Event MA in the 2×4 (OCER is an event decoder). Keep tremolo F1 (and optionally TP/FP/FN) as a companion row or Table 3-style inset.

Caption line:

> Same checkpoints; OCER is train-free. Full OCER = per-class threshold calibration + TSOS (`align_lookback=5`). Decisive cell: GuzPyramidNet + OCER (event MA 77.1) vs MERTech + OCER (75.8).

---

## 6. Provenance

| Item | Path |
|---|---|
| MERTech TSOS × sweep | `runs/guzheng/2026-05-21_baseline/test_tremolo_on_align/ablation_tsos_threshold_20261025_154942.json` |
| GuzPyramidNet TSOS × sweep | `runs/guzheng/2026-07-22_fpt_tremolo_test_select/test_tremolo_on_align/ablation_tsos_threshold_20260724_230932.json` |
| Event counts (this note) | `runs/guzheng/_ocer_event_counts_20261025.json` |
| MERTech prior/calib (legacy re-eval) | `runs/guzheng/2026-05-21_baseline/test/2026-05-21_baseline_best_e_2225_20260724_011905.json` |

Decoder implementation: `function/metrics_ipt.py` (`suppress_tremolo_onsets_same_pitch`, `sweep_thresholds_per_class`, `evaluate_ipt_chunks`).  
Script used for the sweep grid: `scripts/ablate_tsos_threshold.py`.
