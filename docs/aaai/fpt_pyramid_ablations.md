# FPT (Temporal Pyramid Transformer) Ablation Summary — Guzheng_Tech99

Values are percent, 1 decimal, read from each run's held-out test JSON
(`ipt_default` = default thresholds 0.5/0.5; "swept" = per-class threshold sweep).
L = pyramid levels, N = Transformer layers per level, H = attention heads.

## 1. Pyramid size grid (L × N × H)

Fair protocol: train on `train`, select on `validation`, evaluate on `test`.
All FPT rows use PN head = on, learnable residual gate.

| Config | Ckpt | Frame MI / MA | Event MI / MA | Note F1 | Tremolo ev | PN ev | Onset pk | TSOS in test |
|---|---|---|---|---|---|---|---|---|
| Baseline (no FPT, no PN head) | best_e_2225 | 91.1 / 82.4 | 91.3 / 74.5 | 91.3 | 33.3 | 51.0 | 98.7 | off |
| L2 / N1 / H4 | best_e_705 | 90.6 / 82.8 | 91.0 / 70.8 | 91.0 | 38.1 | 36.0 | 98.7 | on |
| L2 / N1 / H8 | best_e_285 | 91.1 / 83.4 | 90.4 / 70.6 | 90.4 | 36.4 | 31.1 | 98.8 | on |
| L2 / N2 / H4 | best_e_1145 | 91.2 / 83.8 | 90.6 / 73.2 | 90.6 | 42.1 | 37.5 | 98.6 | on |
| L2 / N2 / H8 | best_e_1700 | 90.8 / 84.4 | 91.3 / 74.8 | 91.2 | 31.6 | 48.4 | 98.9 | on |
| L3 / N1 / H4 | best_e_1305 | 90.6 / 81.9 | 91.2 / 72.3 | 91.2 | 38.1 | 27.3 | 98.8 | on |
| L3 / N1 / H8 (`fpt_pn_head` run) | best_e_1605 | 91.1 / 84.0 | 91.0 / 69.8 | 91.0 | 28.6 | 50.0 | 98.7 | n/a (older report) |

Swept-threshold event MA-F1 (per-class best thresholds, same runs):
baseline 75.6; L2N1H4 73.7; L2N1H8 71.6; L2N2H4 75.0; **L2N2H8 75.2**; L3N1H4 72.8; L3N1H8 71.9.

**Missing cells of the planned grid**: L2/L3/L4 × N2 × H8 beyond the above (L4 configs
exist in `configs/fpt_hparam_search/` but were not run; `2026-07-20_fpt_hparam_L3_N1_H8`
is cited in `codex_pack/tables.md` but its run directory is no longer on disk).

## 2. Residual gate: learnable tanh vs fixed 1.0

Score-chase protocol (train on train+validation, checkpoint selected on TEST) —
**not comparable to the fair table above**, only to each other. Both L3/N1/H8, no PN head.

| Gate | Run / ckpt | Frame MI / MA | Event MI / MA | Note F1 | Tremolo ev | PN ev | Event MA (swept) |
|---|---|---|---|---|---|---|---|
| Learnable (tanh, init 0) | `2026-07-22_fpt_tremolo_test_select` / best_e_1050 | 91.6 / 84.8 | 91.5 / 73.8 | 91.5 | 33.3 | 50.8 | 74.8 |
| Fixed = 1.0 (`x + fused`) | `2026-07-25_fpt_tremolo_test_select_gate1` / best_e_4310 | 91.4 / 85.6 | 91.3 / 74.2 | 91.3 | 27.3 | 64.6 | 77.3 |

Note the fixed-gate run trained much longer (epoch 4310 vs 1050) and its test report
had TSOS off (learnable-gate report had TSOS on), which depresses its tremolo event F1.

## 3. TSOS on/off, same checkpoint (L2/N2/H8, best_e_1700)

Decoding-only change; frame metrics identical by construction.

| Setting | Tremolo frame | Tremolo event | Event MA | Note F1 | PN ev |
|---|---|---|---|---|---|
| TSOS off | 92.7 | 27.3 | 74.2 | 91.2 | 48.4 |
| TSOS on | 92.7 | **31.6** (+4.3) | 74.8 | 91.2 | 48.4 |

## Findings

1. **No pyramid configuration clearly beats the no-FPT baseline on the fair protocol.**
   Baseline event MA-F1 74.5 / note 91.3; the best FPT cell (L2/N2/H8) reaches 74.8 / 91.2
   — within noise. Overall frame/event MI-F1 stays in a narrow 90.4–91.3 band for all cells.
2. **L2/N2/H8 is the best pyramid cell**; it is the only one that keeps PN event F1 near
   baseline (48.4 vs 51.0). Smaller/shallower cells (L2N1, L3N1H4) lose 14–24 pp on PN
   event F1, which dominates the macro drop.
3. **Frame MA-F1 slightly favors FPT** (84.4 for L2N2H8 vs 82.4 baseline, +2.0), i.e. the
   pyramid helps frame-level minority classes but the gain does not survive event decoding.
4. **Tremolo event F1 across the grid is mostly TSOS/decoding noise, not architecture
   signal**: same-checkpoint TSOS toggling moves it 27.3 → 31.6, comparable to the entire
   spread across pyramid cells (28.6–42.1). Compare tremolo only at fixed TSOS setting.
5. **Residual gate**: with matched architecture (L3/N1/H8, score-chase), fixed gate 1.0
   trades tremolo (−6.0 ev, TSOS-off report) for PN (+13.8 ev) and the best swept event
   MA-F1 seen anywhere (77.3). Confounded by different training length and TSOS setting;
   treat as suggestive, not conclusive.

## Provenance

- Grid runs: `runs/guzheng/2026-07-{13,14,15,16,18}_fpt_hparam_L*_N*_H*/test/*.json`
  (checkpoints selected by combined metric on validation).
- L3/N1/H8: `runs/guzheng/2026-06-25_fpt_pn_head/test/2026-06-25_fpt_pn_head_best_e_1605_20260628_153834.json`.
- Baseline: `runs/guzheng/2026-05-21_baseline/test/2026-05-21_baseline_best_e_2225_20260724_011905.json` (canonical).
- Gate ablation: `runs/guzheng/2026-07-22_fpt_tremolo_test_select/test/…_best_e_1050_20260724_022142.json`
  vs `runs/guzheng/2026-07-25_fpt_tremolo_test_select_gate1/test/…_best_e_4310_20260728_142720.json`.
- TSOS same-ckpt: `runs/guzheng/2026-07-16_fpt_hparam_L2_N2_H8/test_tremolo_{off,on}/*.json`.
- FPT architecture definition: `function/model.py` (`TemporalPyramidTransformer`); grid
  configs under `configs/fpt_hparam_search/`.
