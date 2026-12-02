# Paper-ready metric tables (default thresholds)

> Auto-generated from `experiments.json`. Values are **percent** (×100), 1 decimal.

## Table A — Fair main comparison (held-out test)

TSOS column = **reported in that test JSON** (not config). Hparam-sweep primary tests are mostly TSOS=N.

| Method | Ckpt | FPT | PN Head | TSOS | Note | IPT-fr | PN-ev | Trem-ev | Onset-pk |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline (no FPT) | best_e_2225 | no | N | N | 91.3 | 91.1 | 51.0 | 33.3 | 98.7 |
| FPT + PN Head | best_e_1605 | L3/N1/H8 | Y | ? | 91.0 | 91.1 | 50.0 | 28.6 | 98.7 |
| FPT + onset bypass (no PN Head) | best_e_1355 | L3/N1/H8+OB | N | Y | 90.8 | 91.3 | 49.0 | 52.6 | 98.5 |
| FPT + PN Head + raw bypass + TSOS | best_e_1275 | L3/N1/H8 | Y | Y | 89.9 | 90.4 | 40.7 | 21.1 | 98.8 |
| FPT L2/N1/H4 + PN Head | best_e_705 | L2/N1/H4 | Y | Y | 91.0 | 90.6 | 36.0 | 38.1 | 98.7 |
| FPT L2/N1/H8 + PN Head | best_e_285 | L2/N1/H8 | Y | Y | 90.4 | 91.1 | 31.1 | 36.4 | 98.8 |
| FPT L2/N2/H4 + PN Head | best_e_1145 | L2/N2/H4 | Y | Y | 90.6 | 91.2 | 37.5 | 42.1 | 98.6 |
| FPT L2/N2/H8 + PN Head (best fair FPT) | best_e_1700 | L2/N2/H8 | Y | N | 91.2 | 90.8 | 48.4 | 27.3 | 98.9 |
| FPT L3/N1/H4 + PN Head | best_e_1305 | L3/N1/H4 | Y | Y | 91.2 | 90.6 | 27.3 | 38.1 | 98.8 |
| FPT L3/N1/H8 + PN Head | best_e_215 | L3/N1/H8 | Y | Y | 90.5 | 91.0 | 28.0 | 45.5 | 98.8 |

**Canonical baseline:** `2026-05-21_baseline` / `best_e_2225`.
**Best fair FPT (this table, TSOS off):** L2/N2/H8.
**For TSOS gains:** see `ablations.md` (27.3% → 31.6% tremolo event, same ckpt).

## Table B — Full inventory

| run_id | protocol | role | Note | PN-ev | Trem-ev | TSOS | source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-05-21_baseline | fair | canonical_baseline | 91.3 | 51.0 | 33.3 | N | heldout_test_json |
| 2026-06-22_fpt_pn_frame | fair | ablation_weak_pn_control | 90.2 | 19.5 | 8.0 | ? | heldout_test_json |
| 2026-06-25_fpt_pn_head | fair | ablation_pn_head | 91.0 | 50.0 | 28.6 | ? | heldout_test_json |
| 2026-06-28_fpt_onset_bypass | fair | ablation_onset_bypass | 90.8 | 49.0 | 52.6 | Y | heldout_test_json |
| 2026-07-04_fpt_pn_head_raw_bypass_tremolo | fair | ablation_combo | 89.4 | 25.5 | 50.0 | Y | heldout_test_json |
| 2026-07-05_baseline | fair_modified_selection | non_canonical_baseline | 91.5 | 53.8 | 41.7 | N | heldout_test_json |
| 2026-07-07_fpt_pn_head_raw_bypass_tremolo | fair | incomplete | — | — | — | — | none |
| 2026-07-08_fpt_pn_head_raw_bypass_tremolo | fair | incomplete | — | — | — | — | none |
| 2026-07-08_fpt_pn_head_raw_bypass_tremolo_02 | fair | incomplete | — | — | — | — | none |
| 2026-07-08_fpt_pn_head_raw_bypass_tremolo_03 | fair | incomplete | — | — | — | — | none |
| 2026-07-08_fpt_pn_head_raw_bypass_tremolo_04 | fair | ablation_combo | 89.9 | 40.7 | 21.1 | Y | heldout_test_json |
| 2026-07-13_fpt_hparam_L2_N1_H4 | fair | hparam_sweep | 91.0 | 36.0 | 38.1 | Y | heldout_test_json |
| 2026-07-14_fpt_hparam_L2_N1_H8 | fair | hparam_sweep | 90.4 | 31.1 | 36.4 | Y | heldout_test_json |
| 2026-07-15_fpt_hparam_L2_N2_H4 | fair | hparam_sweep | 90.6 | 37.5 | 42.1 | Y | heldout_test_json |
| 2026-07-16_fpt_hparam_L2_N2_H8 | fair | best_fair_fpt | 91.2 | 48.4 | 27.3 | N | heldout_test_json |
| 2026-07-18_fpt_hparam_L3_N1_H4 | fair | hparam_sweep | 91.2 | 27.3 | 38.1 | Y | heldout_test_json |
| 2026-07-20_fpt_hparam_L3_N1_H8 | fair | hparam_sweep | 90.5 | 28.0 | 45.5 | Y | heldout_test_json |
| 2026-07-22_fpt_tremolo_test_select | score_chase | score_chase_oracle | 91.5 | 50.8 | 33.3 | Y | selection_split_jsonl |
