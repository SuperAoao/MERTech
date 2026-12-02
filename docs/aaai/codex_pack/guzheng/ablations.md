# Ablations (same-ckpt where available)

## TSOS on vs off — `2026-07-16_fpt_hparam_L2_N2_H8` / `best_e_1700`

**This is the claimable TSOS result.** Frame unchanged; tremolo event +4.3 pp.

| Setting | Trem frame | Trem event | Note | PN event | source |
| --- | --- | --- | --- | --- | --- |
| tsos_off | 92.7 | 27.3 | 91.2 | 48.4 | runs/guzheng/2026-07-16_fpt_hparam_L2_N2_H8/test_tremolo_off/2026-07-16_fpt_hparam_L2_N2_H8_best_e_1700_20260724_001232.json |
| tsos_on | 92.7 | 31.6 | 91.2 | 48.4 | runs/guzheng/2026-07-16_fpt_hparam_L2_N2_H8/test_tremolo_on/2026-07-16_fpt_hparam_L2_N2_H8_best_e_1700_20260724_001023.json |

## PN Head fusion α — `2026-06-25_fpt_pn_head` / `best_e_1605`

| Setting | PN frame | PN event | Note | source |
| --- | --- | --- | --- | --- |
| default_fusion | 49.6 | 50.0 | 91.0 | runs/guzheng/2026-06-25_fpt_pn_head/test/latest.json |
| pn_head_only_alpha1 | 49.9 | 51.7 | 91.0 | runs/guzheng/2026-06-25_fpt_pn_head/test_pn_head_only/eval_pn_head_only_best_e_1605_20260704_204120.json |
| pn_ipt_only_alpha0 | 25.4 | 0.0 | 90.7 | runs/guzheng/2026-06-25_fpt_pn_head/test_pn_ipt_only/eval_pn_ipt_only_best_e_1605_20260704_204259.json |

## Baseline variants (selection)

| run | ckpt | Note | PN-ev | Trem-ev | use? |
| --- | --- | --- | --- | --- | --- |
| 2026-05-21_baseline | best_e_2225 | 91.3 | 51.0 | 33.3 | YES canonical |
| 2026-07-05_baseline | best_e_1665 | 91.5 | 53.8 | 41.7 | NO (modified selection) |

## Score-chase (NOT fair) — `2026-07-22_fpt_tremolo_test_select`

Matched log epoch ≈ `1051` (ckpt `best_e_1050`). Note=91.5, PN-ev=50.8, Trem-ev=33.3.

Do not merge into fair main table.

