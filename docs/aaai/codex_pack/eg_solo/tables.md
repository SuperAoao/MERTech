# EG_Solo tables (test-select protocol)

> Protocol: train on 59 non-test tracks; **select and report on the same 13-track test** (87 chunks). Not Guzheng-fair.

## Table E1 — Main EG comparison

| Method | Ckpt | FPT | Note | IPT-fr MI | IPT-fr MA | IPT-ev MI | Onset-pk |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EG_Solo Baseline (no FPT) | best_e_5045 | no | 17.7 | 49.0 | 17.6 | 17.3 | 38.1 |
| EG_Solo + FPT (L3/N1/H8) | best_e_1380 | L3/N1/H8 | 15.3 | 44.9 | 15.9 | 15.1 | 35.9 |

### Relative (FPT − Baseline)

| Δ Note | Δ IPT-fr MI | Δ IPT-ev MI | Δ Onset-pk |
| --- | --- | --- | --- |
| -2.4 | -4.2 | -2.2 | -2.2 |

## Table E2 — Per-class event F1 (default thresholds)

| Method | tech_0 | tech_1 | tech_2 | tech_3 | tech_4 | tech_5 | tech_6 | tech_7 | tech_8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EG_Solo Baseline (no FPT) | 22.9 | 1.4 | 0.0 | 0.0 | 0.0 | 11.2 | 0.0 | 0.0 | 0.0 |
| EG_Solo + FPT (L3/N1/H8) | 21.5 | 0.0 | 1.9 | 0.0 | 0.0 | 1.6 | 0.0 | 0.0 | 0.0 |

## Table E3 — Per-class frame F1

| Method | tech_0 | tech_1 | tech_2 | tech_3 | tech_4 | tech_5 | tech_6 | tech_7 | tech_8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EG_Solo Baseline (no FPT) | 60.7 | 5.0 | 33.5 | 52.6 | 0.0 | 6.8 | 0.0 | 0.0 | 0.0 |
| EG_Solo + FPT (L3/N1/H8) | 56.4 | 4.5 | 29.6 | 48.5 | 0.0 | 4.3 | 0.0 | 0.0 | 0.0 |

## Inventory

| run_id | role | ckpt | Note | IPT-fr | source |
| --- | --- | --- | --- | --- | --- |
| 2026-07-20_eg_solo_baseline | incomplete | best_e_0 | 0.0 | 36.0 | selection_jsonl |
| 2026-07-20_eg_solo_baseline_02 | eg_baseline | best_e_5045 | 17.7 | 49.0 | test_json |
| 2026-07-21_eg_solo_fpt | eg_fpt | best_e_1380 | 15.3 | 44.9 | test_json |
