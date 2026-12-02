# Seed 42 Prior — per-class event F1 and TP/FP/FN

All seeds F1 (no counts): `docs/aaai/prior_event_f1_all_seeds.md`.

Decoder: **Prior** (threshold 0.5, no TSOS). Test split, `n_chunks = 188`.  
MERTech `best_e_2225` vs GuzPyramidNet `best_e_1050`.

Event MA: **74.5** vs **73.1**.

| Class | n_ref | MERTech F1 | MERTech TP/FP/FN | Guz F1 | Guz TP/FP/FN | Δ F1 |
|---|---:|---:|---|---:|---|---:|
| vibrato | 222 | 80.0 | 180 / 48 / 42 | 81.2 | 182 / 44 / 40 | +1.2 |
| plucks | 1057 | 95.3 | 1006 / 49 / 51 | 95.8 | 1004 / 36 / 53 | +0.5 |
| UP | 70 | 88.7 | 59 / 4 / 11 | 88.2 | 56 / 1 / 14 | −0.5 |
| DP | 15 | 77.4 | 12 / 4 / 3 | 74.1 | 10 / 2 / 5 | −3.3 |
| glissando | 99 | 96.0 | 96 / 5 / 3 | 93.0 | 93 / 8 / 6 | −3.0 |
| tremolo | 11 | 33.3 | 4 / 9 / 7 | 28.6 | 3 / 7 / 8 | −4.7 |
| PN | 32 | 51.0 | 13 / 6 / 19 | 50.8 | 15 / 12 / 17 | −0.2 |
| **macro** | | **74.5** | | **73.1** | | **−1.4** |

Matching: 50 ms onset, offsets ignored. F1 = 2 TP / (2 TP + FP + FN).

The −1.4 macro is tremolo (−1 TP / −2 FP / +1 FN), DP (−2 TP / −2 FP / +2 FN), glissando (−3 TP / +3 FP / +3 FN).

## Provenance

`scripts/count_prior_per_class.py` → `runs/guzheng/_seed42_prior_per_class.json`.
