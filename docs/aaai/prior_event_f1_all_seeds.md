# Prior decoder — per-class event F1, all seeds

Decoder: **Prior** (threshold 0.5, no TSOS). Percent, 1 decimal.  
Seeds `42 / 2026 / 2027`. Mean ± sample std (`ddof=1`, n=3).

Seed 42 TP/FP/FN: `docs/aaai/seed42_prior_per_class.md`.

## Per seed

| Model | seed | vibrato | plucks | UP | DP | glissando | tremolo | PN | **MA** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MERTech | 42 | 80.0 | 95.3 | 88.7 | 77.4 | 96.0 | 33.3 | 51.0 | **74.5** |
| MERTech | 2026 | 81.3 | 95.1 | 85.7 | 69.2 | 97.0 | 45.5 | 45.6 | **74.2** |
| MERTech | 2027 | 81.5 | 95.1 | 85.5 | 77.4 | 92.9 | 45.5 | 61.3 | **77.0** |
| GuzPyramidNet | 42 | 81.2 | 95.8 | 88.2 | 74.1 | 93.0 | 28.6 | 50.8 | **73.1** |
| GuzPyramidNet | 2026 | 81.0 | 95.0 | 84.8 | 76.9 | 93.9 | 36.4 | 61.3 | **75.6** |
| GuzPyramidNet | 2027 | 81.4 | 95.6 | 85.5 | 82.8 | 92.5 | 38.5 | 56.7 | **76.1** |

## Mean ± std

| Model | vibrato | plucks | UP | DP | glissando | tremolo | PN | **MA** |
|---|---|---|---|---|---|---|---|---|
| MERTech | 81.0 ± 0.8 | 95.2 ± 0.1 | 86.6 ± 1.8 | 74.7 ± 4.7 | 95.3 ± 2.1 | 41.4 ± 7.0 | 52.6 ± 8.0 | **75.3 ± 1.5** |
| GuzPyramidNet | 81.2 ± 0.2 | 95.4 ± 0.4 | 86.2 ± 1.8 | 77.9 ± 4.4 | 93.1 ± 0.7 | 34.5 ± 5.2 | 56.3 ± 5.2 | **74.9 ± 1.6** |
| Δ | +0.2 | +0.2 | −0.4 | +3.2 | −2.2 | −6.9 | +3.7 | **−0.3** |

## Δ per seed (Guz − MERTech)

| seed | vibrato | plucks | UP | DP | glissando | tremolo | PN | **MA** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | +1.2 | +0.5 | −0.5 | −3.3 | −3.0 | −4.7 | −0.2 | **−1.4** |
| 2026 | −0.3 | −0.1 | −0.9 | +7.7 | −3.1 | −9.1 | +15.7 | **+1.4** |
| 2027 | −0.1 | +0.5 | −0.0 | +5.4 | −0.4 | −7.0 | −4.6 | **−0.9** |

## Provenance

`runs/guzheng/_seed_ocer_summary.json` decoder `prior`. Same numbers as `docs/aaai/seed_ocer_multiseed.md` §5 Prior.
