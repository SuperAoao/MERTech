# Test lookback ablation (L ∈ {0,1,3,5,7,10})

Decode-only. Split = **test**.  
TSOS on, `pitch_th=0.5`, onset/frame th=0.5 (same protocol as val ablation; **not** Full OCER threshold sweep).

Script: `scripts/ablate_tsos_lookback_val.py --split test`.  
Per-run JSON/MD under each run’s `test_tsos_lookback_ablation/`.

---

## 1. Tremolo event F1 (%)

| Model | seed | off | L=0 | L=1 | L=3 | L=5 | L=7 | L=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GuzPyramidNet | 42 | 28.6 | 33.3 | **42.1** | **42.1** | **42.1** | **42.1** | **42.1** |
| GuzPyramidNet | 2026 | 36.4 | 38.1 | **45.5** | **45.5** | **45.5** | **45.5** | **45.5** |
| GuzPyramidNet | 2027 | 38.5 | **45.5** | **45.5** | **45.5** | **45.5** | **45.5** | **45.5** |
| MERTech | 42 | 33.3 | **34.8** | **34.8** | **34.8** | **34.8** | **34.8** | **34.8** |
| MERTech | 2026 | 45.5 | **52.6** | **52.6** | **52.6** | **52.6** | **52.6** | **52.6** |
| MERTech | 2027 | 45.5 | 45.5 | **58.3** | 50.0 | 50.0 | 50.0 | 50.0 |

Mean ± sample std (ddof=1) over 3 seeds:

| Model | L=0 | L=1 | L=3 | L=5 | L=7 | L=10 |
|---|---:|---:|---:|---:|---:|---:|
| GuzPyramidNet | 39.0 ± 6.1 | **44.3 ± 1.9** | **44.3 ± 1.9** | **44.3 ± 1.9** | **44.3 ± 1.9** | **44.3 ± 1.9** |
| MERTech | 44.3 ± 9.0 | **48.6 ± 12.3** | 45.8 ± 9.6 | 45.8 ± 9.6 | 45.8 ± 9.6 | 45.8 ± 9.6 |

---

## 2. Event MA (%)

| Model | seed | off | L=0 | L=1 | L=3 | L=5 | L=7 | L=10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GuzPyramidNet | 42 | 73.1 | 73.8 | **75.0** | **75.0** | **75.0** | **75.0** | **75.0** |
| GuzPyramidNet | 2026 | 75.6 | 75.9 | **76.9** | **76.9** | **76.9** | **76.9** | **76.9** |
| GuzPyramidNet | 2027 | 76.1 | **77.1** | **77.1** | **77.1** | **77.1** | **77.1** | **77.1** |
| MERTech | 42 | 74.5 | **74.7** | **74.7** | **74.7** | **74.7** | **74.7** | **74.7** |
| MERTech | 2026 | 74.2 | **75.2** | **75.2** | **75.2** | **75.2** | **75.2** | **75.2** |
| MERTech | 2027 | 77.0 | 77.0 | **78.9** | 77.7 | 77.7 | 77.7 | 77.7 |

---

## 3. Readout

- **Guz:** gains appear at **L≥1**; L=1/3/5/7/10 are identical on every seed. L=0 is strictly worse on seeds 42 and 2026 (missing the `peak_before` recovery). Paper L=5 sits on the plateau.
- **MERTech:** seeds 42/2026 flat for all L≥0. Seed **2027 peaks at L=1** (58.3) and drops to 50.0 for L≥3 — so mean ranks **L=1 > L=5**.
- L=7/10 do **not** hurt further vs L=5 on this test grid (unlike MERTech-2027 val).

Cross-check Guz-42 / MERTech-42 against older `test_tremolo_on_align` ablations: same tremolo@0.5 numbers.

---

## Provenance

- Guz 42: `runs/guzheng/2026-07-22_fpt_tremolo_test_select/test_tsos_lookback_ablation/`
- Guz 2026/2027: `runs/guzheng/2026-10-25_fpt_tremolo_test_select_seed{2026,2027}/test_tsos_lookback_ablation/`
- MERTech 42: `runs/guzheng/2026-05-21_baseline/test_tsos_lookback_ablation/`
- MERTech 2026/2027: `runs/guzheng/2026-10-25_baseline_seed{2026,2027}/test_tsos_lookback_ablation/`
