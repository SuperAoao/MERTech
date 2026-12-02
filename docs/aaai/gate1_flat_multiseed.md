# Gate1 and Flat L1/N3 extra seeds

Generated `2026-11-03T10:00:26`.

Gate1 = fixed residual `x + fused` (score-chase). FlatL1N3 = capacity-matched single-scale Transformer (fair). Seed 42 reused from existing runs; 2026/2027 are new.
New runs use `validation_interval: 20`. Seed 42 used interval 5.

| Model | seed | Frame MA | Prior evt MA | OCER evt MA | Prior tremolo | OCER tremolo |
|---|---:|---:|---:|---:|---:|---:|
| Gate1 | 42 | 85.6 | 74.2 | 78.6 | 27.3 | 43.5 |
| Gate1 | 2026 | 85.5 | 73.6 | 79.5 | 20.0 | 50.0 |
| Gate1 | 2027 | 83.6 | 66.2 | 69.4 | 17.4 | 27.3 |
| FlatL1N3 | 42 | 81.3 | 69.7 | 72.4 | 23.1 | 32.0 |
| FlatL1N3 | 2026 | 83.2 | 75.4 | 78.2 | 34.8 | 52.2 |
| FlatL1N3 | 2027 | 83.7 | 75.1 | 75.8 | 33.3 | 34.8 |

## Provenance

- Gate1 42: `/home/azha0131/CodeRepo/MERTech/runs/guzheng/2026-07-25_fpt_tremolo_test_select_gate1/ocer_decoders/summary.json`
- Gate1 2026: `/home/azha0131/CodeRepo/MERTech/runs/guzheng/2026-10-29_gate1_seed2026/ocer_decoders/summary.json`
- Gate1 2027: `/home/azha0131/CodeRepo/MERTech/runs/guzheng/2026-10-29_gate1_seed2027/ocer_decoders/summary.json`
- FlatL1N3 42: `/home/azha0131/CodeRepo/MERTech/runs/guzheng/2026-10-19_fpt_flat_L1_N3_H8/ocer_decoders/summary.json`
- FlatL1N3 2026: `/home/azha0131/CodeRepo/MERTech/runs/guzheng/2026-10-29_flat_L1_N3_H8_seed2026/ocer_decoders/summary.json`
- FlatL1N3 2027: `/home/azha0131/CodeRepo/MERTech/runs/guzheng/2026-10-29_flat_L1_N3_H8_seed2027/ocer_decoders/summary.json`