# Codex paper guide — MERTech experiments (Guzheng + EG_Solo)

Generated: 2026-07-23T16:20:29.381952+00:00

## How to use

1. This file (overview + claim rules)
2. **Guzheng:** `guzheng/` (or legacy top-level `tables.md` / `ablations.md` / `highlights.json`)
3. **EG_Solo:** `eg_solo/PAPER_GUIDE.md` → `eg_solo/tables.md` → `eg_solo/highlights.json`
4. Full dump: `experiments.json` / `metrics_all.csv`

Zip: `docs/aaai/codex_pack.zip`

---

## Dataset A — Guzheng_Tech99 (main)

### Protocols
| Name | Train | Select | Report | Paper use |
|------|-------|--------|--------|-----------|
| **fair** | train | validation | held-out test | Main tables |
| **fair_modified_selection** | train | modified | test | Selection ablation only |
| **score_chase** | train+val | test | same test | Appendix only |

### Canonical picks
- **Baseline:** `2026-05-21_baseline` / `best_e_2225` (NOT `2026-07-05_baseline`)
- **Best fair FPT:** `2026-07-16_fpt_hparam_L2_N2_H8` / `best_e_1700`
- **TSOS claim:** same ckpt tremolo event 27.3% → 31.6% (`test_tremolo_off` / `on`)

### Claim rules (Guzheng)
- Main tables: fair + include_in_main_table only
- Do not over-claim PN Head
- TSOS is eval-only; cite same-ckpt ablation
- Score-chase must be labeled oracle

See `tables.md`, `ablations.md`, `highlights.json`, `guzheng/`.

---

## Dataset B — EG_Solo (secondary / relative)

### Protocol (`eg_test_select`)
Train 59 non-test tracks; **select and report on the same 13-track test** (87 chunks). No held-out val. Metric: `ipt`.

### Canonical picks
- **Baseline:** `2026-07-20_eg_solo_baseline_02` / `best_e_5045` — Note 17.7, IPT-fr 49.0
- **FPT:** `2026-07-21_eg_solo_fpt` / `best_e_1380` — Note 15.3, IPT-fr 44.9
- **Discard:** `2026-07-20_eg_solo_baseline` (`best_e_0`)

### Claim rules (EG_Solo)
- Relative FPT vs baseline only; **do not** claim absolute SOTA
- **Do not** mix EG numbers into Guzheng main tables
- Current evidence: FPT **does not beat** baseline on EG under this protocol

See `eg_solo/` for full tables and per-class breakdowns.

---

## Suggested cross-dataset narrative

1. Guzheng: strong baseline; FPT competitive; TSOS helps tremolo event; PN Head inconclusive.
2. EG_Solo: harder / different label space (9 techs); same backbone; under test-select protocol FPT does not improve over baseline → FPT gains are **dataset-dependent**, not universal.
