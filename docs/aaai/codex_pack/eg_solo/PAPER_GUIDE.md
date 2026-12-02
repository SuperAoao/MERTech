# Codex guide — EG_Solo

Generated: 2026-07-23T16:20:29.381952+00:00

## Role in the paper

EG_Solo is a **secondary / transfer dataset** (erhu technique transcription). Use it for **relative FPT vs baseline**, not for absolute SOTA claims and not mixed into Guzheng main tables.

## Protocol (`eg_test_select`)

- Split: `data/splits/eg_solo/eg_solo_train_test_13.json`
- Train: 59 labeled tracks (validation folded into train)
- Test: 13 tracks → 87 chunks
- **No held-out validation**; checkpoint metric = IPT frame F1 on **test**
- Select metric: `ipt`

## Canonical runs

| Role | Run | Ckpt | Note | IPT-fr MI |
|------|-----|------|------|-----------|
| Baseline | `2026-07-20_eg_solo_baseline_02` | best_e_5045 | 17.7 | 49.0 |
| FPT L3/N1/H8 | `2026-07-21_eg_solo_fpt` | best_e_1380 | 15.3 | 44.9 |

**Relative:** FPT − Baseline note ≈ -2.4 pp; IPT-fr ≈ -4.2 pp.

## Claim rules

- Only compare EG baseline_02 vs EG FPT under the SAME eg_test_select protocol.
- Do NOT mix EG absolute numbers with Guzheng main tables.
- Do NOT claim EG absolute SOTA; scores are modest (note ~15–18%, frame MI ~45–49%).
- Discard 2026-07-20_eg_solo_baseline (best_e_0 aborted).
- Rare techs 4/6/8 mostly/entirely in train; test focuses on common techs — note when discussing per-class zeros.
- Relative finding from current runs: FPT did NOT beat no-FPT baseline on EG under this protocol (frame/note lower).

## Files

- `tables.md`, `highlights.json`, `experiments.json`, `metrics.csv`
- Raw: `runs/eg_solo/*/test/`


## Aligned baseline vs FPT (important)

Naive `best_e_5045` vs `best_e_1380` is **unfair** (patience 1000 / ~5k epochs vs patience 300 / ~1.7k).

See `ALIGNED_COMPARISON.md` / `aligned_comparison.json`:
- Matched patience=300: FPT IPT-fr **45.54%** vs Base **45.39%** (+0.15 pp)
- Same-epoch curve: FPT ahead on IPT-fr for **84%** of overlapping epochs
- Do **not** claim note-F1 win from this pair
