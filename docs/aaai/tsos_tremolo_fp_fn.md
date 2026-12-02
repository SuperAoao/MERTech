# Test-set tremolo events and how TSOS moves FP / FN

Guzheng Tech99 **test**. `n_ref = 11` everywhere. Counts are TP / FP / FN.  
Paper TSOS = same-pitch suppression + `align_lookback=5`. Align=0 is suppression only.

**Claim:** There are **11** tremolo GT events. Same-pitch suppression **cuts FP**. FN is unchanged unless lookback recovers a peak that sat just before the tremolo span. Eleven events means one count moves F1 by ~5 pp.

| GuzPyramidNet | TSOS 关闭 FP/FN | TSOS 开启 FP/FN |
|---|---|---|
| seed 42 | 7 / 8 | 4 / 7 |
| seed 2026 | 7 / 7 | 6 / 6 |
| seed 2027 | 10 / 6 | 6 / 6 |

Off = Prior (threshold 0.5, no TSOS). On = paper TSOS (`align_lookback=5`). `n_ref = 11`.

---

## 1. How many tremolo events

| | Count |
|---|---:|
| CSV `yaozhi` rows (test) | **11** |
| After 5 s chunk decoding (`extract_notes`) | **11** |
| Tracks that contain them | 1 (`58`) |
| Chunks with ≥1 decoded GT event | 8 (global 57–59, 61–65) |

All 11 annotations are on track `58`. A tail that crosses a chunk boundary without a new onset label is **not** a second decoded event. Chunk 66 has tremolo frames but `n_ref = 0`.

Matching: 50 ms onset, offsets ignored. One missed match ≈ 5 pp tremolo F1 ≈ 0.7 pp of 7-class event MA.

---

## 2. Seed 42, same checkpoint (clearest ablation)

### GuzPyramidNet `best_e_1050`

| Decoder | TP | FP | FN | n_est | F1 |
|---|---:|---:|---:|---:|---:|
| Prior (no TSOS) | 3 | **7** | **8** | 10 | 28.6 |
| TSOS, align=0 | 3 | **4** | 8 | 7 | 33.3 |
| TSOS, align=5 | **4** | **4** | **7** | 8 | 42.1 |
| Full OCER | 5 | 4 | 6 | 9 | 50.0 |

- Align=0: **FP 7→4**, TP/FN unchanged. Recall stays 3/11.
- Align=5: **+1 TP, −1 FN** (peak 2–5 frames before the region).
- Full OCER then +1 TP / −1 FN more via per-class thresholds; FP stays 4.

Peaks in tremolo-active chunks: **76**. Same-pitch rule suppresses **3**. `hurt: []` (no chunk gained FN from suppression).

Residual FN after align=0 (tol 50 ms): onset 67–80 ms late ×3 (chunks 58/59/65); no peak inside GT span ×2 (57/64); low frame coverage ×2 (57 early / 63); peak outside predicted tremolo ×1 (61).

### MERTech `best_e_2225`

| Decoder | TP | FP | FN | n_est | F1 |
|---|---:|---:|---:|---:|---:|
| Prior | 4 | 9 | 7 | 13 | 33.3 |
| TSOS, align=5 | 4 | **8** | 7 | 12 | 34.8 |
| Full OCER | 4 | 7 | 7 | 11 | 36.4 |

Only **−1 FP**. FN never moves. Guz was more fragmented, so TSOS cuts more FPs there.

---

## 3. Three seeds, Prior → TSOS (align=5)

Headline Guz FP/FN table is at the top. Full TP/FP/FN below. Mean ± sample std: `docs/aaai/seed_ocer_multiseed.md`.

| Model | seed | Prior TP/FP/FN (n_est) | TSOS TP/FP/FN (n_est) | Δ |
|---|---:|---|---|---|
| MERTech | 42 | 4/9/7 (13) | 4/8/7 (12) | FP −1 |
| MERTech | 2026 | 5/6/6 (11) | 5/3/6 (8) | FP −3 |
| MERTech | 2027 | 5/6/6 (11) | 6/7/5 (13) | TP +1, FP +1, FN −1 |
| GuzPyramidNet | 42 | 3/7/8 (10) | 4/4/7 (8) | FP −3, TP +1, FN −1 |
| GuzPyramidNet | 2026 | 4/7/7 (11) | 5/6/6 (11) | FP −1, TP +1, FN −1 |
| GuzPyramidNet | 2027 | 5/10/6 (15) | 5/6/6 (11) | FP −4 |

Typical pattern: **FP down, FN same or −1**. MERTech 2027 is the lookback exception (a moved peak opens an extra event: +1 TP and +1 FP).

Full OCER tremolo counts (same 11 refs): MERTech 4/7/7 · 5/3/6 · 6/7/5; Guz 5/4/6 · 6/5/5 · 5/6/6.

---

## 4. Can TSOS merge two consecutive same-pitch GT events?

**In code, yes** if predicted tremolo stays > 0.5 across the gap and the pitch bins match. Any intervening frame ≤ 0.5 resets.

**On this test set, that merge was not observed**, and the check is incomplete:

- 3 same-pitch consecutive pairs (all MIDI 69), gaps **1.00 / 3.83 / 5.73 s**.
- After 5 s chunking they **never** appear as two decoded GTs in one chunk.
- The only chunks with `n_ref = 2` are **different** pitch: 57 (64 then 69), 61 (69 then 62), 64 (59 then 66).
- On 61/64, TSOS removed intra-event extra peaks (n_est 3→1 and 2→1); FN did not increase. Those 3 suppressed peaks are the whole-test same-pitch suppressions.

---

## 5. One line

11 GT tremolos. Suppression removes **false splits (FP)**. **FN** is a timing/gating miss; lookback=5 can recover one, thresholds can recover another. TSOS does not invent recall by merging two same-pitch references on this split.

---

## Provenance

- Labels: `datasets/Guzheng_Tech99/labels/test/58.csv` (11 `yaozhi` rows).
- Guz seed 42 align=0: `runs/guzheng/2026-07-22_fpt_tremolo_test_select/tsos_diagnosis.json`.
- Seed 42 2×4: `runs/guzheng/_ocer_event_counts_20261025.json`, `docs/aaai/ocer_decoder_ablation.md`.
- 3-seed Prior / TSOS / OCER counts: `runs/guzheng/_seed_ocer_summary.json`.
- Cases: `docs/aaai/error_analysis_cases.md`.
- Decoder: `function/metrics_ipt.py` (`suppress_tremolo_onsets_same_pitch`, `align_onset_peaks_into_tremolo`).
