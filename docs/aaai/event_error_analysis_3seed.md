# Error analysis: why GuzPyramidNet Prior event MA can be below MERTech (3 seeds)

Seeds `42 / 2026 / 2027`. Test split (`n_chunks = 188`).  
**Prior** = onset/frame threshold 0.5, **no TSOS**. Matching: 50 ms onset, offsets ignored.  
F1 = 2·TP / (2·TP + FP + FN). Macro = unweighted mean of 7 class F1s.

**Verdict.** The “event drop” is a **Prior-only, rare-class, 50 ms onset–frame gate** story—not weaker frames, not a stable pyramid penalty, and not systematic over-segmentation. After TSOS / Full OCER, GuzPyramidNet event MA is **higher** than MERTech.

| Decoder | MERTech | GuzPyramidNet | Δ |
|---|---:|---:|---:|
| Frame MA | 82.8 ± 1.1 | **85.1 ± 0.3** | **+2.3** |
| Prior event MA | 75.3 ± 1.5 | 74.9 ± 1.6 | **−0.3 ± 1.5** |
| Full OCER event MA | 75.7 ± 1.2 | **78.5 ± 1.3** | **+2.8** |

Per-seed Prior Δ (Guz − MERTech): **−1.4 / +1.4 / −0.9**. Seed 2026 Guz is *higher* on Prior MA. Event **MI** barely moves (91.3 vs 91.4); the dip is **macro-only**.

JSON: `runs/guzheng/_event_error_analysis_3seed.json`  
Script: `scripts/analyze_event_error_cases.py`

---

## 1. What is *not* broken

| Check | Result |
|---|---|
| Frame MA | Guz **up** on every seed (+2.4 / +3.5 / +1.0) |
| Event MI | Flat (~91.3–91.5); plucks dominate (~1057 / 1506 events) |
| Vibrato / plucks / UP Prior | Δ ≈ 0 across seeds |
| Onset peak F1 | ~98.7 both models (shared onset head is fine for ordinary notes) |
| Tremolo **frame** | Guz **higher** (92.6 ± 0.7 vs 91.6 ± 3.1) while Prior tremolo **event** is lower |

So the pyramid improves **frames**. Prior event only fails where `extract_notes` must open an event on a **rising onset edge that coincides with the class channel** and land within **50 ms** of the GT onset.

---

## 2. Where the Prior MA Δ comes from

Mean Prior event F1 (n=3):

| Class | MERTech | Guz | Δ | Same sign on all 3 seeds? |
|---|---:|---:|---:|---|
| vibrato | 81.0 ± 0.8 | 81.2 ± 0.2 | +0.2 | no |
| plucks | 95.2 ± 0.1 | 95.4 ± 0.4 | +0.2 | no |
| UP | 86.6 ± 1.8 | 86.2 ± 1.8 | −0.4 | no |
| DP | 74.7 ± 4.7 | 77.9 ± 4.4 | **+3.2** | no (Guz better 2026/2027) |
| **glissando** | 95.3 ± 2.1 | 93.1 ± 0.7 | **−2.2** | mostly (−3.0 / −3.1 / −0.4) |
| **tremolo** | 41.4 ± 7.0 | 34.5 ± 5.2 | **−6.9** | **yes** (−4.7 / −9.1 / −7.0) |
| PN | 52.6 ± 8.0 | 56.3 ± 5.2 | +3.7 | no |
| **MA** | **75.3 ± 1.5** | **74.9 ± 1.6** | **−0.3** | no |

**Tremolo** is the only class Guz loses on every seed. **Glissando** is the second contributor. DP/PN change sign—do not blame them for a “pyramid event drop.”

Contribution sketch (Δ F1 / 7) on the mean: tremolo ≈ −1.0 pp of MA, glissando ≈ −0.3; DP/PN partly cancel. Seed 42’s −1.4 is the noisy end of this spread, not the 3-seed mean.

---

## 3. Prior TP / FP / FN (all classes, all seeds)

Format: TP / FP / FN. n_ref identical across models.

### Seed 42 — Prior MA 74.5 → 73.1 (Δ −1.4)

| Class | n_ref | MERTech | Guz | Δ F1 |
|---|---:|---|---|---:|
| vibrato | 222 | 180 / 48 / 42 | 182 / 44 / 40 | +1.2 |
| plucks | 1057 | 1006 / 49 / 51 | 1004 / 36 / 53 | +0.5 |
| UP | 70 | 59 / 4 / 11 | 56 / 1 / 14 | −0.5 |
| DP | 15 | 12 / 4 / 3 | 10 / 2 / 5 | −3.3 |
| glissando | 99 | 96 / 5 / 3 | 93 / 8 / 6 | −3.0 |
| tremolo | 11 | 4 / 9 / 7 | 3 / 7 / 8 | −4.7 |
| PN | 32 | 13 / 6 / 19 | 15 / 12 / 17 | −0.2 |

Tremolo: Guz has **fewer** estimates (n_est 10 vs 13), **−1 TP / +1 FN**. This is a **miss**, not over-segmentation.

### Seed 2026 — Prior MA 74.2 → 75.6 (Δ **+1.4**)

| Class | n_ref | MERTech | Guz | Δ F1 |
|---|---:|---|---|---:|
| vibrato | 222 | 185 / 48 / 37 | 177 / 38 / 45 | −0.3 |
| plucks | 1057 | 1014 / 61 / 43 | 1006 / 55 / 51 | −0.1 |
| UP | 70 | 54 / 2 / 16 | 56 / 6 / 14 | −0.9 |
| DP | 15 | 9 / 2 / 6 | 10 / 1 / 5 | **+7.7** |
| glissando | 99 | 97 / 4 / 2 | 93 / 6 / 6 | −3.1 |
| tremolo | 11 | 5 / 6 / 6 | 4 / 7 / 7 | −9.1 |
| PN | 32 | 13 / 12 / 19 | 19 / 11 / 13 | **+15.7** |

Tremolo still worse for Guz (−1 TP). Macro rises because **PN and DP jump**. This seed alone falsifies “Guz always lowers event MA.”

### Seed 2027 — Prior MA 77.0 → 76.1 (Δ −0.9)

| Class | n_ref | MERTech | Guz | Δ F1 |
|---|---:|---|---|---:|
| vibrato | 222 | 181 / 41 / 41 | 180 / 40 / 42 | −0.1 |
| plucks | 1057 | 1001 / 47 / 56 | 1000 / 36 / 57 | +0.5 |
| UP | 70 | 59 / 9 / 11 | 53 / 1 / 17 | −0.0 |
| DP | 15 | 12 / 4 / 3 | 12 / 2 / 3 | +5.4 |
| glissando | 99 | 92 / 7 / 7 | 92 / 8 / 7 | −0.4 |
| tremolo | 11 | 5 / 6 / 6 | 5 / **10** / 6 | −7.0 |
| PN | 32 | 19 / 11 / 13 | 17 / 11 / 15 | −4.6 |

Tremolo FN ties (6=6); Guz **FP 10** (n_est 15). **Only this seed** shows clear tremolo over-segmentation.

**Summary of tremolo counts:** 42/2026 = miss (FN↑ or TP↓); 2027 = extra splits (FP↑). Do not collapse both into one sentence.

---

## 4. Frame vs event on the two hurt classes

| | MERTech trem frame / event | Guz trem frame / event |
|---|---|---|
| seed 42 | 88.1 / **33.3** | **92.6** / **28.6** |
| seed 2026 | 93.2 / 45.5 | 93.3 / 36.4 |
| seed 2027 | 93.5 / 45.5 | 92.0 / 38.5 |

Tremolo frames are as good or better for Guz; event fails. Same pattern for glissando: frame Δ ≈ −0.8 mean, event Δ ≈ −2.2—boundary timing, not missing activation.

---

## 5. Case study: all 11 tremolo GTs (track 58)

One decoded reference per row (chunk-local onset). Status = TP or FN reason under Prior.

| Chunk | t_on | dur | M42 | G42 | M2026 | G2026 | M2027 | G2027 |
|---|---:|---:|---|---|---|---|---|---|
| 57 | 0.49 | 0.37 | FN no_frames | FN no_frames | FN no_frames | FN no_frames | FN no_frames | FN no_frames |
| 57 | 3.97 | 1.03 | **TP** −40 ms | **FN peak_before** −40 | **TP** −40 | **FN peak_before** −40 | **TP** −40 | **TP** −40 |
| 58 | 4.28 | 0.72 | **TP** 0 | **FN late** +80 | **TP** 0 | **TP** 0 | FN class_off | **FN late** +80 |
| 59 | 3.33 | 1.35 | FN class_off | **FN late** +80 | **FN late** +80 | **FN late** +80 | **FN late** +80 | **FN late** +80 |
| 61 | 0.40 | 0.52 | FN late +133 | **TP** +13 | **TP** +13 | **TP** +13 | **TP** 0 | **TP** +13 |
| 61 | 2.39 | 2.31 | FN late +133 | FN class_off | FN late +133 | FN late +120 | FN late +133 | FN class_off |
| 62 | 2.68 | 0.45 | FN no_frames | **TP** 0 | FN no_frames | **TP** 0 | **TP** 0 | **TP** 0 |
| 63 | 3.24 | 0.47 | FN no_frames | FN no_frames | FN no_frames | FN no_frames | FN no_frames | FN no_frames |
| 64 | 0.48 | 2.27 | **TP** +27 | **FN no_peak** cov=1.0 | **TP** +27 | **FN no_peak** cov=1.0 | **TP** +13 | **TP** +13 |
| 64 | 4.75 | 0.25 | **TP** −13 | **TP** −13 | **TP** −13 | **TP** −13 | FN peak_before −27 | **TP** −13 |
| 65 | 2.49 | 2.51 | FN late +67 | FN late +67 | FN late +67 | FN late +67 | **TP** +13 | FN late +67 |

### Taxonomy

| Label | Meaning |
|---|---|
| `no_frames` | Predicted tremolo coverage &lt; 10% on the GT span |
| `peak_before_gate` | Rising edge 2–5 frames **before** class channel turns on → `extract_notes` never opens |
| `late` | Gated peak exists but \|Δt\| &gt; 50 ms |
| `no_peak` | Class frames on, **no** onset rising edge in the span |
| `peak_class_off` | Peak in the time span but tremolo_prob ≤ 0.5 at that frame |

### Shared hard cases (both models FN)

About **5 / 11** GTs are both-FN on a typical seed:

- **57 early (0.37 s)** and **63 (0.47 s):** `no_frames` for everyone. Too short; decoding cannot invent activations.
- **59**, long **61**, usually **65:** peaks ~67–133 ms late. Both models fail the 50 ms gate.

These are **dataset / decoding-tolerance** limits, not Guz-only pyramid failures.

### Guz-only FN (MERTech TP) — the actual Δ movers

| seed | n | Cases |
|---:|---:|---|
| 42 | 3 | 57@3.97 `peak_before` −40 ms (cov=1.0); 58@4.28 `late` **+80 ms**; 64@0.48 `no_peak` with **cov=1.0** |
| 2026 | 2 | same 57@3.97; same 64@0.48 |
| 2027 | 1 | 65@2.49 `late` **+67 ms** (MERTech was +13 ms → TP) |

All of these have strong tremolo frames. The failure is **when** the shared onset rising edge sits relative to the class channel and the GT onset—not “pyramid forgot the tremolo.”

### MERTech-only FN (Guz TP)

Guz **wins** 61@0.40 (seed 42), 62@2.68 (42 and 2026), 64@4.75 (2027). Guz is not uniformly worse on the 11; it loses a few **borderline 50 ms** opens that MERTech happens to catch.

### Over-segmentation

Unmatched estimates overlapping a GT on TP events: Guz **2027** is the outlier (extra FP on TP spans). Other seeds: Guz n_est ≤ MERTech. **Seed 42 Guz predicts fewer tremolo events (10 vs 13), not more.** Describing the seed-42 Prior dip as “the pyramid over-segments tremolo” is wrong.

---

## 6. Case study: glissando (n_ref = 99)

Exclusive FN under Prior:

| seed | Both TP | Guz-only FN | MER-only FN | Both FN |
|---:|---:|---:|---:|---:|
| 42 | 92 | **4** | 1 | 2 |
| 2026 | 92 | **5** | 1 | 1 |
| 2027 | 88 | **4** | 4 | 3 |

Guz-only FN reasons: almost all **`late` (+80 to +120 ms)** on short notes (0.05–0.51 s); occasional `peak_class_off`. Seed-42 examples: chunks **115 / 123 / 124** (Guz +80 / +93 / +120 ms; MERTech 0 / +13 / 0); chunk **107** is 53 ms long (`peak_class_off`).

Extra Guz FPs (8 vs 5, 6 vs 4, 8 vs 7) are boundary splits elsewhere—not these exclusive FNs. Same mechanism as tremolo: **50 ms gate**, not missing glissando frames.

---

## 7. Mechanism (why Prior hurts Guz more on these notes)

Event extraction (`extract_notes` / shared onset):

1. Find rising edges of the **shared** onset head.
2. Keep an edge only if the **class** channel is on at that frame.
3. Match to GT with **50 ms** onset tolerance.

Pyramid / FPT improves class-frame continuity (tremolo frame ↑) but does **not** enforce onset–frame synchrony. On rare, short, or internally pulsed techniques (yaozhi, huazhi), Guz’s peak often lands:

- a few frames **before** the class gate (`peak_before_gate`), or  
- **67–80 ms late** (just outside 50 ms), or  
- with **no rising edge** while frames are already on (`no_peak`).

MERTech’s peak happens to fall inside the gate more often on those same notes. Ordinary plucks never show this gap (event F1 ~95 both).

---

## 8. Same checkpoint: Prior → TSOS → Full OCER

TSOS = same-pitch onset suppress + `align_lookback=5`. Frame F1 unchanged.

| Model | seed | Prior TP/FP/FN | TSOS TP/FP/FN | Effect |
|---|---:|---|---|---|
| MERTech | 42 | 4 / 9 / 7 | 4 / 8 / 7 | FP −1 |
| MERTech | 2026 | 5 / 6 / 6 | 5 / 3 / 6 | FP −3 |
| MERTech | 2027 | 5 / 6 / 6 | 6 / 7 / 5 | lookback +1 TP |
| Guz | 42 | 3 / 7 / 8 | **4 / 4 / 7** | FP −3, lookback +1 TP |
| Guz | 2026 | 4 / 7 / 7 | 5 / 6 / 6 | FP −1, +1 TP |
| Guz | 2027 | 5 / **10** / 6 | 5 / **6** / 6 | **FP −4** (kills the split seed) |

- **Suppress** removes same-pitch extra peaks inside a long yaozhi (e.g. chunk 61).  
- **Lookback=5** recovers `peak_before_gate` (e.g. 57@3.97).

Full OCER tremolo F1: Guz **50.0 / 54.5 / 45.5** vs MERTech **36.4 / 52.6 / 50.0**.  
Full OCER event MA: Guz **77.1 / 79.6 / 78.6** vs MERTech **74.8 / 75.1 / 77.1**.

The Prior dip is **decoder-sensitive**. Once onset–frame alignment and tremolo fragmentation are handled, Guz’s stronger frames show up in event MA.

---

## 9. Error-type checklist (for paper / rebuttal)

| # | Error type | Evidence | Guz-specific? | Fixed by OCER/TSOS? |
|---|---|---|---|---|
| 1 | Tremolo onset–frame misalignment (`peak_before` / `late` / `no_peak`) | Guz-only FN on 57@3.97, 58@4.28, 64@0.48, 65@2.49; frames still high | Yes (the Δ) | **Partly** (lookback + calib); pure late &gt;50 ms remains hard |
| 2 | Shared hard tremolo misses | 57 early, 63 `no_frames`; 59/61/65 often both late | No | No for `no_frames` |
| 3 | Tremolo over-segmentation | Only Guz seed 2027 (FP 10 → 6 under TSOS) | One seed | **Yes** (suppress) |
| 4 | Short glissando late onset | 4–5 Guz-only FN / seed, +80–120 ms | Mild | Threshold sweep helps some |
| 5 | DP / PN Prior noise | Sign flips across seeds | No stable story | Outside tremolo TSOS |

---

## 10. One-paragraph answer

Across three seeds, GuzPyramidNet does **not** stably lower event MA under Prior (−1.4 / **+1.4** / −0.9; mean −0.3). Frames go **up**. The only class Guz loses every time is **tremolo** (11 GTs): about half are shared misses (too short or both models &gt;50 ms late); the Guz-only misses are peaks **before the class gate**, **67–80 ms late**, or **no rising edge while frames are on**—not missing tremolo activation. Seed 2027 alone over-segments; TSOS cuts those FPs. Glissando adds a few short late FNs. After TSOS / Full OCER, Guz event MA is **78.5 ± 1.3 vs 75.7 ± 1.2**. The Prior “drop” is a **50 ms onset–frame gating** issue on rare classes, not a representation regression from the pyramid.

---

## Provenance

- Per-event labels + TP/FP/FN: `runs/guzheng/_event_error_analysis_3seed.json`, `scripts/analyze_event_error_cases.py`
- Aggregate 3-seed tables: `docs/aaai/seed_ocer_multiseed.md`, `docs/aaai/prior_event_f1_all_seeds.md`
- Tremolo FP/FN under TSOS: `docs/aaai/tsos_tremolo_fp_fn.md`
- Seed-42 Prior class table: `docs/aaai/seed42_prior_per_class.md`
- Decoder: `function/lib.py` (`extract_notes`); TSOS: `function/metrics_ipt.py` (`suppress_tremolo_onsets_same_pitch`, `align_onset_peaks_into_tremolo`)
