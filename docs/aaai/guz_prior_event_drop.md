# Why event macro-F1 74.5 → 73.1 after adding the pyramid

**Those two numbers are seed-42 Prior** (threshold 0.5, no TSOS), MERTech `best_e_2225` vs GuzPyramidNet `best_e_1050`.  
They are **not** Full OCER, **not** the 3-seed mean, and they are **not** a clean ±pyramid ablation (protocol also changes).

| | Frame MA | Prior event MA | Full OCER event MA |
|---|---:|---:|---:|
| MERTech seed 42 | 82.4 | **74.5** | 74.8 |
| GuzPyramidNet seed 42 | **84.8** | **73.1** | **77.1** |
| Δ | +2.4 | **−1.4** | +2.3 |

3-seed Prior is **75.3 ± 1.5 vs 74.9 ± 1.6 (Δ −0.3 ± 1.5)**. Seed 2026 is **+1.4**. The −1.4 on seed 42 is the noisy end of that spread.

Event **MI** does not move (91.3 vs 91.5). The dip is macro-only.

---

## 1. Seed-42 class decomposition (this is the 1.4 pp)

Prior event F1, seed 42:

| | vibrato | plucks | UP | **DP** | **glissando** | **tremolo** | PN | **MA** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MERTech | 80.0 | 95.3 | 88.7 | **77.4** | **96.0** | **33.3** | 51.0 | **74.5** |
| GuzPyramidNet | 81.2 | 95.8 | 88.2 | **74.1** | **93.0** | **28.6** | 50.8 | **73.1** |
| Δ | +1.2 | +0.5 | −0.5 | **−3.3** | **−3.0** | **−4.7** | −0.2 | **−1.4** |
| contrib. to MA (Δ/7) | +0.17 | +0.07 | −0.07 | **−0.47** | **−0.43** | **−0.67** | −0.03 | −1.43 |

Three classes account for the drop: **tremolo −0.67, DP −0.47, glissando −0.43**.  
Vibrato / plucks go slightly **up**. PN is flat.

TP/FP/FN (same Prior decode): `docs/aaai/seed42_prior_per_class.md`.

Same checkpoint, **frames are not the problem**:

| | DP frame | DP event | gliss. frame | gliss. event | trem. frame | trem. event |
|---|---:|---:|---:|---:|---:|---:|
| MERTech 42 | 81.0 | 77.4 | 97.4 | 96.0 | 88.1 | 33.3 |
| Guz 42 | 80.5 | 74.1 | 96.0 | 93.0 | **92.6** | **28.6** |

Tremolo frame **rises** 88.1 → 92.6 while event **falls** 33.3 → 28.6.  
That is an event-construction gap, not a missed activation.

---

## 2. Seed 42 tremolo is a miss/misalign, not extra splits

`extract_notes` (`function/lib.py`) opens a new event on every **shared-onset rising edge**, then matches class frames (50 ms, offsets ignored). Global onset peak F1 stays ~98.7 on both models (MERTech 1481 pred peaks, Guz 1471). Ordinary plucks are fine.

Prior tremolo counts, **n_ref = 11**:

| | TP / FP / FN | n_est | F1 |
|---|---|---:|---:|
| MERTech 42 | 4 / 9 / 7 | **13** | 33.3 |
| Guz 42 | 3 / 7 / 8 | **10** | 28.6 |

Guz predicts **fewer** tremolo events than MERTech, not more. F1 drops because of **−1 TP / +1 FN**, not because n_est exploded.  
With 11 GT events, one missed match is ~5 pp of tremolo F1 ≈ 0.7 pp of macro — most of the −1.4.

Guz case analysis (`docs/aaai/error_analysis_cases.md`, same `best_e_1050`) still explains **how** a high-frame chunk scores 0 event F1:

1. Internal yaozhi peaks can split one GT region (chunk 61: 9 peaks / 2 GT).
2. Peak 2–5 frames early, or 67–80 ms late (> 50 ms) → FN+FP pair (chunks 57/64, 58/59/65). `extract_notes` only starts the event if a rising edge occurs **while** the class frame is on.

Those cases are **Guz-only**. They show the decoder can fail; they do **not** show the pyramid created the failure. MERTech Prior is already 4/9/7.

Over-segmentation **does** show up on **Guz 2027** (n_est 15, 10 FP). That is a different seed than 74.5 → 73.1.

---

## 3. This is not a clean “+pyramid” contrast

| | MERTech 42 | GuzPyramidNet 42 |
|---|---|---|
| FPT | none | L3/N1/H8 |
| Onset input | MERT | **FPT output** (`use_fpt_onset_bypass: false`) |
| Train data | `train` | **train+val** |
| Ckpt metric | `ipt` (frame micro) | **`combined`** on **test** |
| PN head | off | off |

Protocol and architecture move together. A capacity-matched **flat** Transformer (fair L1/N3/H8) drops Prior event MA **74.5 → 69.7** (tremolo 33.3 → 23.1). Extra temporal Transformers can hurt events without any pyramid.

---

## 4. Onset bypass exists — and does **not** prove FPT-onset caused 73.1

Fair L3/N1/H8, onset from raw MERT, no PN head: `runs/guzheng/2026-06-28_fpt_onset_bypass` / `best_e_1355`.  
**Not** the Guz score-chase recipe (ckpt metric is `combined_onset`).

| Decoder on that ckpt | Event MA | Tremolo event |
|---|---:|---:|
| Prior (first test JSON, no TSOS) | **70.2** | **17.4** |
| Later TSOS re-evals | 70.7–**75.2** | 21.1–**52.6** |

The 52.6 / 75.2 numbers in older tables are **TSOS-on**, not Prior. Bypass Prior is **worse** than Guz 73.1 / 28.6. Routing onset around the pyramid does not, by itself, recover 74.5.

What it does show: this checkpoint’s tremolo is extremely decoder-sensitive, same as Guz. Heads are trained independently; nothing forces onset peaks to land inside IPT-frame spans.

---

## 5. Full OCER reverses seed 42 (and the 3-seed mean)

TSOS drops same-pitch extra onsets; `align_lookback=5` slides a pre-span peak onto the tremolo start.

| | Prior MA | OCER MA | Prior tremolo | OCER tremolo |
|---|---:|---:|---:|---:|
| MERTech 42 | 74.5 | 74.8 | 33.3 (4/9/7) | 36.4 (4/7/7) |
| Guz 42 | 73.1 | **77.1** | 28.6 (3/7/8) | **50.0 (5/4/6)** |

3-seed Full OCER: Guz **78.5 ± 1.3** vs MERTech 75.7 ± 1.2.

Guz seed-42 Prior is a default-threshold + 50 ms gating miss on ~11 tremolo events, plus a same-seed DP/glissando dip. After the event decoder is calibrated, macro follows frame (up).

---

## 6. 3-seed Prior (do not substitute for 74.5 / 73.1)

| | vibrato | plucks | UP | DP | glissando | tremolo | PN |
|---|---|---|---|---|---|---|---|
| MERTech | 81.0 ± 0.8 | 95.2 ± 0.1 | 86.6 ± 1.8 | 74.7 ± 4.7 | **95.3 ± 2.1** | **41.4 ± 7.0** | 52.6 ± 8.0 |
| GuzPyramidNet | 81.2 ± 0.2 | 95.4 ± 0.4 | 86.2 ± 1.8 | **77.9 ± 4.4** | 93.1 ± 0.7 | **34.5 ± 5.2** | **56.3 ± 5.2** |
| Δ | +0.2 | +0.2 | −0.4 | **+3.2** | **−2.2** | **−6.9** | +3.7 |

Mean Prior dip is tremolo (and some glissando). **DP is better on Guz in the mean**; the seed-42 DP −3.3 does not replicate.

Prior tremolo counts: MERTech 4/9/7 · 5/6/6 · 5/6/6; Guz 3/7/8 · 4/7/7 · **5/10/6** (n_est 15).

---

## 7. What is established vs not

**Established**

- 74.5 → 73.1 is seed-42 Prior. Class mix: tremolo, DP, glissando.
- Frame MA is higher on Guz; tremolo frame is higher. Events are the mismatch.
- Shared-onset + 50 ms matching can score a correct frame run as a wrong event. Guz cases document that.
- Full OCER flips the ranking on this seed and in the 3-seed mean.

**Not established**

- That the **pyramid** caused the −1.4 (protocol confound; 3-seed Prior Δ is −0.3; 2026 goes the other way).
- That seed-42 Guz is over-segmented relative to MERTech (n_est 10 vs 13).
- That onset-through-FPT is the cause (bypass Prior is 70.2 / tremolo 17.4). Need `use_fpt_onset_bypass` on the **same Guz recipe**, or a fair ±FPT pair with fixed decoder.

**One line:** 73.1 is a default-decoder miss on a 11-event tremolo class (plus DP/glissando on this seed), not evidence that the pyramid degrades event detection.
