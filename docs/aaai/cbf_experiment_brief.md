# CBF generalization experiment — briefing for paper update

Use this note to **add a CBFdataset experiment** to GuzPyramidNet (AAAI anonymous manuscript).  
Guzheng Tech99 remains the **primary** dataset. CBF is a **secondary / generalization** result: same temporal pyramid plug-in, no Guzheng-specific heads, unseen players.

Do **not** mix CBF numbers into Guzheng Table 1–3. Keep a separate CBF table.

All CBF numbers below are **percent, 1 decimal**, from completed 5-fold test evaluation.  
Source JSON: `runs/cbf/2026-10-02_cbf_ipt_finetune/summary.json` and `runs/cbf/2026-10-05_cbf_fpt_ipt_finetune/summary.json`.

---

## 1. Dataset: CBFdataset

**Citation.** Changhong Wang, Emmanouil Benetos, Vincent Lostanlen, and Elaine Chew, “Adaptive scattering transforms for playing technique recognition,” *IEEE/ACM TASLP*, 2022. Also used as a benchmark in MERTech (Li et al., ICASSP 2024).

**Instrument.** Chinese bamboo flute (dizi), **monophonic**.

**Size.** 80 performances by **10 professional players**, totaling **2.6 hours**. Each player has isolated technique recordings (`Iso`) and piece recordings (`Piece`).

**Labels.** Frame-level / event-level IPT only. **No pitch labels.** Seven techniques:

| Paper name | CSV tag in our loader | Notes |
|---|---|---|
| Vibrato | `Vibrato` | |
| Tremolo | `Tremolo` | repeated articulation; no pitch stream on CBF, so TSOS cannot be used |
| Trill | `Trill` | |
| Flutter-tongue | `FT` | |
| Acciaccatura | `Acciacatura` | spelling in the CSV files (one `c`) |
| Portamento | `Portamento` | |
| Glissando | `Glissando` | |

**Why it is a useful second dataset.** Different instrument family (wind vs plucked zither), different acoustic conditions, **player-held-out** evaluation. MERTech already reports IPT_finetune on this set, so we can compare against a published MERT baseline *and* against our own reproduction under the same pipeline.

**What CBF cannot test.** Pitch-coupled IPT heads, TSOS (needs pitch), PN head, Guzheng-specific OCER as published. The CBF experiment isolates the **temporal pyramid** on top of single-task IPT_finetune.

---

## 2. Split and protocol

MERTech follows the original CBF papers: **player-based 8:2 split, 5-fold CV** (2 test players per fold).

CBF has **no official validation split**. To avoid selecting checkpoints on test, we hold out **one of the 8 training players** as inner validation in each fold (7 train / 1 val / 2 test). Test players never enter training or checkpoint selection.

| Fold | Train (7) | Val (1) | Test (2) |
|---|---|---|---|
| 1 | P4–P10 | P3 | P1, P2 |
| 2 | P1, P2, P6–P10 | P5 | P3, P4 |
| 3 | P1–P4, P8–P10 | P7 | P5, P6 |
| 4 | P1–P6, P10 | P9 | P7, P8 |
| 5 | P2–P8 | P1 | P9, P10 |

Split file: `data/splits/cbf_player_folds_8_2_5fold_innerval.json`.

**Checkpoint rule.** Best **validation frame micro-F1**, validated every 5 epochs, early stopping patience 300, max 2000 epochs. Test is evaluated **once** on that checkpoint.

**Audio.** 5 s clips, resampled to 24 kHz, MERT-v1-95M frontend (CNN extractor frozen; Transformer + layer weights + head trained). Batch 10, SGD lr \(10^{-3}\), momentum 0.9, grad clip 3. Scheduler matches our Guzheng MERTech baseline (`legacy_per_epoch`). Seed 42. IPT class-weighted BCE; **no onset loss, no pitch loss**.

---

## 3. Models (only difference is the pyramid)

Both models: MERT-v1-95M → weighted sum of 13 layers → **one-layer 512-unit MLP** IPT head (dropout 0.2, ReLU) → 7-class frame logits. No onset branch in the loss, no pitch branch, no OCER/TSOS, no PN head.

| Name in this note | What it is | Run dir |
|---|---|---|
| **IPT_finetune (ours)** | Reproduction of MERTech Table 1 “IPT finetune” on CBF | `runs/cbf/2026-10-02_cbf_ipt_finetune` |
| **+ Temporal pyramid** | Same as above, plus GuzPyramidNet TPT: 3 levels, 1 × 8-head Transformer per level, dropout 0.1, **learnable residual gate** \(X + \tanh(g)\,\mathrm{LN}(Z_{\mathrm{fused}})\), \(g\) init 0 | `runs/cbf/2026-10-05_cbf_fpt_ipt_finetune` |

This is the same TPT block as the Guzheng paper (L3/N1/H8, learnable gate), used as a **shape-preserving plug-in**.

---

## 4. Metrics

Frame and event **micro-F1 (MI)** and **macro-F1 (MA)**. Event matching: `mir_eval` note F1, **50 ms onset tolerance**, `offset_ratio=None`, dummy pitch (class encoded). Threshold 0.5 for all classes (no per-class calibration on CBF).

**Event extraction (IPT-only, MERTech “before post-processing”):**
- Reference events: ground-truth onset labels + ground-truth IPT frames.
- Estimated events: rising edges of predicted IPT frame runs (no onset head).

This is **not** Guzheng OCER. Do not call CBF numbers “+ OCER”.

Empty class (no ref and no est) contributes F1 = 0 to macro.

---

## 5. Main results (test, 5-fold mean ± std)

| Model | Frame MI | Frame MA | Event MI | Event MA |
|---|---|---|---|---|
| MERTech paper, IPT_finetune | 92.8 | 83.5 | 61.5 | 60.3 |
| IPT_finetune (ours) | 86.2 ± 2.1 | 85.8 ± 1.1 | 59.3 ± 5.9 | 61.9 ± 4.4 |
| + Temporal pyramid | **86.8 ± 1.8** | **86.6 ± 0.9** | 59.4 ± 6.2 | 62.0 ± 4.3 |
| Paired Δ (pyramid − ours) | **+0.6** | **+0.8** | +0.2 | +0.2 |
| Folds where pyramid wins | 4/5 | 4/5 | 3/5 | 3/5 |

**How to claim.** Under a matched fair protocol, the pyramid **slightly and consistently improves frame MI/MA** (4 of 5 folds). Event MI/MA is **statistically a wash** (≈0.2 pp; 3/5 folds). Do **not** claim event-level gains on CBF. Do **not** claim significance (5-fold sign test on frame is weak).

**Vs published MERTech IPT_finetune.** Our reproduction is **lower on frame MI** (−6.6) and **higher on frame MA** (+2.3). Event MI is close/slightly lower; event MA is slightly higher. Likely causes: (i) paper does not specify epoch budget or checkpoint rule — we use inner-val selection and never touch test; (ii) event construction / empty-class handling may differ. **Compare pyramid only to our reproduction**, not to the published 92.8 as if it were the same pipeline. Report the published row for context, with a short protocol caveat.

---

## 6. Per-fold paired comparison (test)

Format: baseline / pyramid / Δ.

| Fold | Frame MI | Frame MA | Event MI | Event MA | Best epoch B / P |
|---|---|---|---|---|---|
| 1 | 85.1 / 85.1 / +0.0 | 84.2 / 85.0 / +0.8 | 53.0 / 50.4 / −2.6 | 56.7 / 55.2 / −1.4 | 1215 / 1020 |
| 2 | 89.5 / 89.4 / −0.1 | 86.9 / 86.6 / −0.2 | 70.5 / 69.8 / −0.7 | 70.1 / 68.6 / −1.4 | 1255 / 1315 |
| 3 | 86.6 / 86.8 / +0.2 | 87.1 / 87.4 / +0.3 | 57.4 / 58.8 / +1.4 | 60.9 / 61.5 / +0.6 | 1050 / 1165 |
| 4 | 86.5 / 87.9 / +1.5 | 85.4 / 87.6 / +2.2 | 58.1 / 60.4 / +2.3 | 60.0 / 62.5 / +2.5 | 1430 / 1260 |
| 5 | 83.1 / 84.6 / +1.5 | 85.5 / 86.3 / +0.8 | 57.4 / 57.7 / +0.3 | 61.8 / 62.3 / +0.5 | 750 / 540 |

Fold 2 is the easiest test pair (P3–P4); fold 1 is the hardest for events. **Always show mean±std**, not a single number.

---

## 7. Per-class F1 (test, mean over 5 folds)

| Technique | Frame B | Frame P | Δ | Event B | Event P | Δ | Frame wins | Event wins |
|---|---|---|---|---|---|---|---|---|
| Vibrato | 78.1 | 79.7 | **+1.6** | 36.5 | 38.0 | +1.4 | 4/5 | 3/5 |
| Tremolo | 67.7 | 68.9 | +1.2 | 29.8 | 26.9 | **−2.9** | 1/5 | 1/5 |
| Trill | 95.2 | 95.3 | +0.1 | 63.9 | 64.4 | +0.6 | 3/5 | 2/5 |
| FT | 95.0 | 94.7 | −0.3 | 68.9 | 68.8 | −0.1 | 1/5 | 3/5 |
| Acciacatura | 91.2 | 92.7 | **+1.5** | 91.2 | 93.1 | **+1.8** | 3/5 | 4/5 |
| Portamento | 77.9 | 78.3 | +0.3 | 56.4 | 55.1 | −1.3 | 3/5 | 2/5 |
| Glissando | 95.6 | 96.7 | **+1.0** | 86.5 | 88.0 | +1.5 | **5/5** | 4/5 |

Frame gains concentrate on **Vibrato, Acciaccatura, Glissando**.  
Event **Tremolo drops** (−2.9); CBF has no pitch, so TSOS is not applicable. This is consistent with the Guzheng story that tremolo event errors are **boundary / over-segmentation**, not missing frame activation.

---

## 8. How to write this in the paper

**Suggested placement.** After Guzheng Tech99 main/ablation tables: a short subsection “Generalization to Chinese bamboo flute” (or appendix if space is tight). One table + 4–8 sentences.

**Narrative that is supported:**
1. Guzheng is primary; CBF tests whether the **temporal pyramid transfers** without pitch supervision or Guzheng-specific decoding.
2. Fair player-held-out 5-fold CV; our IPT_finetune is a matched reproduction of MERTech’s CBF variant.
3. Adding the 3-level pyramid improves **frame MI/MA** by 0.6 / 0.8 pp (4/5 folds) and leaves event F1 essentially unchanged.
4. This supports the claim that the pyramid is a **task-head-agnostic** multi-scale plug-in, not a Guzheng-only trick.

**Do not write:**
- That we outperform published MERTech 92.8 frame MI (we do not, under our protocol).
- That CBF shows event-level improvement or OCER/TSOS gains.
- That this is a full GuzPyramidNet (no pitch, no onset-guided refinement, no OCER).
- Mixing score-chase Guzheng numbers with this CBF table.

**Suggested table caption.**  
*CBFdataset, 5-fold player-held-out CV. IPT_finetune is our reproduction of MERTech’s CBF model (MERT-v1-95M, single-task IPT). “+ pyramid” inserts the same 3-level Temporal Pyramid Transformer as GuzPyramidNet. Checkpoints selected on an inner validation player; test unused for selection. Mean ± std over folds.*

**Optional one-sentence protocol note.**  
*The published IPT_finetune frame micro-F1 (92.8) is higher than our reproduction (86.2); the original paper does not specify the training budget or checkpoint rule. Relative comparisons use the matched reproduction.*

---

## 9. Implementation pointers (if Codex needs them)

| Item | Location |
|---|---|
| Dataset root | `datasets/CBFdataset/{Player1–10}/{Iso,Piece}` |
| Loader / labels | `function/load_data_cbf.py` |
| Model | `function/model_cbf.py` (`SSLNetCBF_IPT`, optional `fpt=`) |
| Pyramid definition | `function/model.py` `TemporalPyramidTransformer` |
| Trainer | `function/fit_cbf.py`, driver `scripts/train_cbf_ipt.py` |
| Configs | `configs/cbf/ipt_finetune.yaml`, `configs/cbf/fpt_ipt_finetune.yaml` |
| Metrics | `function/metrics_cbf.py` `evaluate_cbf_ipt` |

Guzheng paper tables / claim rules (do not mix): `docs/aaai/codex_pack/PAPER_GUIDE.md`.
