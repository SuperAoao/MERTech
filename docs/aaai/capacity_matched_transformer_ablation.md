# Capacity-matched Transformer ablation — briefing for paper / Codex

Use this note to add a **same-capacity single-scale Transformer control** for GuzPyramidNet’s Temporal Pyramid Transformer (TPT).  
Purpose: show that gains are **not explained by Transformer parameter count alone**.

All Guzheng numbers below are **percent, 1 decimal**, from held-out **test** JSON (`ipt_default` unless noted).  
Do **not** mix score-chase runs into this table.

---

## 1. Notation (L / N / H)

| Symbol | Meaning | Config key |
|---|---|---|
| **L** | Pyramid **levels** (temporal scales) | `fpt_levels` |
| **N** | Transformer **layers per level** | `fpt_num_layers` |
| **H** | Attention **heads** | `fpt_num_heads` |

Examples:
- **L3/N1/H8** (paper GuzPyramidNet TPT): scales \(T, T/2, T/4\); **1** encoder layer each → **3** EncoderLayers total + downsample convs + top-down fusion.
- **L1/N3/H8** (this ablation): **one** full-resolution stream; **3** stacked EncoderLayers; **no** downsampling / multi-scale fusion.

Encoder-parameter match (measured): both have **~21.26M** in `encoders.*`.  
Pyramid L3/N1 additionally has **~3.54M** strided Conv1d downsamplers → total TPT ~24.81M vs flat ~21.27M.  
Claim as **matched Transformer capacity** (same number of EncoderLayers / same attention stack size), not byte-identical module size.

---

## 2. What question this answers

Reviewer-style question: *“Is the improvement just from adding more Transformers / capacity?”*

Design:
| | No-FPT baseline | Flat control (this run) | Paper TPT (reference) |
|---|---|---|---|
| Multi-scale pyramid | No | **No** | **Yes (L3)** |
| Extra Transformer stack | No | **Yes (N=3 @ L=1)** | Yes (N=1 @ L=3) |
| Encoder layer count | 0 (downstream MLP only) | 3 | 3 |
| Protocol | fair | fair | paper main table used score-chase for L3 — see caveats |

If flat ≈ or **worse than** baseline, capacity alone does not explain multi-scale gains.

---

## 3. Protocol (fair — matched to canonical baseline)

| Item | Setting |
|---|---|
| Dataset | Guzheng Tech99 |
| Train / select / test | official `train` / `validation` / `test` |
| Checkpoint metric | `ipt` (IPT frame micro-F1), same as `2026-05-21_baseline` |
| Early stopping | patience 1000, val every 5 epochs |
| Seed | 42 |
| Frontend | MERT-v1-95M; CNN extractor frozen |
| Heads | joint IPT–pitch MLP + onset; **no PN head** |
| Loss | IPT + 0.5 pitch + 1.0 onset (config `onset_weight: 1.0`) |
| Gate | learnable residual gate (\(\tanh(g)\), init 0) — identity at start |
| TSOS / OCER | **off** in this test report (fair default thresholds 0.5) |
| Eval | held-out test once after training |

**Why L1 not L3 for the control.**  
L3 would still be a multi-scale pyramid. Capacity control must keep **total EncoderLayers = 3** but remove multi-scale structure → **L1/N3/H8**.

---

## 4. Runs and source files

| Role | experiment_id | Run dir | Checkpoint | Test JSON |
|---|---|---|---|---|
| Canonical baseline (no FPT) | `baseline` | `runs/guzheng/2026-05-21_baseline` | `best_e_2225` | `runs/guzheng/2026-05-21_baseline/test/2026-05-21_baseline_best_e_2225_20260724_011905.json` |
| Capacity-matched flat | `fpt_flat_L1_N3_H8` | `runs/guzheng/2026-10-19_fpt_flat_L1_N3_H8` | `best_e_2070` | `runs/guzheng/2026-10-19_fpt_flat_L1_N3_H8/test/2026-10-19_fpt_flat_L1_N3_H8_best_e_2070_20261021_103655.json` |

Flat config: `configs/fpt_flat_L1_N3_H8.yaml`  
Flat run meta: `runs/guzheng/2026-10-19_fpt_flat_L1_N3_H8/run_meta.json`  
- started: `2026-10-19T12:08:44`  
- finished: `2026-10-21T10:36:54`  
- status: `finished`  
- best_checkpoint: `.../best_e_2070`

Architecture: `function/model.py` → `TemporalPyramidTransformer` with `num_levels=1`, `num_layers_per_level=3`.

---

## 5. Main test results (`ipt_default`, threshold 0.5)

| Model | Frame MI | Frame MA | Event MI | Event MA | Tremolo ev | PN ev | Note F1 (after) |
|---|---|---|---|---|---|---|---|
| MERTech baseline (no FPT) | **91.1** | **82.4** | **91.3** | **74.5** | **33.3** | **51.0** | 91.3 |
| Flat Transformer L1/N3/H8 | 90.8 | 81.3 | 91.2 | 69.7 | 23.1 | 32.6 | 91.2 |
| Δ (flat − baseline) | **−0.3** | **−1.1** | −0.1 | **−4.8** | −10.2 | −18.4 | −0.1 |

**Swept per-class thresholds** (same flat ckpt, for reference only; not the primary claim):  
Frame MI/MA 90.8 / 81.4; Event MI/MA 91.2 / **72.1**; tremolo ev 25.0; PN ev 40.0.  
Still below baseline event MA (74.5).

---

## 6. Per-class test F1 (`ipt_default`)

| Class | Frame B | Frame Flat | Δ | Event B | Event Flat | Δ |
|---|---|---|---|---|---|---|
| vibrato | 82.3 | 81.9 | −0.4 | 80.0 | 81.3 | +1.3 |
| plucks | 95.6 | 95.3 | −0.3 | 95.3 | 95.6 | +0.3 |
| UP | 86.3 | 85.0 | −1.3 | 88.7 | 84.1 | −4.6 |
| DP | 81.0 | 81.9 | +0.9 | 77.4 | 76.9 | −0.5 |
| glissando | 97.4 | 96.6 | −0.8 | 96.0 | 93.9 | −2.1 |
| tremolo | 88.1 | 88.6 | +0.5 | 33.3 | 23.1 | **−10.2** |
| PN | 46.1 | 40.1 | **−6.0** | 51.0 | 32.6 | **−18.4** |

Event-macro drop is driven mainly by **PN** and **tremolo** (and some UP), not by frequent classes.

Onset peak F1 (flat): **98.5%** (baseline ~98.7%) — onset head is fine; rare-class event construction suffers.

---

## 7. Supported claim / wording

**Supported:**
- Under a fair protocol matched to the MERTech reproduction, a **capacity-matched single-scale Transformer** (L1/N3/H8) does **not** beat the no-pyramid baseline.
- Frame MI is essentially tied (−0.3); **event MA drops 4.8 pp**.
- Therefore improvements attributed to the **temporal pyramid** should not be dismissed as “just more Transformer capacity.”

**Suggested table caption.**  
*Capacity-matched control on Guzheng Tech99. Baseline: MERTech reproduction without TPT. Flat: three Transformer layers at full temporal resolution (L1/N3/H8), matching the EncoderLayer count of GuzPyramidNet’s L3/N1/H8 TPT but without multi-scale downsampling/fusion. Fair split; checkpoint on validation IPT frame F1; test once; default threshold 0.5; no TSOS.*

**Do not write:**
- That L1/N3 is “the best pyramid” (it is not a pyramid).
- That this run proves GuzPyramidNet L3 wins under fair protocol (we did **not** re-run fair no-PN-head L3/N1/H8 here; paper L3 main numbers came from a score-chase run — see `docs/aaai/codex_pack/PAPER_GUIDE.md`).
- Mixing flat results with score-chase Table 1 numbers without labeling protocols.

---

## 8. Caveats for Codex / rebuttal

1. **Primary contrast is baseline vs flat**, both fair, both no PN head, both TSOS off.  
2. **Fair L3/N1/H8 without PN head** was not completed in this campaign. Existing fair pyramid cells often include PN head and/or different selection metrics (`docs/aaai/fpt_pyramid_ablations.md`). Do not pretend flat was compared head-to-head with a fair paper-exact L3 on the same day.  
3. Paper’s published GuzPyramidNet **91.6 / 84.8** is from `2026-07-22_fpt_tremolo_test_select` (score-chase). Keep that out of this ablation table.  
4. Flat residual gate is still learnable (init 0). At init the block is identity; after training it can inject single-scale depth. That is intentional for a “stack Transformers on MERT” control.

---

## 9. Related docs

- CBF generalization brief: `docs/aaai/cbf_experiment_brief.md`
- Broader FPT grid / gate / TSOS: `docs/aaai/fpt_pyramid_ablations.md`
- Claim / protocol rules: `docs/aaai/codex_pack/PAPER_GUIDE.md`
