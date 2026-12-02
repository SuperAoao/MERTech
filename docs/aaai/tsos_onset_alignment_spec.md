# TSOS onset alignment — specification for the paper

Authoritative rules as implemented. Code: `align_onset_peaks_into_tremolo`,
`suppress_tremolo_onsets_same_pitch`, `onset_for_class_event_extraction`
(`function/metrics_ipt.py`). Frame rate 75 fps (1 frame ≈ 13.3 ms).
Paper setting: `align_lookback = 5` (≈ 67 ms).

Related: `docs/aaai/decoding_edge_case_spec.md`, `docs/aaai/tremolo_onset_suppress_paper_brief.md`,
`docs/aaai/tsos_tremolo_fp_fn.md`.

---

## 1. Definition

If a predicted tremolo region `[start, end)` (frames where tremolo > τ_frame)
contains **no** onset rising edge, move the **latest** rising-edge peak in
`[start − L, start)` onto `start` (eval decode only).

1. Binarize onset at τ_onset; peaks = rising edges (0→1), same as `extract_notes`.
2. Tremolo regions from tremolo channel > τ_frame.
3. If any peak already lies in `[start, end)` → leave that region alone.
4. Else candidates = peaks in `[start − L, start)`; if empty → no-op.
5. Take `src = max(candidates)` (closest to `start`).
6. Clear the rising edge at `src` (and `start−1` if needed); write the same
   onset strength at `start` so a rising edge appears at the region start.

`L = 5` in the paper TSOS / Full OCER recipe.

---

## 2. Execution order: align → same-pitch suppress

```362:376:function/metrics_ipt.py
        aligned = align_onset_peaks_into_tremolo(...)
        return suppress_tremolo_onsets_same_pitch(
            aligned, ...
        )
```

**Align runs first; suppress second**, on the same tremolo-specific onset copy.

Consequence: a peak moved onto `start` becomes the **first** tremolo peak the
TSOS state machine sees and locks `event_pitch`. Later same-pitch peaks inside
the region can then be suppressed. Reversing the order can change which peaks
survive. The paper must state this order.

---

## 3. Which τ_frame cuts the tremolo region

Inside both align and suppress, `tremolo_th = frame_th` passed into
`onset_for_class_event_extraction`. For the tremolo class that value is the
per-class frame threshold `fth` used for that decode:

| Decoder row | τ_onset / τ_frame for tremolo regions |
|---|---|
| **C TSOS only** | Fixed **0.5 / 0.5** |
| **D Full OCER** | Per-class calibrated **τ_o / τ_f** from the OCER sweep (`onset_th_per_class[tremolo]`, `frame_th_per_class[tremolo]`) |

So Full OCER can change where `[start, end)` begins, and thus which peaks fall
inside the lookback window. Pitch threshold for suppress stays 0.5
(`tremolo_onset_suppress_pitch_th`) unless ablated separately.

---

## 4. Other classes unchanged: tremolo-specific copy

- Shared onset is a single channel, but modification runs **only** when
  `class_idx == TREMOLO_IDX` and `for_estimates=True`.
- Other classes hit `return onset_prob` (unmodified shared array).
- Both `align_onset_peaks_into_tremolo` and `suppress_tremolo_onsets_same_pitch`
  operate on `.copy()`; they do not write back into the shared onset used by
  vibrato / plucks / UP / DP / glissando / PN.
- Reference (GT) decoding never calls TSOS.

Paper wording: *a tremolo-specific copy of the shared onset sequence; other
classes decode from the unmodified shared onset.*

---

## 5. How `L = 5` was set

- Hard-coded as the paper TSOS hyperparameter (`ALIGN = 5` in
  `scripts/eval_ocer_decoders.py`; config `align_lookback_frames: 5`).
- **Not** re-chosen inside the Full OCER per-class threshold grid.
- **Validation lookback sweep** (`scripts/ablate_tsos_lookback_val.py`,
  L ∈ {0,1,3,5,7,10}): see `docs/aaai/tsos_lookback_val_ablation.md`.
  - GuzPyramidNet: val tremolo event **100% for all L** (saturated; score-chase
    trains on train+val) → no unique winner.
  - MERTech: seed 42 prefers **L=0** (12.5 vs L=5 10.5); seed 2027 ties
    {0,1,3,5}; mean slightly favors L=0.
- Same-checkpoint **test** ablation still shows Guz seed 42 align=0 → 33.3,
  align=5 → **42.1**.

**Do not** write *“L was selected from {…} on the validation split”* as if L=5
uniquely won. Either keep L=5 with an honest val footnote, or switch to L=0 and
recompute test OCER (pending decision).

---

## 6. Edge cases (as implemented)

| Case | Behavior |
|---|---|
| Two tremolo regions with starts &lt; L frames apart; later region has no internal peak | The later region can **borrow** a peak from the earlier region’s start: that peak is cleared and rewritten at the later `start`. Short gaps are a known risk. |
| Region starts at clip frame 0 | Lookback is `[−L, 0)` → empty → **no alignment** |
| No peak in the region and none in the lookback window | No-op; event still missing |
| Region already has an internal peak | Alignment skipped for that region |
| Estimates only | GT / reference onset never modified |

---

## 7. What alignment fixes / does not fix

From the 3-seed tremolo case study (`docs/aaai/event_error_analysis_3seed.md`):

| Error | Example | Align fixes? |
|---|---|---|
| Peak a few frames **before** tremolo frames turn on | chunk 57 @ 3.97 s, −40 ms ≈ 3 frames, cov=1.0 | **Yes** (inside L=5) |
| No rising edge **inside** the region (`no_peak`) | chunk 64 @ 0.48 s | **Only if** a peak exists in the preceding L frames; otherwise no |
| Peak **late** vs GT (&gt; 50 ms) | seed 42 chunk 58 @ 4.28 s, +80 ms | **No** (lookback only searches backward before `start`, never pulls a late peak earlier) |
| Same-pitch fragmentation (extra FP) | Guz seed 2027 n_est=15 | **No** — handled by **suppress** after align |

Align repairs onset–frame **gating** (peak before class activation). It does not
repair late matching failures or invent peaks that do not exist nearby.

---

## 8. One-paragraph methods blurb

TSOS optionally applies an onset-alignment step before same-pitch suppression.
If a tremolo-active region (tremolo &gt; τ_frame) contains no onset rising edge,
the latest peak in the preceding L=5 frames (≈67 ms) is moved onto the region
start on a **tremolo-specific copy** of the shared onset sequence; other
classes still use the unmodified onset. Alignment runs **before** same-pitch
suppress. For the TSOS-only decoder τ_frame=0.5; under Full OCER, τ_frame is
the calibrated per-class tremolo frame threshold. L=5 is a fixed hyperparameter
from a same-checkpoint lookback ablation, not part of the OCER threshold sweep.
Alignment recovers peaks that fire just before tremolo frames activate; it
cannot recover peaks that are late relative to the ground-truth onset or
absent from the lookback window.

---

## Provenance

- Implementation: `function/metrics_ipt.py`
  (`align_onset_peaks_into_tremolo`, `onset_for_class_event_extraction`)
- OCER wiring: `scripts/eval_ocer_decoders.py` (`ALIGN = 5`)
- Lookback ablation: `scripts/ablate_tsos_threshold.py`
- Edge-case table: `docs/aaai/decoding_edge_case_spec.md` §3
- Case evidence: `docs/aaai/event_error_analysis_3seed.md`,
  `docs/aaai/tsos_tremolo_fp_fn.md`
