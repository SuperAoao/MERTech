# Decoding Edge-Case Specification (answers, not open questions)

Authoritative decoding rules as implemented, for the paper's "required
edge-case specification". Sources: `extract_notes` (`function/lib.py`),
`evaluate_ipt_chunks` / TSOS functions (`function/metrics_ipt.py`),
chunking (`function/load_data.py`), MIDI export (`function/midi_export.py`).
Frame rate 75 fps (1 frame = 13.3 ms); thresholds default θ_onset = θ_frame = 0.5.
Ground-truth events are decoded with the same rules (no TSOS on references).

## Summary table

| Edge case | Rule (as implemented) |
|---|---|
| Consecutive onset peaks | Onset is binarized, and an event opens only at a **rising edge** (0→1 transition). A plateau of consecutive above-threshold frames = one onset (opens at its first frame; an active frame at t=0 counts as an edge). Separate peaks each open a new event, **except** with OCER/TSOS on the tremolo channel: a peak inside active tremolo whose dominant pitch bin equals the open event's pitch is suppressed (zeroed); the event state resets whenever tremolo activation drops ≤ θ_frame between peaks. |
| Frame activation without onset | **No event is created.** Activation not preceded by an onset rising edge is unreachable in event decoding (counts toward frame metrics only). One decode-time exception: tremolo align-lookback — if a tremolo region contains no internal peak, the latest peak within 5 frames (≈67 ms) *before* the region start is moved onto the start. Offset side: once open, an event extends while onset **or** frame stays active; it closes at the first frame where both are inactive, or at sequence end. |
| Minimum event length | 1 frame = **13.3 ms** (`offset > onset` is the only constraint). No minimum-duration filter, no merging of nearby events, no gap tolerance inside an event. MIDI export applies the same rule (`end <= start` dropped). |
| Clip (5 s chunk) boundaries | Chunks are non-overlapping 5 s windows (last chunk truncated to label length). **Events are NOT stitched across boundaries.** Event metrics: each chunk is decoded independently and event lists are concatenated with an artificial 1 s gap (`event_gap_seconds = 1.0`); an event crossing a boundary is split into two — identically for prediction and ground truth, so the bias is symmetric. (The legacy "NOTE METRICS" section instead concatenates chunks back-to-back and decodes jointly.) MIDI export decodes per chunk with offsets `i × 5 s` and merges note lists without cross-boundary joining. |
| Pitch ↔ technique association in MIDI | The joint head outputs a (7 technique × 52 pitch) activation per frame; technique and pitch probabilities are its two **marginals** — decoded events do not carry an explicit (pitch, technique) pair. (a) *Technique event evaluation*: the technique class index is encoded as a surrogate pitch for `mir_eval` (`midi_to_hz(21 + c)`, `pitch_tolerance = 0`); real pitch is not part of technique matching. (b) *OCER/TSOS*: a tremolo event is associated with the pitch-head argmax bin at its peak frame (accepted if prob > 0.5). (c) *Exported MIDI*: one instrument track; each note = shared onset + pitch head (`MIDI pitch = 36 + bin`, velocity from onset strength); **technique is not encoded in the MIDI file**. |

## Details and code anchors

1. **Rising-edge rule.** `onset_diff = [o_0; o_t − o_{t−1}] == 1` on the
   binarized onset; each nonzero opens events at all frame-active pitch/class
   bins of that frame (`function/lib.py`, `extract_notes`).
2. **Offset rule.** `while onsets[t] or frames[t, c]: t += 1` — the event
   spans `[onset, first frame with both inactive)`, clipped at chunk end.
3. **TSOS state machine.** Peaks processed in time order; event break when any
   inter-peak frame has tremolo ≤ θ; suppression requires an open event *and*
   matching dominant pitch bin (`suppress_tremolo_onsets_same_pitch`).
   Align-lookback (`align_onset_peaks_into_tremolo`, L = 5 frames) runs first.
   Both modify only the decoder's onset input for the tremolo channel;
   training, other classes, and reference decoding are untouched.
4. **Chunking.** `chunk_data_test`: features cut every `75 × 5 = 375` frames,
   last chunk keeps true length; audio is zero-padded to a full window but
   predictions are truncated to label length before decoding.
5. **Threshold variants.** Default 0.5/0.5; the "swept" tables use per-class
   thresholds from a grid search over {0.3, 0.4, 0.5, 0.6} maximizing per-class
   event F1 (selection on the same evaluation split — report as oracle sweep).
6. **Event matching.** `mir_eval.transcription.precision_recall_f1_overlap`,
   `onset_tolerance = 50 ms`, `offset_ratio = None` (offsets ignored),
   `pitch_tolerance = 0`.
