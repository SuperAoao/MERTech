# Event Evaluation — Complete Definition

The four items the paper must state (offset criterion, matching function,
overlap handling, aggregation order), as implemented in
`function/metrics_ipt.py` (`evaluate_ipt_chunks`) on top of
`mir_eval.transcription.precision_recall_f1_overlap` (mir_eval 0.8.2).

## 1. Offset criterion

**Offsets are ignored** (`offset_ratio = None`). A predicted event matches a
reference event iff:

- onset distance ≤ 50 ms (`onset_tolerance = 0.05`, non-strict ≤; distances
  internally rounded by mir_eval to avoid float artifacts), and
- class agreement: the technique class index is encoded as a surrogate pitch
  (`midi_to_hz(21 + c)`) with `pitch_tolerance = 0` cents, i.e. exact class
  equality. Real pitch is not part of technique event matching.

Predicted offsets therefore affect no event metric; they matter only for frame
metrics and MIDI export.

## 2. Matching function

`mir_eval.transcription.match_notes`: build the bipartite graph of all
(reference, estimate) pairs satisfying the criteria above, then compute a
**maximum-cardinality one-to-one bipartite matching** (Hopcroft–Karp,
`mir_eval.util._bipartite_match`). Each reference matches at most one estimate
and vice versa; the matching is globally maximal, not greedy-by-time.

With matched set M: precision = |M| / n_est, recall = |M| / n_ref,
F1 = harmonic mean. Unmatched estimates are FP, unmatched references FN.

## 3. Overlap handling

- **Overlapping events in the same list are legal and are not merged or
  NMS-filtered.** The decoder can emit temporally overlapping same-class
  events (a new onset edge inside a still-open event opens a second event).
  Each enters matching independently; duplicates beyond the one-to-one
  matching become FPs (this is exactly how tremolo fragmentation is penalized).
- **Temporal overlap is not a matching criterion** (offsets ignored); a pair
  with zero overlap can match if onsets are within 50 ms. mir_eval's
  "Average Overlap Ratio" is computed over matched pairs but only reported,
  never thresholded.
- **Frame metrics** treat each (frame, class) cell as an independent binary
  decision (multi-label; simultaneous techniques allowed), so event overlap
  has no effect there.

## 4. Aggregation order

Split-level pooling first, averaging over classes last; **no per-chunk or
per-track averaging anywhere**:

1. Decode events **per 5 s chunk** (see `decoding_edge_case_spec.md`).
2. Concatenate all chunks' event lists into one split-level timeline, inserting
   an artificial 1 s gap between consecutive chunks (`event_gap_seconds = 1.0`)
   so cross-chunk onset matches are impossible.
3. **Event micro F1 (MI)**: one matching call on the pooled timeline with all
   7 classes together (class = surrogate pitch); F1 from pooled counts.
4. **Per-class event F1**: repeat steps 1–3 per class channel (shared onset +
   that class's frames; TSOS applied only to the tremolo channel estimates).
5. **Event macro F1 (MA)** = unweighted mean of the 7 per-class F1 values.
6. **Frame micro F1**: TP/FP/FN pooled over all frames × 7 classes × all
   chunks, then F1. **Frame macro F1** = unweighted mean of per-class frame F1
   (each from split-level pooled counts).
7. Degenerate case: if both reference and estimate are empty for a class, its
   F1 is defined as 0.0 and still enters the macro mean (never occurs on the
   Guzheng_Tech99 test split, where every class has events).

## One-sentence statement for the paper

> Events are matched by maximum-cardinality one-to-one bipartite matching
> (mir_eval) requiring onset agreement within 50 ms and exact technique class;
> offsets are ignored (offset_ratio = None) and overlapping predictions are
> retained, with surplus events counted as false positives. Metrics are pooled
> over the whole test split (events concatenated across 5 s chunks with 1 s
> guard gaps) before any averaging; macro F1 is the unweighted mean of the
> seven per-class pooled F1 scores.
