# Error Analysis — Typical Failure Cases

System: GuzPyramidNet (`2026-07-22_fpt_tremolo_test_select` / `best_e_1050`),
Guzheng_Tech99 test split (188 chunks). All cases are real chunks from
`tsos_diagnosis.json` / `failure_inspection/`; chunk ids refer to test-set
chunk indices. OCER/TSOS = evaluation-time tremolo onset suppression
(+ align-lookback variant).

## Main table

| # | Error type | Real case (test chunk) | Root cause | Affected classes | OCER/TSOS mitigates? |
|---|---|---|---|---|---|
| 1 | Tremolo event fragmentation: one continuous tremolo decoded as many short events | chunk 61: 9 onset peaks inside 2 GT events; frame F1 0.88 but event F1 0.22 | Shared onset head fires on every pluck of yaozhi; `extract_notes` opens a new event at each rising edge | tremolo | **Yes** — same-pitch suppression removes FP splits (event F1 28.6 → 33.3; chunk 61 FP −2) |
| 2 | Onset–frame timing misalignment: onset peak fires 2–5 frames before tremolo frames activate, or 67–80 ms late (outside 50 ms tolerance) | chunks 57/64 (peak just before activation → event never opens); 58/59/65 (onset 67–80 ms late → FN+FP pair) | Onset and IPT-frame heads are trained independently; no synchronization constraint at event starts | tremolo (main); marginally DP/vibrato | **Partly** — align-lookback=5 moves the pre-region peak onto the region start (33.3 → 42.1); pure late-onset FNs remain |
| 3 | Rare-class event decoding failure despite good frames: high frame F1, event F1 = 0 | PN chunks 8/10/132/176: frame F1 0.85–0.99, event F1 0.00 | PN (dianyin) is acoustically a pluck subtype; event matching additionally requires onset+pitch agreement, which fails on these short percussive notes | PN | No — TSOS only touches the tremolo channel |
| 4 | Complete miss of short rare events: zero predicted frames on GT region | chunk 63: GT tremolo 34 frames, predicted 0; chunk 66: GT 17 frames, predicted 0 | Very short minority-class segments (test set has only ~11 GT tremolo events); frame head never crosses threshold | tremolo, PN | No — decoding-level fix cannot recover absent activations |
| 5 | Sliding-technique confusion / boundary blur between direction classes | DP: event F1 74.1 vs frame F1 80.5 (worst non-rare class); residual UP/DP/glissando boundary splits | Similar spectral trajectories (pitch glides); ambiguous event boundaries fragment or shift onsets | DP, UP, vibrato | No — outside OCER scope |

## Supporting numbers (same checkpoint)

| Decoder setting | Tremolo frame F1 | Tremolo event F1 |
|---|---|---|
| No suppression | 92.6 | 28.6 |
| TSOS (same-pitch suppression) | 92.6 | 33.3 |
| TSOS + align_lookback=5 | 92.6 | **42.1** |

FN taxonomy under TSOS-on (tolerance 50 ms), from `tsos_diagnosis.json`:
onset 67–80 ms late ×3 (chunks 58/59/65); no peak inside GT span ×2 (57/64);
low GT frame coverage ×2 (57 early segment / 63); peak outside predicted
tremolo ×1 (61). Of 76 onset peaks in tremolo-active chunks, only 3 were
suppressed by the same-pitch rule and 66 lay outside predicted tremolo — i.e.
the residual bottleneck is timing/gating (rows 2–4), not remaining
over-segmentation (row 1).

## Provenance

- `runs/guzheng/2026-07-22_fpt_tremolo_test_select/tsos_diagnosis.json`, `TSOS_DIAGNOSIS.md`
- `runs/guzheng/2026-07-22_fpt_tremolo_test_select/test_tremolo_{off,on,on_align5}/*.txt`
- `runs/guzheng/2026-07-22_fpt_tremolo_test_select/failure_inspection/` (1,605 rendered
  failure plots; PN/tremolo chunks cited above, e.g. `epoch0041_chunk0008_PN_ff10.99_ef10.00.png`)
- Per-class F1: test report `test_tremolo_on_align5/…_best_e_1050_20260724_143048.txt`
