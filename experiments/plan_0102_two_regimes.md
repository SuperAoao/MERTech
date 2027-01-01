# Plan: every readout in two threshold regimes on both baselines (written 2027-01-02, before computing the missing cells)

**Status: post hoc.** Requested by the user after all main-table results, the tuned votes and the delayed frame-wise control (RESULTS 4.32, 4.35) had been seen.
No pass criterion. No training; stored outputs and stored heads only.

**Why.** In main table A the rule decoder uses thresholds tuned on validation while the vote, NoteHead and the correction head use 0.5; in table B the frame-wise rule uses
0.5 while the others are tuned. Comparisons should be made within one regime.

**Regimes.**
- original: 0.5 for every class.
- tuned: one threshold per class, chosen on validation by event F1 (grid 0.05-0.95, step 0.025, tie rule of `muqlc/decode.py`), separately per seed.

**Readouts.**
- frame-wise: class probability **at the onset frame, always**. In the tuned regime only the class thresholds are tuned. This is the user's definition: the rule reads the onset
  frame, so its only free parameter is the threshold. The variant that may also read 40 or 80 ms later (4.32) is a different, stronger control; its results stay in 4.32
  and must be mentioned wherever the tuned frame-wise rule is used as evidence, because with the delay most of the gap to the vote disappears.
- rule decoder: thresholds and windows d+/d- tuned (its own design); no original-regime version.
- vote; NoteHead; correction head (heads as stored, not retrained).

**Cells.** Fixed splits, test, 5 seeds each, Tech99 / HuQin / GOAT. A = MERT, last epoch. B = MuQ-LC.
To compute: A frame-wise, NoteHead, correction head (tuned); B frame-wise (tuned), NoteHead, correction head (original). All others exist and must be reproduced.

**Checks before the new cells are used.** A: NoteHead and correction at 0.5 equal `note_residual_mert_test.json` per seed; frame-wise and vote at 0.5, rule and vote tuned equal
the stored counts of 4.32. B: vote, NoteHead and correction tuned equal the stored 5-seed results; frame-wise and vote at 0.5, rule and vote tuned equal the stored counts.

**Analysis.** Event MI, MA, MA* (Tech99 without tremolo, HuQin 7 classes, GOAT = MA), P, R, per class; 5-seed mean. Descriptive paired bootstrap (10000, two-sided)
within one system and one regime: vote - frame-wise, vote - rule, NoteHead - vote, correction - vote; unit recording (Tech99), piece (HuQin, 7 pieces: interval only, no p),
song (GOAT).

**Rules fixed now.**
- Main tables keep the regime each system was designed with: A original, B tuned. The other regime goes to the supplement. No choosing per method or per dataset.
- The pre-set test of the heads on MERT (4.36, threshold 0.5, not passed) stays as it is, whatever the tuned cells show.
- B frame-wise reads before the labelled activity for about half of the notes (25 Hz alignment, 4.32): its gap must not be presented as the loss of frame-wise readout as such.
- On MERT the heads' epoch was already chosen on validation; tuning thresholds there uses validation twice. Stated, not corrected.
- Everything is reported, also where tuning hurts or the vote is not better. Nothing is changed after seeing the test results.

Output: `experiments/analysis/two_regimes_{A,B}_{tech99,huqin,goat}_test.json`; scripts `scripts/two_regimes_mert.py`, `muqlc/two_regimes.py`, `scripts/two_regimes_stats.py`.
