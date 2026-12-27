# Plan: NoteHead as a control on MERT (written 2026-12-28, before any test of it)

**Why.** Both main tables get a NoteHead column (user request). For B it exists. For A the only NoteHead was trained end to end with the whole model
(`mertech_baseline_note_or`), so it changes the model as well as the readout, and it does not exist for GOAT. The comparable control is a NoteHead on the
frozen features of the same baseline.

**Method.** `scripts/note_residual_mert.py`, second head per run: the NoteHead of `muqlc/note_head.py` (attention / mean / max pooling + log length of
the current note, no vote, no context). Frozen last-epoch features, fixed threshold 0.5, and the same optimiser, epochs, segments, seed and epoch
selection as the correction head. Trained and tested in the same jobs: fixed splits, HuQin 5-fold, and the 5-fold runs of `plan_1228_cv5_fill.md`.

**Analysis.** Descriptive control: NoteHead - vote, correction - NoteHead, NoteHead - frame, same bootstrap. The primary comparison and pass criterion of
`plan_1227_vote_residual_mert.md` (correction - vote) are unchanged, and the correction head is trained exactly as before (checked: same epoch and
validation result on Tech99 seed 42). Reported whatever it shows; no tuning of either head afterwards. The end-to-end NoteHead results stay in RESULTS.

**Seen before this commit** (validation only, Tech99 seed 42, epoch picked on the same data): MA-T vote 81.2, correction 83.3, NoteHead 83.4.
