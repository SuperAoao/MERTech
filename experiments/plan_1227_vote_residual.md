# Plan: a learnable correction on top of the vote, one test (written 2026-12-27, before any test result of this head)

**Method.** `all_res` of `plan_1227_notehead_ctx.md`: logit(vote) + a zero-initialised note-level correction (current note,
previous note, first 160 ms, 3 frames before the onset). Frozen MuQ-LC features. No change to architecture, optimiser,
epochs, checkpoint selection or threshold grid (`muqlc/note_head_ctx.py`).

**How it was chosen (post hoc).** `all_res` was not the primary variant of the earlier plan; that plan failed its gate.
It was picked from 4 variants after seeing validation (sub-MA minus the retrained NoteHead: Tech99 -0.19, HuQin +2.65,
CSV-TD +0.12, GOAT +0.15, EG-Solo -0.95; minus the vote: +0.7, +2.0, +1.1, +2.2, +4.1). Its validation numbers are therefore
optimistic. The test results of the vote and of the current NoteHead are already known; those of `all_res` are not.

**EG-Solo is not tested.** The user decided on 2026-12-27 to leave it out because of annotation quality. The decision came after its
results were known, so it is stated here, and the EG-Solo results so far stay in RESULTS.md.

**Test data (the settings the paper already uses), 5 seeds each, every fold and seed reported.**
- Tech99 5-fold (99 recordings), HuQin 5-fold (57 recordings): `all_res` is trained per fold, selected on the validation part
  of that fold, tested once on its test part. CSV-TD (300) and GOAT (34) fixed splits: the heads already trained.
- Some test recordings of the 5-fold runs were in the official validation sets on which `all_res` was picked. Sensitivity
  analysis: the same comparisons without those recordings.

**Comparisons** (event sub-MA: MA-T, MA7, MA10, MA8; paired bootstrap over recordings, 10000 resamples, two-sided).
- Primary: `all_res` - vote, equal-weight mean over the 4 datasets.
  Passes only if the 95% CI is above 0 **and** at least 3 of 4 datasets are positive **and** none is significantly negative (p < 0.05).
- Secondary: `all_res` - current NoteHead, same statistic. Per-dataset results, MI, MA, P/R, per-class F1 for all methods.

**Use.** `all_res` replaces the NoteHead in the paper only if the primary comparison passes and the mean difference to the
NoteHead is not negative. "Better than the NoteHead" only if that 95% CI is above 0. Per-dataset claims only where p < 0.05.
If the primary comparison fails: reported as negative, no further variants, no second test.
