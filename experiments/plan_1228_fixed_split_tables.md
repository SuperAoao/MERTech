# Plan: one protocol for the two main tables (written 2026-12-28, before the added tests)

**Why.** Table A (MERTech-style, MERT) used the fixed splits, table B (MuQ-LC) the 5-fold splits. The user asked for one layout.

**Main tables.** A and B: Tech99 official split (10 recordings), HuQin fixed split (12 recordings, 7 pieces), GOAT fixed split (34 recordings,
24 songs); 5 seeds each; the same recordings for A and B. Rows: original decoder, vote, correction. A: last epoch, seeds 42 / 2026-2029.
B: seeds 42 / 123 / 3407 / 2026 / 2027. Scores of A and B are not compared with each other (frame rate, chunking, matching differ).
**Supplementary table.** All 5-fold results (B: Tech99, HuQin; A: HuQin, 1 seed), CSV-TD (B only). NoteHead as a control. All are reported.

**This layout was chosen after most results were known.** It does not change which tests were fixed in advance: for B the 5-fold and GOAT
comparisons, and the 4-dataset mean of the correction head (RESULTS 4.30); for A GOAT with 3 seeds (5 seeds supplementary), HuQin 5-fold, and the
3-dataset mean of `plan_1227_vote_residual_mert.md`. These p-values stay the ones the claims rest on. This replaces the earlier rule
"HuQin 5-fold becomes the main table if significant": both are reported whatever the 5-fold result is.

**Added tests, to fill the missing cells. Descriptive / supplementary; no pass criterion, no claim rests on them alone.**
- B, correction head on Tech99 official and HuQin fixed split: the 10 heads trained on 2026-12-27 (`runs/nh_ctx/{tech99,huqin}`), tested once with
  `muqlc/note_residual_test.py`. Caveat: the variant was picked on exactly these validation sets; the test recordings were already part of the
  5-fold tests of the same method.
- A, correction head on the HuQin fixed split: 5 more heads, same script and settings, in the same queue job as the other 15
  (`huqin_fixed` in `scripts/note_residual_mert.py`). It is left out of the 3-dataset mean and of the pass criterion.
Whatever they show is reported; no variant or setting is changed afterwards.
