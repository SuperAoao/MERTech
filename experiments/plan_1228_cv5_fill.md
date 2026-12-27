# Plan: fill the 5-fold supplementary table (written 2026-12-28, before any of these trainings)

**Missing cells** (user request, same table for A and B): A = MERTech-style (MERT) on Tech99 and GOAT; B = MuQ-LC on GOAT.
Already there or running: B Tech99, B HuQin, A HuQin.

**Folds.** Tech99: the existing `cv5_s42_fold*.json` (99 recordings). GOAT: new `cv5_s42_fold*.json`, `scripts/make_cv_folds.py goat`, same procedure
as for HuQin, 123 recordings, 95 songs, songs never shared between train / validation / test.
**Models.** Settings identical to the fixed splits: Tech99 `paper_repro_lrfix` (2000 epochs), GOAT `goat` (600 epochs), last epoch primary.
A: 1 seed (42), as for HuQin, because of the cost (about 31 h and 17 h per fold). B: 5 seeds (42 / 123 / 3407 / 2026 / 2027), as before.
**Readouts.** Original decoder, vote, correction head (same method, trained per fold, selected on the validation part of the fold).

**Status of the analysis.** Supplementary, robustness on more recordings. No pass criterion; every fold and every comparison is reported, whatever it shows.
Statistic as before: pooled test folds, event sub-MA (MA-T, MA8), MI, MA; paired bootstrap, 10000, two-sided; Tech99 by recording, GOAT by song (primary
unit) and by recording. The results on the fixed splits, which share recordings with these folds, are known (GOAT, A: 2 of 3 seeds, interim); so this
is an extension, not an independent confirmation. No fold is rerun or dropped because of its result.

**Order.** A Tech99, then B GOAT, then A GOAT, on two GPU slots, after everything already queued. Expected end about 4 January. If time runs out before the
ICME deadline, GOAT 5-fold is the part that is left out, decided by the date and not by results; the paper then says which cells were not run.
