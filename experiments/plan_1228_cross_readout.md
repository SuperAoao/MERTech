# Plan: cross the decoders, MERT + rule decoder and MuQ-LC + frame-wise readout (written 2026-12-28, before computing either)

**Why.** So far each model was only read out with its own decoder and with the note-level readouts, so model and decoder are confounded. The user asked for
the two missing cells. No training; stored outputs of the finished models.

**What is held fixed.** The model, its checkpoint (A: last epoch) and **its own onsets**. Only the class decision at each onset changes:
- frame: class probability at one frame, the onset frame (0 ms) or a fixed delay after it, see "Frame position".
- rule (MuQ-LC, Eq. 18-20): A+ = max in [onset + d+, + 160 ms], A- = max in the 160 ms before onset + d-; accept if A+ >= eta_c and A+ - 0.5 A- >= 0.08.
- vote: mean over the active frames of the note.
The onset thresholds and peak picking of MuQ-LC are not moved to MERT; the text must say "the class rule of the MuQ-LC decoder".

**Thresholds.** The two models use different regimes: MERTech fixed 0.5, MuQ-LC per-class eta tuned on validation. A rule with tuned thresholds against a
vote with 0.5 would mix readout and tuning. Therefore every readout is reported in both regimes where it exists:
- fixed: 0.5 for all classes (frame, vote).
- tuned: eta_c per class on validation, grid and tie rule of `muqlc/decode.py` (frame, vote, rule); for the rule on MERT also d+ in {0, 40, 80} ms and
  d- in {0, 20, 40, 60} ms, by validation event macro F1.
Main cells: A + rule (tuned), B + frame (tuned, the regime of all other B readouts). B + frame (fixed 0.5) is the literal MERTech rule and is also shown.

**Frame position (added after a validation check, before any test result).** At 25 Hz the MuQ-LC onset time is a frame centre, while its activity labels start at
round(onset x 25); for about half of the notes the onset frame is therefore still before the labelled activity. On validation (seed 42) reading one frame later raises MI from
78.5 to 93.7 (Tech99) and from 50.1 to 73.2 (HuQin). Reading the literal onset frame would understate the frame-wise readout for a reason that has nothing to do with frames
versus notes. So in the tuned regime the frame readout may use a delay of 0, 40 or 80 ms (the d+ grid of the rule decoder), chosen on validation by event macro F1, for both
models alike. The literal 0 ms, 0.5 version is reported as "fixed".

**Data.** Fixed splits, 5 seeds: Tech99, HuQin, GOAT; B also Tech99 and HuQin 5-fold. A on GOAT only when all its seeds are finished, not on interim seeds.

**Analysis.** Post hoc, descriptive, no pass criterion; the results of all other cells are known. Event MI, MA, sub-MA, P/R, per class. Paired bootstrap
10000, two-sided, by recording (Tech99), piece (HuQin), song (GOAT): vote - frame, vote - rule, rule - frame, within one model and one regime. HuQin fixed split has 7
pieces: no p < 0.001 claims. Everything is reported, also where the vote is not better. Nothing is changed after seeing the test results.
**Check.** The scripts must reproduce the stored results of the existing cells (A frame / vote at 0.5; B rule / vote).

**Seen before this commit (validation, seed 42).** Event MA, frame tuned / rule tuned / vote tuned: A Tech99 72.6 / 75.0 / 76.4, A HuQin 49.4 / 45.6 / 48.7, B Tech99
84.7 / 84.0 / 88.2, B HuQin 55.4 / 53.5 / 57.4. With a tuned delay and tuned thresholds the frame-wise readout comes much closer to the vote than with the literal
MERTech rule (A 71.0 and 41.9). If the test shows the same, the paper must say that part of the vote's gain can be had by tuning the frame-wise readout.
