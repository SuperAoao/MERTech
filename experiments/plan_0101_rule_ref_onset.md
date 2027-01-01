# Plan: MERT + rule decoder at the reference onsets (written 2027-01-01, before computing it)

**Status: post hoc.** One missing cell, requested after the results of all other cells had been seen: MERTech rule and vote at detected and reference
onsets (RESULTS 4.21 point 6), rule decoder at detected onsets (4.32, 4.35). Only the cell "rule decoder, reference onsets, MERT" is unknown.

**Question.** With reference onsets, the event MI of MERTech's rule (class probability at the onset frame > 0.5) falls on HuQin and Tech99, while the vote rises.
Does the class rule of the MuQ-LC decoder, on the same MERT model, rise or fall?

**Setting.** No training, no new model output.
- Model: MERT baseline, last epoch (`last_model`), the runs of the main table. Seeds 42 / 2026 / 2027 / 2028 / 2029.
- Data: fixed-split test of Tech99, HuQin, GOAT; input `note_cache/last_model/test.pkl`.
- Rule: `rule_scores` of `scripts/cross_rule_mert.py` (Eq. 18-20 at 75 Hz), margin 0.08.
- Parameters: eta, d+, d- of each seed as stored in `cross_readout_A_{tech99,huqin,goat}_test.json`, tuned on validation **with detected onsets**.
  They are not retuned, neither with reference onsets nor on test.
- The only change: note starts come from the reference onsets (rising edges of `y_on`, as in `scripts/ref_onset_readout.py`) instead of the detected ones.
  Class probabilities stay the same.
- Matching: as for the stored rule-decoder cell (50 ms, chunks independent, counts pooled per class; F1 per seed, then the mean).

**Check first.** The script recomputes the five known cells from the caches and stops before the new cell is computed if a 5-seed mean event MI does not round to:

| | Tech99 | HuQin | GOAT |
|---|---|---|---|
| MERTech rule, detected | 91.8 | 76.2 | 76.3 |
| MERTech rule, reference | 86.4 | 64.6 | 77.9 |
| vote, detected | 92.3 | 79.6 | 81.1 |
| vote, reference | 93.2 | 90.9 | 88.9 |
| rule decoder, detected | 90.3 | 76.7 | 79.7 |

**Report.** Rule decoder at detected and reference onsets: event MI, MA, MA* (Tech99 without tremolo; HuQin 7 classes; GOAT = MA), precision, recall; every seed,
5-seed mean, reference minus detected, number of seeds up and down. No significance test, like the other cells of this group.

**Reading, fixed now.** Event MI on HuQin and Tech99, 5-seed mean:
- both rise: on MERT, the drop does not occur with the rule decoder.
- both fall: a rule that reads only near the onset also falls, not just MERTech's rule.
- one up, one down: reported per dataset, no common conclusion.
GOAT is reported alongside. The result is reported whatever it is; no setting is changed after seeing it.

Output: `experiments/analysis/ref_onset_rule_mert_last_test.json`, script `scripts/ref_onset_rule_mert.py`.
