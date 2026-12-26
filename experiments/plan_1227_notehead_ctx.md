# Plan: NoteHead designed from the limits of voting (written 2026-12-27, before any training of the new variants)

## What voting gets wrong (validation only, reference onsets, MuQ-LC, 5 seeds; diagnosis, no training)

Share of missed (note, class) pairs where **no** frame of the note reaches 0.5 for the class ("absent") vs. some frame
does but the note average is below the threshold ("diluted"), and how many the current NoteHead recovers:

| | absent | recovered | diluted | recovered |
|---|---|---|---|---|
| Tech99 | 48% | 15% | 52% | 38% |
| HuQin | 67% | 43% | 33% | 66% |
| EG-Solo | 78% | 33% | 22% | 50% |
| CSV-TD | 64% | 36% | 36% | 50% |
| GOAT | 58% | 30% | 42% | 44% |

Missed hammer / pull notes mostly become "normal" (GOAT 83% / 62%, EG-Solo 50% / 64%). Both readouts drop a lot from
train to validation (GOAT macro F1 vote 88.9 -> 71.6, NoteHead 94.4 -> 75.1; seed 42 on train).

## Variants (frozen features; data, optimiser, epochs, checkpoint and threshold selection as in `muqlc/note_head.py`)

- `base`: the current NoteHead, retrained by the new script.
- `nb`: + the pooled vector and log length of the previous note, and a flag for "no previous note".
- `loc`: + the mean of the first 4 frames (160 ms) of the note and the mean of the 3 frames before the onset.
- **`all` = `nb` + `loc` (primary).**
- `all_res`: `all` as a zero-initialised correction added to the logit of the vote.

Tech99 (official split), HuQin (official split), EG-Solo (5 folds, pooled), CSV-TD, GOAT; 5 seeds each.

## Decision (validation, predicted onsets, sub-MA averaged over seeds)

Go to test only if `all` - `base` is at least +1.0 on average over the 5 datasets **and** positive on at least 4 of 5.
Otherwise stop: no test evaluation and no further variants. `nb`, `loc`, `all_res` are descriptive and do not replace
the primary variant. If it passes, test is evaluated once for `base` and `all` on all 5 datasets and all seeds,
and everything is reported. The script does not load test data.
Checkpoint and thresholds are chosen on the same validation data for every variant, so validation levels are optimistic.
