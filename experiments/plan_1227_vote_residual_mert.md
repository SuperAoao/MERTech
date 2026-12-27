# Plan: the learnable correction on the vote, on MERT (written 2026-12-27, before training any such head)

**Question.** The correction head (`all_res`, RESULTS 4.30) was chosen and tested on MuQ-LC only. Does the same head also improve on the
vote of the MERT baseline? No variant is chosen here: one method, one test.

**Method** (`scripts/note_residual_mert.py`). logit(vote) + zero-initialised note-level correction, on frozen features of the
finished `mertech_baseline` models, **last epoch** (`last_model`, the primary checkpoint of the paper). Same architecture, optimiser
(AdamW 1e-3, wd 0.01, cosine, 40 epochs), loss, seeds and epoch selection (event MA over all classes on validation) as on MuQ-LC.
Differences forced by MERT, fixed now:
- 75 Hz: the first 160 ms = 12 frames, the 3 context frames before the onset (120 ms) = 9 frames. 5 s chunks are independent: no segment,
  previous note or context crosses a chunk border. A batch is 16 chunks.
- Segments: training from labelled onsets, target = classes active at the onset frame (the reference events of the metric);
  decoding from the model's own predicted onsets.
- **Fixed threshold 0.5, no per-class threshold tuning**, because the MERT vote has none. At initialisation the head gives exactly the
  vote's events, so any difference is due to the learned correction.

**Data.** Tech99 official split, seeds 42 / 2026-2029 (by recording). HuQin 5-fold, seed 42 (57 recordings, pooled, by piece).
GOAT fixed split, seeds 42 / 2026-2029 (by song). GOAT uses all 5 seeds here: nothing of this comparison has been seen, and the seed
list is fixed now. The 3-seed vote - frame result stays primary for that other question. EG-Solo: excluded (as in the other plan);
CSV-TD: no MERT model.

**Comparison** (event sub-MA: MA-T, MA7, MA8; paired bootstrap, 10000 resamples, two-sided).
- Primary: correction - vote, equal-weight mean over the 3 datasets. Passes only if the 95% CI is above 0 **and** at least 2 of 3
  datasets are positive **and** none is significantly negative (p < 0.05).
- Secondary: per dataset, MI, MA, P/R, per-class F1; correction - frame.

**Known before.** Test results of frame and vote on Tech99, on the official HuQin split, HuQin folds 0 and 3 and GOAT seeds 42 and 2026 (interim).
No result of the correction head on MERT. Risk stated in advance: the MERT models are fully fine-tuned, so on their own training data
the vote is nearly always right and the head may learn little.

**Use.** Pass: the paper may say the correction also helps on MERT. Fail: reported as negative; the claim stays limited to MuQ-LC; no
variants, no second test. MERT and MuQ-LC numbers stay in separate tables.

**Schedule.** Last job of GPU slot A (`scripts/run_note_residual_mert.sh`), after all HuQin folds and GOAT seeds. The test runs once, only when
all 15 heads exist. 

**Code checks done before the commit (2026-12-27, no test result of a trained head).** The plan above was written first and was not changed after them.
- Tech99 seed 42, full training, validation only: MI / MA / MA-T vote 92.0 / 72.6 / 81.2, correction 92.4 / 74.7 / 83.3 (epoch picked on the same data,
  so optimistic). HuQin fold 0 and GOAT seed 42, one epoch only, validation: MA slightly below the vote (-0.8, -1.6).
- The vote is exactly right on 99.7-100% of the training notes, as feared above.
- The untrained head reproduces the vote's counts exactly; the fast event count equals the metric. The test code was run with untrained
  heads on 6 models whose frame / vote results were known: all differences to the vote are 0.
