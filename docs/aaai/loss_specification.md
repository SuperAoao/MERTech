# Loss Specification — IPT Class Weights, Reduction, Padding

Completes the loss description: exact class weights (recomputed from training
labels, verified against the archived values), reduction semantics, and
padding-mask behavior. Sources: `function/lib.py` (`sp_loss`, `pitch_loss`,
`onset_loss`, `pn_head_loss`), `scripts/train.py` (`get_weight`),
`function/fit.py` (training step), `function/load_data.py` (chunk padding).

## 1. IPT class weights (exact values)

Weights are **not hand-tuned**: they are computed once at training start from
the training-label frame frequencies by

w_c = [ (p̄ / p_c) · (1 − p_c) / (1 − p̄) ]^0.3

where p_c is class c's share of positive frames and p̄ their mean
(`get_weight`, exponent 0.3 — a smoothed effective inverse frequency).
Recomputed exactly (train-only values match the archived tensor in
`function/lib.py` comment):

| Class | Positive-frame share | Weight (fair: train) | Weight (score-chase: train+val) |
|---|---|---|---|
| vibrato (chanyin) | 17.98 % | 0.9210 | 0.9269 |
| plucks (boxian) | 71.50 % | 0.4433 | 0.4459 |
| UP (shanghua) | 5.26 % | 1.3906 | 1.3434 |
| DP (xiahua) | 1.47 % | 2.0617 | 2.0768 |
| glissando (huazhi+) | 0.68 % | 2.6110 | 2.5780 |
| tremolo (yaozhi) | 1.58 % | 2.0190 | 1.9882 |
| PN (dianyin) | 1.53 % | 2.0366 | 2.0296 |

The weight multiplies **positive frames only**; negative frames always get
weight 1.0 (`ttwe = w_c · y + (1 − y)`). All methods (baseline and all FPT
variants) use the same formula on the same training split, so weights are
identical across compared systems within a protocol.

## 2. Loss terms and reduction

All heads use `BCEWithLogitsLoss` on frame logits:

| Term | Element weights | Reduction |
|---|---|---|
| L_IPT (7 × T) | w_c on positives, 1 on negatives | mean over 7 × T per sample, **summed over batch samples** |
| L_pitch (52 × T) | none | mean per sample, summed over batch |
| L_onset (1 × T) | 10 on positives, 1 on negatives | mean per sample, summed over batch |
| L_PN (T; only if PN head) | pos_weight 5 | mean over batch (single call) |

Total: **L = L_IPT + 0.5 · L_pitch + 1.0 · L_onset** (+ 2.0 · L_PN when the PN
head is enabled). Optimized with Adam, gradient-norm clip 3.0.

Note the per-sample-mean-then-sum-over-batch pattern (a Python loop over the
batch with `size_average=True`, i.e. `reduction='mean'`) makes each loss scale
linearly with batch size but independent of sequence length; per-frame
gradient scale is therefore constant across chunks.

## 3. Padding-mask behavior

**There is no padding mask.** Training chunks are zero-padded to the full 5 s
window (375 frames); padded frames carry all-zero labels and enter every loss
as ordinary negative (silence) frames with weight 1.0. Padding exists only in
each track's final chunk: 15,600 of 565,500 training frames = **2.8 %** of the
loss mass (train split; 2.7 % for train+val). Since weights are computed from
positive counts only, padding does not affect the class weights.

Evaluation is unaffected: test labels are truncated to true length (not
padded), and predictions are clipped to label length before decoding, so
padded frames never enter any metric.

## 4. Suggested paper wording

> The technique head uses class-weighted BCE with fixed weights computed from
> training-set frame frequencies, w_c = [(p̄/p_c)(1−p_c)/(1−p̄)]^0.3
> (0.44–2.61; applied to positive frames), identical for all compared methods.
> The onset head uses a fixed positive weight of 10. Each loss is averaged over
> frames and classes per sample and summed over the batch; the total loss is
> L_IPT + 0.5 L_pitch + L_onset. No padding mask is used: zero-padded frames in
> each track's final 5 s chunk (2.8 % of training frames) act as silence
> negatives, and evaluation excludes padding by truncating to label length.

If exact values are preferred out of the table above, cite the fair-protocol
column; if not, the fallback sentence "fixed class weights from the training
configuration, identical across all methods" remains accurate.
