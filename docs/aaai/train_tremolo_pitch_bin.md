# Train-set overlapping tremolo: does TSOS pick the wrong pitch bin?

**Claim:** On the only 5 yaozhi events that overlap a second MIDI, the pitch head fires **both** bins (~0.9–1.0). TSOS `argmax` at the shared onset peak picks the **accompanying boxian** (lower octave), not the yaozhi pitch. Guz 3 seeds: **15 / 15** peaks. MERTech 42: **4 / 5**.

Test has **0** such overlaps. “The other pitch is weaker” is **false** on this corpus.

Script: `scripts/analyze_train_tremolo_pitch_bin.py`. JSON: `runs/guzheng/_train_tremolo_pitch_bin.json`.

---

## 1. Where the overlaps are

All `yaozhi` CSVs: train **56**, val **10**, test **11**. Different-MIDI overlap: **5 / 77**, all train, all a **boxian a twelfth below** (exactly −12 semitones), same `[onset, offset)` as the yaozhi.

| Track | Time (s) | Yaozhi | Overlap |
|---|---|---:|---|
| `train/26` | 7.20–10.76 | 69 | boxian **57**, 3.56 s |
| `train/26` | 20.72–22.22 | 62 | boxian **50**, 1.50 s |
| `train/26` | 37.66–40.39 | 69 | boxian **57**, 2.73 s |
| `train/26` | 46.29–47.82 | 69 | boxian **57**, 1.53 s |
| `train/30` | 41.47–46.14 | 64 | boxian **52**, 4.67 s |

Val and test: **none**.

---

## 2. Frame argmax (GT yaozhi span, 1048 frames)

Pitch is multi-hot. Both bins are usually > 0.5 (`frac_both_pred_gt05` 0.86–1.00). Argmax is a coin-flip between two true positives, slightly biased to the bass note.

| Model | Argmax = yaozhi | Argmax = boxian | Mean p(yaozhi) / p(boxian) |
|---|---:|---:|---|
| Guz 42 | 17.3 % | **82.7 %** | ~0.98 / ~0.99 |
| Guz 2026 | 40.6 % | 59.5 % | both ~0.97 |
| Guz 2027 | 52.8 % | 47.2 % | both ~0.98 |
| MERTech 42 | 42.6 % | 57.4 % | both ~1.00 |

Predicted tremolo > 0.5 on **all** 1048 GT frames (Guz 42). Wrong-bin rate is the same restricted to tremolo-on frames.

---

## 3. What TSOS actually reads: onset peaks

TSOS takes `argmax` only at onset rising edges with tremolo > 0.5. Each of the 5 spans has **one** such peak, at the **shared GT onset** (`onset_p = 1.0`). That peak **sets** `event_pitch`; there is no second peak in-span to suppress.

Guz seed 42 peaks:

| t (s) | Yaozhi | Top-1 (p) | Top-2 (p) | TSOS bin |
|---|---:|---|---|---:|
| 7.20 | 69 | **57 (0.999)** | 69 (0.970) | **57** |
| 20.72 | 62 | **50 (0.987)** | 62 (0.725) | **50** |
| 37.66 | 69 | **57 (0.999)** | 69 (0.979) | **57** |
| 46.29 | 69 | **57 (0.988)** | 69 (0.254) | **57** |
| 41.47 | 64 | **52 (0.999)** | 64 (0.643) | **52** |

Seeds 2026 and 2027: same 5 peaks, same boxian winner. MERTech 42: boxian on 4, yaozhi 69 on the 37.66 s peak (margin 0.9991 vs 0.9991).

At the **onset frame** the pluck wins more clearly than over the whole span. Frame-majority yaozhi (e.g. Guz 2026 at 46.29 s, 85 % of frames) still has peak argmax = 57.

---

## 4. What this does to TSOS

Lock-in is the **boxian** MIDI. Later extra onsets at the **yaozhi** MIDI would **not** match → fail-open (under-suppression, extra tremolo FP), not a false merge of two strings. On these 5 train spans the model already emits one onset, so the fail-open is not observed here.

This is **not** “the second pitch is weaker.” Both bins are true. `argmax` is the wrong aggregator for octave doubling.

---

## 5. Limits

- Train / in-sample. Val/test have no second-MIDI yaozhi.
- n = 5, all octave boxian+yaozhi, two tracks.
- One TSOS peak per event: we measure **which bin is locked**, not a suppression count.
- No change to the submitted rebuttal numbers.

---

## One line

On every overlapping tremolo in Guzheng_Tech99, TSOS’s dominant-pitch rule at the onset peak selects the accompaniment string, not the tremolo pitch. The test split never sees this case.
