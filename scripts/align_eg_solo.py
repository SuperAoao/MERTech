"""EG-Solo: estimate one constant label offset per recording and decide which recordings are usable.

The released labels and audio are shifted against each other by a different constant per recording (median ~0.5 s;
tolerance of the event metric is 50 ms). Offset = lag maximising
  z-scored CQT energy at the annotated pitches during the annotated notes (resolves the beat ambiguity)
  + 0.5 x mean onset strength at the annotated onsets (gives the fine timing).
No model, no technique labels. A recording is kept if (fixed before any training):
  (a) joint score >= 1.10 x the best score more than 0.12 s away;  (b) |lag| < 3.8 s (search range +-4 s);
  (c) the pitch-only optimum is within 120 ms of the lag;  (d) offsets re-estimated from onsets on the first, middle and
  last third (+-60 ms search) have a median deviation <= 25 ms and a maximum <= 50 ms (no drift).
Writes data/splits/eg_solo/eg_solo_offsets.json.
"""
import csv, glob, json, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import librosa
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "datasets/EG_Solo"
SR, HP = 22050, 128; H = HP / SR


def rd(p, k):
    return [(float(r["start"]), float(r["end"]), int(float(r[k]))) for r in csv.DictReader(open(p), delimiter="\t")]


def one(tid):
    y, _ = librosa.load(R / f"audio/{tid}.wav", sr=SR); nt = rd(R / f"note_label/{tid}_note.tsv", "note")
    C = np.abs(librosa.cqt(librosa.effects.harmonic(y), sr=SR, hop_length=HP, fmin=librosa.midi_to_hz(28), n_bins=84))
    C = np.log1p(20 * C / np.median(C[C > 0])); C = (C - C.mean(1, keepdims=True)) / (C.std(1, keepdims=True) + 1e-6)
    n = C.shape[1]; cum = np.concatenate([np.zeros((84, 1)), np.cumsum(C, 1)], 1)
    on = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HP, n_fft=1024, fmin=300)
    on = np.log1p(np.maximum(on, 0)); on = (on - on.mean()) / on.std()
    at = lambda t, l: float(np.mean(on[np.clip(np.round(t / H).astype(int) + l, 0, len(on) - 1)]))
    L = np.arange(int(-4 / H), int(4 / H) + 1); s = None
    for sh in (0, -12, -24):  # the MIDI octave differs between recordings
        x_ = np.zeros(len(L)); w = 0
        for b, e, p in nt:
            k = p + sh - 28
            if 0 <= k < 84:
                x = np.clip(np.round(b / H).astype(int) + L, 0, n); z = np.clip(np.round(e / H).astype(int) + L, 0, n)
                x_ += np.where(z > x, (cum[k, z] - cum[k, x]) / np.maximum(z - x, 1), 0); w += 1
        x_ /= max(w, 1)
        if s is None or x_.max() > s.max():
            s, octv = x_, sh
    t = np.array(sorted({b for b, _, _ in nt})); o = np.array([at(t, l) for l in L]); J = s + 0.5 * o
    j = int(J.argmax()); far = np.abs(L - L[j]) * H > 0.12; w = int(0.06 / H)
    dev = [abs(max(range(-w, w + 1), key=lambda q: at(p, L[j] + q))) * H for p in np.array_split(t, 3)]
    ratio = float(J[j] / J[far].max()); dp = float(abs(L[s.argmax()] - L[j]) * H)
    keep = ratio >= 1.10 and abs(L[j] * H) < 3.8 and dp <= 0.12 and np.median(dev) <= 0.025 and max(dev) <= 0.05
    return tid, {"offset": round(float(L[j] * H), 4), "keep": bool(keep), "ratio": round(ratio, 3), "octave": octv,
                 "pitch_dev": round(dp, 3), "third_dev": [round(d, 3) for d in dev], "onset_score": round(float(o[j]), 2),
                 "onset_score_unshifted": round(at(t, 0), 2), "seconds": round(len(y) / SR, 1)}


if __name__ == "__main__":
    ids = sorted(Path(f).stem for f in glob.glob(str(R / "tech_label/*.tsv")) if (R / "audio" / (Path(f).stem + ".wav")).exists())
    with ProcessPoolExecutor(12) as p:
        D = dict(p.map(one, ids))
    out = ROOT / "data/splits/eg_solo/eg_solo_offsets.json"; out.write_text(json.dumps(D, indent=1))
    K = [k for k in D if D[k]["keep"]]
    print(f"kept {len(K)}/{len(D)}, {sum(D[k]['seconds'] for k in K)/60:.1f} min -> {out}")
    print("dropped", {k: (v["ratio"], v["pitch_dev"], v["third_dev"]) for k, v in D.items() if not v["keep"]})
