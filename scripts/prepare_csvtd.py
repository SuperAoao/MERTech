#!/usr/bin/env python3
"""CSV-TD (synthetic violin, huggingface.co/datasets/User-tian/CSV-TD): fixed subset and download.

Written before any training. Technique labels were looked at only as counts per split (class list and choice of the test set);
which files are drawn depends on file names, the seed and the melody check below.
  - The official test split has only 7 of the 12 techniques (no tremolo, harmonic, ricochet, portamento, legato_bow), so it is not
    used: train 500 / validation 100 / test 300 files are all drawn from the official train split (seed 42).
  - One file per MID-FiLD id (original line before closest / highest extractions, then name order).
  - Melodies are compared by pitch intervals (transposition invariant): a candidate that shares more than half of its interval
    6-grams with an accepted file, or has the same interval sequence, is skipped, so no melody is in two splits.
Onset latency: the sampled violin sounds later than the MIDI note, by a constant that depends on the articulation (slur 100 ms,
pizzicato 15 ms). The constant per (keyswitch, connected to the previous note?, previous note short / long) is the peak of the mean
onset-strength curve over TRAIN notes; it is added to the labels of all splits. No model output is involved.
  <env with mido, librosa>/python scripts/prepare_csvtd.py   # split_s42.json, datasets/CSV_TD/notes_s42.json, missing files
"""
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import mido
import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "datasets" / "CSV_TD"
URL = "https://huggingface.co/datasets/User-tian/CSV-TD/resolve/main/"
OUT = REPO / "data" / "splits" / "csvtd" / "split_s42.json"


def one_per_id(split):
    best = {}
    for line in open(ROOT / f"{split}_audio" / "metadata.jsonl"):
        m = json.loads(line)
        key = (m["selection"] is not None, m["file_name"])
        if m["midfild_id"] not in best or key < best[m["midfild_id"]]:
            best[m["midfild_id"]] = key
    return [f"{split}/{best[i][1][:-4]}" for i in sorted(best)]


def fetch(rel):
    p = ROOT / rel
    if p.exists() and p.stat().st_size:
        return True
    for k in range(4):
        try:
            tmp = p.with_name(p.name + ".part")
            with urllib.request.urlopen(URL + rel, timeout=60) as r:
                n = int(r.headers.get("Content-Length") or 0); b = r.read()
            assert not n or len(b) == n
            tmp.write_bytes(b); tmp.replace(p)
            return True
        except Exception as e:
            err = e; time.sleep(5 * (k + 1))
    print("FAILED", rel, err, file=sys.stderr)
    return False


def notes(track):
    """[[onset, offset, keyswitch]] of one file; the keyswitch (<= 50, ks_config.yaml) before each note is its technique."""
    t, on, out, ks = 0.0, {}, [], []
    for m in mido.MidiFile(ROOT / f"{track}.mid"):
        t += m.time
        hit = m.type == "note_on" and m.velocity > 0
        if hit and m.note <= 50:
            ks.append((t, m.note))
        elif hit:
            on.setdefault(m.note, []).append(t)
        elif m.type in ("note_on", "note_off") and on.get(m.note):
            out.append((on[m.note].pop(0), t))
    out.sort(); ks.sort()
    assert len(out) == len(ks) and all(-1e-6 <= a - k <= 0.02 for (a, _), (k, _) in zip(out, ks)), track
    return [[round(a, 6), round(b, 6), k] for (a, b), (_, k) in zip(out, ks)]


SHORT = {40, 41, 42, 43}  # staccato, spiccato, ricochet, pizzicato
BACK, FWD = 10, 50  # onset-strength window around the MIDI onset, 5 ms steps


def contexts(ns):
    """Latency group of every note: (keyswitch, "sep") or (keyswitch, "conn", previous note short?)."""
    out = []
    for i, (on, _, k) in enumerate(ns):
        conn = i > 0 and on - ns[i - 1][1] < 0.03
        out.append(f"{k}/conn/{'short' if ns[i - 1][2] in SHORT else 'long'}" if conn else f"{k}/sep")
    return out


def onset_curves(track):
    import librosa
    y, _ = librosa.load(ROOT / (track.replace("/", "_audio/", 1) + ".wav"), sr=24000)
    o = librosa.onset.onset_strength(y=y, sr=24000, hop_length=120, n_fft=1024, lag=2, center=True)
    o = o / (o.std() + 1e-9)
    ns = notes(track)
    at = [int(round(on * 200)) for on, _, _ in ns]
    return [(g, o[i - BACK:i + FWD]) for g, i in zip(contexts(ns), at) if i >= BACK and i + FWD <= len(o)]


def latency(tracks):
    """{group: [seconds, n]}; groups with < 30 train notes use all notes of that keyswitch."""
    with ProcessPoolExecutor(6) as ex:
        rows = [x for f in ex.map(onset_curves, tracks, chunksize=4) for x in f]
    peak = lambda v: (int(np.mean(v, 0).argmax()) - BACK) * 0.005
    by = {}
    for g, c in rows:
        by.setdefault(g, []).append(c); by.setdefault(g.split("/")[0], []).append(c)
    return {g: [round(peak(v if len(v) >= 30 else by[g.split("/")[0]]), 3), len(v)] for g, v in sorted(by.items())}


def shift(ns, lat):
    """Notes moved to the sounding onset; a connected note ends where the next one now starts."""
    d = [lat.get(g, lat[g.split("/")[0]])[0] for g in contexts(ns)]
    out = [[round(on + x, 6), off, k] for (on, off, k), x in zip(ns, d)]
    for i in range(len(out)):
        if i + 1 < len(ns) and ns[i + 1][0] - ns[i][1] < 0.03:
            out[i][1] = max(out[i + 1][0], out[i][0] + 0.04)
        else:
            out[i][1] = max(ns[i][1], out[i][0] + 0.04)
    return out


def intervals(track):
    t, on = 0.0, []
    for m in mido.MidiFile(ROOT / f"{track}.mid"):
        t += m.time
        if m.type == "note_on" and m.velocity > 0 and m.note > 50:  # <= 50: technique keyswitches
            on.append((t, m.note))
    p = [n for _, n in sorted(on)]
    return tuple(b - a for a, b in zip(p, p[1:]))


def main():
    cand = random.Random(42).sample(one_per_id("train"), 1300)
    with ThreadPoolExecutor(8) as ex:
        assert all(ex.map(fetch, [f"{t}.mid" for t in cand]))
    keep, seen, grams, skipped = [], set(), set(), 0
    for t in cand:
        iv = intervals(t)
        g = {iv[i:i + 6] for i in range(len(iv) - 5)}
        if len(iv) < 3 or iv in seen or (g and len(g & grams) > 0.5 * len(g)):
            skipped += 1
            continue
        keep.append(t); seen.add(iv); grams |= g
        if len(keep) == 900:
            break
    assert len(keep) == 900
    sp = {"description": __doc__.strip().splitlines()[0], "seed": 42, "skipped_similar_or_under_4_notes": skipped,
          "train_tracks": sorted(keep[:500]), "validation_tracks": sorted(keep[500:600]), "test_tracks": sorted(keep[600:])}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(sp, indent=1))
    rel = [t.replace("/", "_audio/", 1) + ".wav" for t in keep]
    with ThreadPoolExecutor(8) as ex:
        ok = list(ex.map(fetch, rel))
    print(len(keep), "tracks,", skipped, "skipped;", sum(ok), "of", len(rel), "audio files present")
    assert all(ok)
    lat = latency(sp["train_tracks"])
    sp["onset_latency_s"] = lat
    OUT.write_text(json.dumps(sp, indent=1))
    (ROOT / "notes_s42.json").write_text(json.dumps({t: shift(notes(t), lat) for t in keep}))
    print("latency (s, n):", lat)


if __name__ == "__main__":
    main()
