#!/usr/bin/env python3
"""GOAT electric guitar (Zenodo 15690894, CC BY-NC 4.0, on request): technique events from tabs + fine-aligned MIDI, and a song-disjoint split.

Written before any training; no model output is used. Input: datasets/GOAT/GOAT/{metadata.csv,data/item_*/}. DI audio only.
  1. technique of every tab note (DadaGP) -> note of the quantized MIDI (tick, pitch) -> note of the fine-aligned MIDI (time).
     Tab notes without an aligned note get their time from the time warp of the matched ones.
  2. one event per tab onset (chord = one event): onset = median of its notes, offset = last note end, cut at the next event.
  3. class of an event: dead if most of its strings are dead; else the first of palm_mute, bend, vibrato, hammer / pull
     (previous note on the string has the hammer mark; fret up / down), slide found on a sounding string; else normal.
     Harmonics (125 events, 4 kept recordings) are too few for a class and count as normal.
  4. recordings are kept if >= MIN_COVER of the tab notes are matched and >= MIN_HIT of the events have an audio onset within 50 ms.
  5. split by song group (shared melody, or same tempo marks and bar count): random search, seed 42, most even class shares.
Output: datasets/GOAT/eg/ in the EG-Solo layout (audio, tech_label, note_label), data/splits/goat/split_s42.json, label_quality.json.
  <env with mido, librosa>/python scripts/prepare_goat.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import collections
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mido
import numpy as np

REPO = Path(__file__).resolve().parents[1]
B = REPO / "datasets/GOAT/GOAT/data"
OUT = REPO / "datasets/GOAT/eg"
SPLIT = REPO / "data/splits/goat"
CLASSES = ["normal", "dead", "palm_mute", "slide", "bend", "pull", "hammer", "vibrato"]
MIN_COVER, MIN_HIT = 0.80, 0.70
OPEN = [None, 64, 59, 55, 50, 45, 40, 35]

def tab(item):
    """[tick, string, fret, effects] in file order; ticks at 960 per quarter."""
    t, N, down = 0, [], 0
    for x in (B/item/f'{item}.txt').read_text().split():
        if x.startswith('wait:'): t += int(x[5:])
        elif x.startswith('downtune:'): down = int(x[9:])
        elif ':note:' in x:
            s, f = x.split(':note:')[1].split(':'); N.append([t, int(s[1:]), int(f[1:]), set()])
        elif x.startswith('nfx:'): N[-1][3].add(':'.join(x.split(':')[1:3]))
        elif x.startswith('bfx:'): [n[3].add(x) for n in N[-8:] if n[0] == t]
    return N, down

def midi(p):
    """[onset s, offset s, pitch, onset tick at 960/quarter]"""
    m = mido.MidiFile(p, clip=True); tm = tk = 0; on, out = {}, []
    tempo = 500000
    for x in mido.merge_tracks(m.tracks):
        tm += mido.tick2second(x.time, m.ticks_per_beat, tempo); tk += x.time
        if x.type == 'set_tempo': tempo = x.tempo
        elif x.type == 'note_on' and x.velocity > 0: on.setdefault((x.channel, x.note), []).append((tm, tk*960/m.ticks_per_beat))
        elif x.type in ('note_on', 'note_off') and on.get((x.channel, x.note)):
            a, k = on[(x.channel, x.note)].pop(0); out.append([a, tm, x.note, k])
    return sorted(out)

def tab_to_midi(N, down, M):
    """index of the quantized MIDI note of every untied tab note (same tick within 60, pitch order), or -1"""
    by = collections.defaultdict(list)
    for j, m in enumerate(M): by[m[2]].append(j)
    sh = collections.Counter()
    mt = np.array([m[3] for m in M]); od = np.argsort(mt, kind='stable'); ot = mt[od]
    U = [i for i, n in enumerate(N) if not any(e.startswith('tie') for e in n[3])]
    for i in U[:400]:  # tuning shift per string
        for j in np.where(abs(mt - N[i][0]) < 1)[0]: sh[(N[i][1], M[j][2] - OPEN[N[i][1]] - N[i][2])] += 1
    best = {}
    for (s, d), c in sh.most_common(): best.setdefault(s, d)
    used, out = set(), {}
    pitch = {i: OPEN[N[i][1]] + N[i][2] + best.get(N[i][1], down) for i in U}
    # 1 same pitch, same tick; 2 same pitch, moved by the swing feel (<= 240 ticks); 3 same tick, other pitch (wrong octave, harmonics)
    for tol, same in ((60, True), (240, True), (2, False)):
        for i in U:
            if i in out: continue
            lo, hi = np.searchsorted(ot, [N[i][0]-tol, N[i][0]+tol+1e-6])
            c = [(abs(M[j][3]-N[i][0]), abs(M[j][2]-pitch[i]), j) for j in od[lo:hi] if j not in used and (not same or M[j][2] == pitch[i])]
            if c: j = min(c)[2]; used.add(j); out[i] = j
    return U, out, best

def _dp(w, z, gap):
    """monotone pairing of predicted times w with note times z"""
    n, m = len(w), len(z); cost = np.abs(w[:, None]-z[None]); C = np.zeros((n+1, m+1)); C[:, 0] = gap*np.arange(n+1); C[0] = gap*np.arange(m+1)
    for i in range(n):
        for j in range(m): C[i+1, j+1] = min(C[i, j]+cost[i, j], C[i, j+1]+gap, C[i+1, j]+gap)
    out, i, j = [], n, m
    while i and j:
        if C[i, j] == C[i-1, j-1]+cost[i-1, j-1]: out.append((i-1, j-1)); i -= 1; j -= 1
        elif C[i, j] == C[i-1, j]+gap: i -= 1
        else: j -= 1
    return out

def _warp(pairs, Q, A):
    k = np.array(sorted((Q[i][0], A[j][0]) for i, j in pairs.items())); ux = np.unique(k[:, 0])
    return ux, np.maximum.accumulate(np.array([np.median(k[k[:, 0] == u, 1]) for u in ux]))

def midi_to_aligned(Q, A):
    """index of the aligned note of every quantized note: per pitch, monotone; time warp from the pitches with equal counts,
    or (fewer than 20% of the notes) from the first / last note, refined twice"""
    q, a = collections.defaultdict(list), collections.defaultdict(list)
    for j, m in enumerate(Q): q[m[2]].append(j)
    for j, m in enumerate(A): a[m[2]].append(j)
    eq = {}
    for p in q:
        if len(q[p]) == len(a.get(p, [])): eq.update(zip(q[p], a[p]))
    seed = len(eq) >= max(5, .2*len(Q)); out = dict(eq) if seed else {}
    ux, uy = _warp(eq, Q, A) if seed else (np.array([Q[0][0], Q[-1][0]]), np.array([A[0][0], A[-1][0]]))
    for gap in ((.15,) if seed else (1., .3, .15)):
        new = dict(out) if seed else {}
        for p in q:
            if p not in a or (seed and len(q[p]) == len(a[p])): continue
            for i, j in _dp(np.interp([Q[i][0] for i in q[p]], ux, uy), np.array([A[j][0] for j in a[p]]), gap): new[q[p][i]] = a[p][j]
        if not seed and new: ux, uy = _warp(new, Q, A)
    return new, len(eq)


def events(item):
    """[(onset, offset, class)], [(onset, offset, pitch)], quality numbers"""
    b = B / item / item
    N, down = tab(item); Q, A = midi(f"{b}.mid"), midi(f"{b}_fine_aligned.mid")
    U, m1, _ = tab_to_midi(N, down, Q); m2, _ = midi_to_aligned(Q, A)
    ok = {i: A[m2[m1[i]]] for i in U if i in m1 and m1[i] in m2}
    cover = len(ok) / max(len(U), 1)
    if len(ok) < 10:
        return [], [], cover
    ux, uy = _warp({m1[i]: m2[m1[i]] for i in ok}, Q, A)
    tick = np.array([q[3] for q in Q]); od = np.argsort(tick, kind="stable")
    sec = lambda t: float(np.interp(np.interp(t, tick[od], np.array([q[0] for q in Q])[od]), ux, uy))
    group, last = collections.OrderedDict(), {}
    for i, (t, s, f, e) in enumerate(N):
        prev = last.get(s)
        if any(x.startswith("tie") for x in e):  # held note: its bend / slide / hammer mark belongs to the note it continues
            if prev:
                prev["fx"] |= {x for x in e if not x.startswith("tie")}
            continue
        n = {"i": i, "fret": f, "fx": set(e), "prev": prev}; group.setdefault(t, []).append(n); last[s] = n
    ev = []
    for t, ns in group.items():
        at = [ok[n["i"]] for n in ns if n["i"] in ok]
        on = float(np.median([a[0] for a in at])) if at else sec(t)
        off = max([a[1] for a in at], default=on + 0.1)
        has = lambda n, k: any(x.startswith(k) for x in n["fx"])
        dead = [has(n, "dead") for n in ns]
        if 2 * sum(dead) > len(ns):
            c = "dead"
        else:
            live = [n for n, d in zip(ns, dead) if not d]; c = "normal"
            leg = [n for n in live if n["prev"] and has(n["prev"], "hammer") and n["fret"] != n["prev"]["fret"]]
            for k in ("palm_mute", "bend", "vibrato"):
                if any(has(n, k) for n in live):
                    c = k; break
            else:
                if leg:
                    c = "hammer" if leg[0]["fret"] > leg[0]["prev"]["fret"] else "pull"
                elif any(has(n, "slide") for n in live):
                    c = "slide"
        ev.append([on, off, CLASSES.index(c)])
    ev.sort(); out = []
    for e in ev:  # events closer than 20 ms are one attack
        if out and e[0] - out[-1][0] < 0.02:
            out[-1][1] = max(out[-1][1], e[1]); out[-1][2] = out[-1][2] or e[2]
        else:
            out.append(e)
    for a, n in zip(out, out[1:]):
        a[1] = min(a[1], n[0])
    for a in out:
        a[1] = max(a[1], a[0] + 0.04)
    return out, [(a[0], a[1], a[2]) for a in A], cover


def check(item):
    import librosa
    ev, notes, cover = events(item)
    y, sr = librosa.load(B / item / f"{item}.wav", sr=22050)
    q = {"minutes": len(y) / sr / 60, "events": len(ev), "cover": round(cover, 3), "hit50": 0.0}
    if ev:
        o = librosa.onset.onset_strength(y=y, sr=sr, hop_length=110, n_fft=1024, lag=2)
        on = librosa.onset.onset_detect(onset_envelope=o, sr=sr, hop_length=110, units="time")
        # hammer / pull / slide targets have no clear attack: only plucked events are checked
        t = np.array([e[0] for e in ev if CLASSES[e[2]] not in ("hammer", "pull")])
        d = np.array([on[np.abs(on - x).argmin()] - x for x in t]) if len(on) and len(t) else np.array([9.0])
        r = np.random.default_rng(0).uniform(t.min(), t.max(), 500) if len(t) else np.zeros(1)
        q.update({"hit50": round(float((np.abs(d) <= 0.05).mean()), 3), "median_ms": round(1000 * float(np.median(d)), 1),
              "random50": round(float(np.mean([np.abs(on - x).min() <= 0.05 for x in r])), 3) if len(on) else 0.0})
    return item, ev, notes, q


def song_groups(ids):
    info = {}
    for it in ids:
        L = (B / it / f"{it}.txt").read_text().split(); N, _ = tab(it)
        P = [OPEN[n[1]] + n[2] for n in N if not any(x.startswith("tie") for x in n[3])]; iv = [b - a for a, b in zip(P, P[1:])]
        info[it] = (tuple(x.split(":")[-1] for x in L if x.startswith(("tempo:", "bfx:tempo_change"))), L.count("new_measure"),
                    {tuple(iv[i:i + 8]) for i in range(len(iv) - 7) if len(set(iv[i:i + 8])) >= 4})
    par = {i: i for i in ids}
    def root(x):
        while par[x] != x:
            x = par[x]
        return x
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            A, C = info[a], info[b]; m = min(len(A[2]), len(C[2]))
            if (m >= 8 and len(A[2] & C[2]) > 0.25 * m) or (A[0] == C[0] and abs(A[1] - C[1]) <= 1 and A[1] >= 12):
                par[root(a)] = root(b)
    return [root(i) for i in ids]


def main():
    meta = {r["item"]: r for r in csv.DictReader(open(B.parent / "metadata.csv"))}
    ids = [i for i in meta if all((B / i / f"{i}{s}").exists() for s in (".txt", ".mid", "_fine_aligned.mid", ".wav"))]
    with ProcessPoolExecutor(6) as ex:
        R = {i: (e, n, q) for i, e, n, q in ex.map(check, ids)}
    for i in ids:
        R[i][2]["keep"] = bool(R[i][2]["cover"] >= MIN_COVER and R[i][2]["hit50"] >= MIN_HIT)
    keep = [i for i in ids if R[i][2]["keep"]]
    SPLIT.mkdir(parents=True, exist_ok=True)
    (SPLIT / "label_quality.json").write_text(json.dumps({i: R[i][2] for i in ids}, indent=0))
    print(len(meta), "items,", len(ids), "with aligned MIDI + tab,", len(keep), "kept,", round(sum(R[i][2]["minutes"] for i in keep)), "min")
    h = np.array([R[i][2]["hit50"] for i in ids]); print("hit50 quantiles 5/10/25/50/75:", np.quantile(h, [.05, .1, .25, .5, .75]).round(3), "| kept: event-weighted hit50",
        round(float(np.average([R[i][2]["hit50"] for i in keep], weights=[R[i][2]["events"] for i in keep])), 3), "random", round(float(np.average([R[i][2]["random50"] for i in keep], weights=[R[i][2]["events"] for i in keep])), 3))
    if "--check" in sys.argv:
        print("dropped", [(i, R[i][2]["cover"], R[i][2]["hit50"]) for i in ids if i not in keep]); return
    for s in ("audio", "tech_label", "note_label"):
        (OUT / s).mkdir(parents=True, exist_ok=True)
    for i in keep:
        w = OUT / "audio" / f"{i}.wav"
        if not w.exists():
            w.symlink_to(B / i / f"{i}.wav")
        ev, notes, _ = R[i]
        (OUT / "tech_label" / f"{i}.tsv").write_text("start\tend\ttechnique\n" + "".join(f"{a:.4f}\t{b:.4f}\t{c}\n" for a, b, c in ev))
        (OUT / "note_label" / f"{i}_note.tsv").write_text("start\tend\tnote\n" + "".join(f"{a:.4f}\t{b:.4f}\t{c}\n" for a, b, c in notes))
    g = song_groups(keep); us = sorted(set(g)); X = np.zeros((len(us), len(CLASSES) + 1))
    for i, u in zip(keep, g):
        for _, _, c in R[i][0]:
            X[us.index(u), c] += 1
        X[us.index(u), -1] += R[i][2]["minutes"]
    share = np.array([0.65, 0.10, 0.25]); T = np.maximum(X.sum(0), 1); rng = np.random.default_rng(42); best = (np.inf, None)
    base = np.repeat([0, 1, 2], np.diff(np.round(np.r_[0, np.cumsum(share)] * len(us)).astype(int)))
    for _ in range(60000):
        p = rng.permutation(base); S = np.stack([X[p == k].sum(0) for k in range(3)]) / T
        s = (((S - share[:, None]) / share[:, None]) ** 2).sum()
        if s < best[0]:
            best = (s, p)
    d = {"description": __doc__.splitlines()[0], "seed": 42, "dataset_root": "datasets/GOAT/eg", "classes": CLASSES,
         "min_cover": MIN_COVER, "min_hit50": MIN_HIT, "song_group": dict(zip(keep, g))}
    for k, s in enumerate(("train", "validation", "test")):
        d[f"{s}_tracks"] = [i for i, u in zip(keep, g) if best[1][us.index(u)] == k]
        n = X[best[1] == k].sum(0); print(s, len(d[f"{s}_tracks"]), "recordings", int((best[1] == k).sum()), "songs", round(n[-1], 1), "min", dict(zip(CLASSES, n[:-1].astype(int).tolist())))
    print("recordings per class", {c: sum(any(e[2] == k for e in R[i][0]) for i in keep) for k, c in enumerate(CLASSES)}, "pitch range", min(n[2] for i in keep for n in R[i][1]), max(n[2] for i in keep for n in R[i][1]))
    (SPLIT / "split_s42.json").write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
