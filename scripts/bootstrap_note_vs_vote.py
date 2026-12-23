#!/usr/bin/env python
"""Paired track-level bootstrap: NoteHead (note_or decision) vs baseline + note voting (onset_only).

Both methods are rebuilt from note_cache pickles (scripts/note_cache.py):
  vote     baseline run's frame probabilities -> onset_only voting (analyze_note_voting.vote)
  note_or  NoteHead run's fused output (ipt) + its NoteHead on predicted onset
           segments, note probabilities written to the first ONSET_SPAN frames
For every test chunk and class we count event TP / #ref / #est (same extraction as
metrics_ipt.evaluate_ipt_chunks; chunks are matched independently, so counts add up),
sum them per track, and resample tracks with replacement. The same resampled tracks are
used for every seed, and the statistic is the seed-averaged difference in event MA7
(or Tech99 MA-T).

    python scripts/bootstrap_note_vs_vote.py \
        --pair 2026:runs/huqin/huqin_lrfix/mertech_baseline_s2026:best_e_170:runs/huqin/huqin_lrfix/mertech_baseline_note_s2026:best_e_270 \
        [--pair ...] --split test --n 10000 --out experiments/analysis/bootstrap_note_vs_vote_huqin.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "function"))

from combo_note_vote_mert import vote_vec  # noqa: E402
import note_decode_exp as nd  # noqa: E402  (cache / NoteHead helpers)
from analyze_note_voting import onset_starts, vote  # noqa: E402
import metrics_ipt  # noqa: E402
from metrics_ipt import evaluate_notes, events_from_shared_onset, onset_for_class_event_extraction  # noqa: E402

ON_TH, FR_TH, TOL = 0.5, 0.5, 0.05


def chunk_counts(p, y, onset, y_on):
    """Per-class [tp, n_ref, n_est] for one chunk, as in evaluate_ipt_chunks."""
    C = p.shape[0]
    out = np.zeros((C, 3), np.int64)
    po, to = onset.astype(np.float32)[None], y_on.astype(np.float32)[None]
    p, y = p.astype(np.float32), y.astype(np.float32)
    for c in range(C):
        ri, rp = events_from_shared_onset(to, y[c:c + 1], onset_th=ON_TH, frame_th=FR_TH)
        oc = onset_for_class_event_extraction(po, p, None, c, for_estimates=True, tremolo_onset_suppress=False,
                                             tremolo_onset_suppress_pitch_th=0.5, onset_th=ON_TH, frame_th=FR_TH)
        ei, ep = events_from_shared_onset(oc, p[c:c + 1], onset_th=ON_TH, frame_th=FR_TH)
        tp = 0
        if len(ri) and len(ei):
            _, r, _, _ = evaluate_notes(ri, rp, ei, ep, offset_ratio=None, onset_tolerance=TOL, pitch_tolerance=0)
            tp = int(round(r * len(ri)))
        out[c] = (tp, len(ri), len(ei))
    return out


def tech99_track_ids(split, chunks):
    """Tech99 chunks are cut per file in sorted file order (load_data.load, unpadded); check against labels."""
    import torch
    from config import FEATURE_RATE, TIME_LENGTH
    root = ROOT / "datasets" / "Guzheng_Tech99" / "data" / split
    wavs = sorted(root.glob("*.flac")) or sorted(root.glob("*.wav"))
    s = int(FEATURE_RATE * TIME_LENGTH)
    ids = []
    for k, w in enumerate(wavs):
        y = torch.load(w.with_name(w.stem + "_multi9898.pt"))["IPT_label"]
        for i in range(int(np.ceil(y.shape[1] / s))):
            c, seg = chunks[len(ids)]["y"], y[:, i * s:(i + 1) * s]
            t = min(c.shape[1], seg.shape[1])
            assert (c[:, :t] == seg[:, :t]).all(), (split, k, i)
            ids.append(k)
    assert len(ids) == len(chunks), (len(ids), len(chunks))
    return np.array(ids)


def track_ids_of_chunks(split, n_chunks, names, chunks=None):
    if "Normal" not in names:
        return tech99_track_ids(split, chunks)
    from config_huqin import SPLIT_FILE
    from load_data_huqin import load_huqin_tracks
    meta = json.loads((ROOT / SPLIT_FILE).read_text())
    key = {"test": "test_tracks", "validation": "validation_tracks"}[split]
    ids = []
    for k, tid in enumerate(meta[key]):
        ids += [k] * len(load_huqin_tracks([tid], pad_chunks=False)[1])
    assert len(ids) == n_chunks, (len(ids), n_chunks)
    return np.array(ids)


def method_counts(base_run, base_ck, note_run, note_ck, split, same_model=False):
    nc = nd.load_cache(note_run, note_ck, split)
    bc = nc if same_model else nd.load_cache(base_run, base_ck, split)
    names = list(metrics_ipt.IPT_NAMES)
    nh = nd.load_note_head(note_run, note_ck, nc[0]["feat"].shape[1], len(names))
    vote_c, note_c = [], []
    for b, n in zip(bc, nc):
        segs = nd.segs_of(n["onset"].astype(np.float32))
        if same_model:  # vote on the note model's own frame head, as w=0 in combo_note_vote_mert.py
            pf = n["ipt_fr"].astype(np.float32)
            pv = nd.write(n["ipt"].astype(np.float32), segs, [vote_vec(pf, s, e) for s, e in segs], "onset")
        else:
            pv = vote(b["ipt"].astype(np.float32), onset_starts(b["onset"].astype(np.float32), ON_TH), "onset_only", FR_TH)
        vote_c.append(chunk_counts(pv, b["y"], b["onset"], b["y_on"]))
        pn = nd.write(n["ipt"].astype(np.float32), segs, nd.note_probs(nh, n["feat"], segs), "onset")
        note_c.append(chunk_counts(pn, n["y"], n["onset"], n["y_on"]))
    return np.stack(vote_c), np.stack(note_c), names, nc


def sub_ma(cnt, sub):
    tp, nr, ne = cnt[..., 0], cnt[..., 1], cnt[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(nr + ne > 0, 2 * tp / (nr + ne), 0.0)
    return f[..., sub].mean(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", action="append", required=True, help="seed:base_run:base_ckpt:note_run:note_ckpt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--same_model", action="store_true",
                    help="vote on the note_or model's own frame head instead of the baseline run")
    a = ap.parse_args()

    per_seed, V, N = {}, [], []
    tid = None
    for spec in a.pair:
        seed, br, bk, nr, nk = spec.split(":")
        v, n, names, chunks = method_counts(br, bk, nr, nk, a.split, a.same_model)
        if tid is None:
            tid = track_ids_of_chunks(a.split, len(v), names, chunks)
            sub = [names.index(c) for c in (nd.HUQIN_MA7 if "Normal" in names else [x for x in names if x != "tremolo"])]
        T = tid.max() + 1
        vt = np.stack([v[tid == k].sum(0) for k in range(T)])  # [tracks, C, 3]
        nt = np.stack([n[tid == k].sum(0) for k in range(T)])
        V.append(vt); N.append(nt)
        per_seed[seed] = dict(vote=float(sub_ma(vt.sum(0), sub)), note_or=float(sub_ma(nt.sum(0), sub)))
        print(f"s{seed}: vote {100 * per_seed[seed]['vote']:.1f}  note_or {100 * per_seed[seed]['note_or']:.1f}", flush=True)
    V, N = np.stack(V), np.stack(N)  # [seeds, tracks, C, 3]
    T = V.shape[1]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, T, size=(a.n, T))
    w = np.stack([np.bincount(r, minlength=T) for r in idx])  # [n, tracks] multiplicities
    Vb = np.einsum("bt,stcm->bscm", w, V)
    Nb = np.einsum("bt,stcm->bscm", w, N)
    d_seed = sub_ma(Nb, sub) - sub_ma(Vb, sub)  # [n, seeds]
    d = d_seed.mean(1)
    obs = float(np.mean([per_seed[s]["note_or"] - per_seed[s]["vote"] for s in per_seed]))
    res = dict(
        unit="track" if T < len(v) else "chunk", split=a.split, n_tracks=int(T), n_boot=a.n, seeds=list(per_seed), per_seed=per_seed,
        diff_mean_seeds=obs, ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        p_one_sided=float((d <= 0).mean()), p_two_sided=float(min(1.0, 2 * (d <= 0).mean())),
        per_seed_ci95={s: [float(np.percentile(d_seed[:, i], 2.5)), float(np.percentile(d_seed[:, i], 97.5))]
                       for i, s in enumerate(per_seed)},
        per_seed_p_one_sided={s: float((d_seed[:, i] <= 0).mean()) for i, s in enumerate(per_seed)},
        pairs=a.pair,
    )
    print(f"seed-mean diff {100 * obs:+.2f}  95% CI [{100 * res['ci95'][0]:+.2f}, {100 * res['ci95'][1]:+.2f}]"
          f"  p(one-sided) {res['p_one_sided']:.4f}  p(two-sided) {res['p_two_sided']:.4f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print("->", a.out)


if __name__ == "__main__":
    main()
