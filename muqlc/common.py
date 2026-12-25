"""MuQ-LC reproduction (arXiv 2611.37483v1): shared data, model, losses, inference, metrics.

Conventions follow the paper where stated; every assumption is tagged ASSUMPTION
and listed in experiments/muqlc_repro_plan.md.

Frame grid: 25 Hz (MuQ). Frame t covers [t/25, (t+1)/25), time(t) = (t + 1/2) / 25.
Segment: non-overlapping 3 s = 72000 samples @ 24 kHz = 75 frames.
"""
from __future__ import annotations

import csv
import json
import math
import os
import subprocess
from glob import glob
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO / "datasets" / "Guzheng_Tech99"
SR = 24000
FPS = 25
SEG_SEC = 3
SEG_SAMPLES = SR * SEG_SEC  # 72000
SEG_FRAMES = FPS * SEG_SEC  # 75
HOP_SAMPLES = SR // FPS  # 960
# Dataset switch (environment, so that every script in muqlc/ follows it):
#   MUQLC_DATASET = tech99 (default) | huqin | eg (EG-Solo with corrected label offsets; needs MUQLC_SPLIT)
#                   | csvtd (CSV-TD synthetic violin, scripts/prepare_csvtd.py) | goat (GOAT guitar, scripts/prepare_goat.py)
#   MUQLC_SPLIT   = JSON with {train,validation,test}_tracks; default: Tech99 official folders /
#                   data/splits/huqin/huqin_piece_split_s42.json (same split as the MERT HuQin runs)
DATASET = os.environ.get("MUQLC_DATASET", "tech99")
SPLIT_JSON = os.environ.get("MUQLC_SPLIT") or None
if DATASET == "tech99":
    CLASS_NAMES = ["vibrato", "plucks", "UP", "DP", "glissando", "tremolo", "PN"]
    SUB_CLASSES, SUB_NAME = [c for c in CLASS_NAMES if c != "tremolo"], "MA-T"
elif DATASET == "huqin":
    CLASS_NAMES = ["Normal", "Vibrato", "UPort", "DPort", "Trill", "DTG", "Tremolo", "Pizz", "DianG", "PaoG"]
    SUB_CLASSES, SUB_NAME = CLASS_NAMES[:7], "MA7"  # classes with >= 10 test events
    SPLIT_JSON = SPLIT_JSON or str(REPO / "data" / "splits" / "huqin" / "huqin_piece_split_s42.json")
elif DATASET == "eg":
    CLASS_NAMES = ["normal", "slide", "bend", "trill", "mute", "pull", "harmonic", "hammer", "tap"]
    # >= 50 events and >= 10 of the 49 recordings (leaves out harmonic 19 / 5 and tap 33 / 2)
    SUB_CLASSES, SUB_NAME = ["normal", "slide", "bend", "trill", "mute", "pull", "hammer"], "MA7"
    assert SPLIT_JSON, "EG-Solo needs MUQLC_SPLIT"
elif DATASET == "csvtd":
    CLASS_NAMES = ["bowed", "slur", "portamento", "harmonic", "pizzicato", "ricochet", "spiccato", "staccato", "trill", "tremolo"]
    SUB_CLASSES, SUB_NAME = CLASS_NAMES, "MA10"  # every class has enough events; same value as MA
    SPLIT_JSON = SPLIT_JSON or str(REPO / "data" / "splits" / "csvtd" / "split_s42.json")
elif DATASET == "goat":
    CLASS_NAMES = ["normal", "dead", "palm_mute", "slide", "bend", "pull", "hammer", "vibrato", "harmonic"]
    SUB_CLASSES, SUB_NAME = CLASS_NAMES[:8], "MA8"  # harmonic is left out: few events, 7 recordings (counted before training)
    SPLIT_JSON = SPLIT_JSON or str(REPO / "data" / "splits" / "goat" / "split_s42.json")
else:
    raise ValueError(DATASET)
NUM_CLASSES = len(CLASS_NAMES)


def sub_ma(m) -> float:
    """Macro F1 over SUB_CLASSES (Tech99 MA-T, HuQin MA7)."""
    return float(np.mean([m["per_class_f1"][c] for c in SUB_CLASSES]))


TECHNIQUE = {
    "chanyin": 0, "boxian": 1, "shanghua": 2, "xiahua": 3,
    "huazhi": 4, "guazou": 4, "lianmo": 4, "liantuo": 4,
    "yaozhi": 5, "dianyin": 6,
}
MUQ_ID = "OpenMuQ/MuQ-large-msd-iter"


# ----------------------------------------------------------------------------- data

def load_events(csv_path: str) -> list[tuple[float, float, int]]:
    out = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            out.append((float(row["onset_time"]), float(row["offset_time"]), TECHNIQUE[row["IPT"]]))
    return out


def frame_labels(events, n_frames: int) -> np.ndarray:
    """[n_frames, 7] activity. Same rounding rule as the MERTech loader, at 25 Hz.
    ASSUMPTION: paper does not state its interval-to-frame rule."""
    y = np.zeros((n_frames, NUM_CLASSES), dtype=np.float32)
    for on, off, c in events:
        a, b = int(round(on * FPS)), min(n_frames, int(round(off * FPS)))
        y[a:b, c] = 1.0
    return y


def onset_events(events) -> list[tuple[float, int]]:
    """(onset_time, class), same-class duplicates within 1 ms merged."""
    evs = sorted((on, c) for on, _, c in events)
    out: list[tuple[float, int]] = []
    for t, c in evs:
        if any(c2 == c and abs(t - t2) <= 1e-3 for t2, c2 in out[-8:]):
            continue
        out.append((t, c))
    return out


class Recording:
    """One Tech99 recording: 24 kHz waveform (from the repo's cached resample),
    25 Hz labels, and its sequence of 3 s segments."""

    def __init__(self, audio_path: str, csv_path: str):
        self.id = Path(audio_path).stem
        cache = audio_path.rsplit(".", 1)[0] + "_multi9898.pt"
        if os.path.exists(cache):  # repo loader cache: librosa 44.1k -> torchaudio Resample 24k
            wav = torch.load(cache, weights_only=False)["feature"]
            wav = wav.numpy() if torch.is_tensor(wav) else np.asarray(wav)
        else:
            import librosa
            import torchaudio.transforms as T
            y, _ = librosa.load(audio_path, sr=44100)
            wav = T.Resample(44100, SR)(torch.from_numpy(y)).numpy()
        self._set_wav(wav)
        self._finish(load_events(csv_path))

    def _set_wav(self, wav):
        self.wav = wav.astype(np.float32)
        self.n_samples = len(self.wav)
        self.n_frames = int(math.ceil(self.n_samples / HOP_SAMPLES))
        self.n_segs = int(math.ceil(self.n_samples / SEG_SAMPLES))

    def _finish(self, events):
        self.events = events
        self.y = frame_labels(self.events, self.n_segs * SEG_FRAMES)
        self.valid = np.zeros(self.n_segs * SEG_FRAMES, dtype=bool)
        self.valid[: self.n_frames] = True
        self.onsets = onset_events(self.events)

    def seg_audio(self, j: int) -> np.ndarray:
        a = self.wav[j * SEG_SAMPLES:(j + 1) * SEG_SAMPLES]
        if len(a) < SEG_SAMPLES:
            a = np.pad(a, (0, SEG_SAMPLES - len(a)))
        return a

    def seg_valid_sec(self, j: int) -> float:
        return min(SEG_SAMPLES, self.n_samples - j * SEG_SAMPLES) / SR


class HuqinRecording(Recording):
    """One CCOM-HuQin excerpt: cached 24 kHz waveform and PT.csv notes (function/load_data_huqin.py)."""

    def __init__(self, track_id: str):
        import sys
        if str(REPO / "function") not in sys.path:
            sys.path.append(str(REPO / "function"))
        from config_huqin import huqin_class
        from load_data_huqin import EXCERPTS_DIR, load_track, read_pt_rows
        self.id = track_id
        wav, self.tech75, _, self.onset75 = load_track(track_id)
        self._set_wav(wav)
        end = self.n_samples / SR
        ev = []
        for r in read_pt_rows(EXCERPTS_DIR / f"{track_id}-PT.csv"):
            on, dur = float(r["onset"]), float(r["duration"])
            if on < end:  # at least one 25 Hz frame, like the MERT loader does at 75 Hz
                ev.append((on, on + max(dur, 1.0 / FPS), huqin_class(r)))
        self._finish(ev)


class EGSoloRecording(Recording):
    """One EG-Solo clip: 24 kHz mono mix, technique events shifted by the per-recording offset (scripts/align_eg_solo.py)."""

    def __init__(self, tid: str, offset: float, root=REPO / "datasets" / "EG_Solo"):
        import librosa
        self.id = tid
        wav, _ = librosa.load(root / "audio" / f"{tid}.wav", sr=SR, mono=True)
        self._set_wav(wav)
        end, ev = self.n_samples / SR, []
        with open(root / "tech_label" / f"{tid}.tsv") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                on, off = float(r["start"]) + offset, float(r["end"]) + offset
                if 0 <= on < end and off > on:  # notes shifted outside the clip are dropped
                    ev.append((on, max(off, on + 1.0 / FPS), int(float(r["technique"]))))
        self._finish(ev)


# CSV-TD keyswitch -> class: sustain (36) and legato_bow (48) are both plain bowed notes; the two trills are merged
CSVTD_KS = {36: "bowed", 48: "bowed", 49: "slur", 50: "portamento", 44: "harmonic", 43: "pizzicato", 42: "ricochet",
            41: "spiccato", 40: "staccato", 38: "trill", 39: "trill", 37: "tremolo"}


class CSVTDRecording(Recording):
    """One CSV-TD file: 24 kHz mono mix of the rendered violin, one technique per MIDI note."""

    def __init__(self, tid: str, notes):
        import librosa
        self.id = tid
        wav, _ = librosa.load(REPO / "datasets" / "CSV_TD" / (tid.replace("/", "_audio/", 1) + ".wav"), sr=SR, mono=True)
        self._set_wav(wav)
        end = self.n_samples / SR
        self._finish([(on, max(off, on + 1.0 / FPS), CLASS_NAMES.index(CSVTD_KS[k])) for on, off, k in notes if on < end])


def load_split(split: str) -> list[Recording]:
    if DATASET == "csvtd":
        notes = json.loads((REPO / "datasets" / "CSV_TD" / "notes_s42.json").read_text())
        return [CSVTDRecording(t, notes[t]) for t in json.loads(Path(SPLIT_JSON).read_text())[f"{split}_tracks"]]
    if DATASET == "goat":  # scripts/prepare_goat.py, EG-Solo layout
        return [EGSoloRecording(t, 0.0, REPO / "datasets" / "GOAT" / "eg") for t in json.loads(Path(SPLIT_JSON).read_text())[f"{split}_tracks"]]
    if DATASET == "eg":
        off = json.loads((REPO / "data/splits/eg_solo/eg_solo_offsets.json").read_text())
        return [EGSoloRecording(t, off[t]["offset"]) for t in json.loads(Path(SPLIT_JSON).read_text())[f"{split}_tracks"]]
    if DATASET == "huqin":
        return [HuqinRecording(t) for t in json.loads(Path(SPLIT_JSON).read_text())[f"{split}_tracks"]]
    if SPLIT_JSON:  # custom Tech99 split (cross-validation): files stay in their official folders
        out = []
        for t in json.loads(Path(SPLIT_JSON).read_text())[f"{split}_tracks"]:
            w = glob(str(DATA_ROOT / "data" / "*" / f"{t}.flac")); c = glob(str(DATA_ROOT / "labels" / "*" / f"{t}.csv"))
            assert len(w) == len(c) == 1, t
            out.append(Recording(w[0], c[0]))
        return out
    wavs = sorted(glob(str(DATA_ROOT / "data" / split / "*.flac")))
    csvs = sorted(glob(str(DATA_ROOT / "labels" / split / "*.csv")))
    assert len(wavs) == len(csvs) and wavs, split
    for w, c in zip(wavs, csvs):
        assert Path(w).stem == Path(c).stem, (w, c)
    return [Recording(w, c) for w, c in zip(wavs, csvs)]


def make_groups(recs, K: int) -> list[tuple[int, int, int]]:
    """Consecutive non-overlapping groups of K segments, never crossing recordings.
    A short residual group keeps its real segment count. Returns (rec_idx, seg_start, n_seg)."""
    out = []
    for ri, r in enumerate(recs):
        for s in range(0, r.n_segs, K):
            out.append((ri, s, min(K, r.n_segs - s)))
    return out


def window_batch(recs, items):
    """items: list of (rec_idx, seg_start, n_seg) with equal n_seg.
    Returns audio [B, n_seg, 72000], labels [B, n_seg*75, 7], valid [B, n_seg*75], valid_sec [B, n_seg]."""
    aud, ys, vs, secs = [], [], [], []
    for ri, s, n in items:
        r = recs[ri]
        aud.append(np.stack([r.seg_audio(j) for j in range(s, s + n)]))
        sl = slice(s * SEG_FRAMES, (s + n) * SEG_FRAMES)
        ys.append(r.y[sl]); vs.append(r.valid[sl])
        secs.append([r.seg_valid_sec(j) for j in range(s, s + n)])
    return (torch.from_numpy(np.stack(aud)), torch.from_numpy(np.stack(ys)),
            torch.from_numpy(np.stack(vs)), torch.tensor(secs, dtype=torch.float32))


# ----------------------------------------------------------------------------- model

class ActivityHead(nn.Module):
    """Sec. 3.2: LN -> Conv1d(k3,1024->128) -> GELU+Drop -> Conv1d(k3,128->128) -> LN -> GELU+Drop -> Conv1d(k1,128->7)."""

    def __init__(self, dim=1024, hid=128, n_out=NUM_CLASSES, p=0.15):
        super().__init__()
        self.ln_in = nn.LayerNorm(dim)
        self.c1 = nn.Conv1d(dim, hid, 3, padding=1)
        self.c2 = nn.Conv1d(hid, hid, 3, padding=1)
        self.ln2 = nn.LayerNorm(hid)
        self.out = nn.Conv1d(hid, n_out, 1)
        self.drop = nn.Dropout(p)

    def forward(self, h):  # [N, T, D] -> [N, T, C]
        x = self.ln_in(h).transpose(1, 2)
        x = self.drop(F.gelu(self.c1(x)))
        x = self.c2(x)
        x = self.drop(F.gelu(self.ln2(x.transpose(1, 2)).transpose(1, 2)))
        return self.out(x).transpose(1, 2)


class MuQLC(nn.Module):
    """Frozen MuQ frontend (mel + conv subsampling + positional module) applied per
    3 s segment, H0 concatenated over K segments (Eq. 11), adapted 12 Conformer
    blocks + final norm, head applied per 75-frame slice (Eq. 13)."""

    def __init__(self, muq=None):
        super().__init__()
        if muq is None:
            from muq import MuQ
            muq = MuQ.from_pretrained(MUQ_ID)
        self.m = muq.model
        self.head = ActivityHead()
        for p in self.m.parameters():
            p.requires_grad = False
        for p in list(self.m.conformer.layers.parameters()) + list(self.m.conformer.layer_norm.parameters()):
            p.requires_grad = True

    def encoder_params(self):
        return [p for p in self.m.conformer.parameters() if p.requires_grad]

    def frontend(self, audio):  # [B, K, 72000] -> H0 [B, K*75, 1024]
        B, K, S = audio.shape
        x = audio.reshape(B * K, S).float()
        with torch.no_grad():
            feats = self.m.normalize(self.m.preprocessing(x, features=["melspec_2048"]))
            h0 = self.m.conv(feats["melspec_2048"])
        assert h0.shape[1] == SEG_FRAMES, h0.shape
        return h0.reshape(B, K * SEG_FRAMES, -1)

    def encode(self, audio, valid=None):  # -> H12 [B, K*75, 1024]
        h0 = self.frontend(audio)
        mask = None
        if valid is not None and not bool(valid.all()):
            mask = valid.to(h0.device).bool()
            h0 = h0.clone()
        out = self.m.conformer(h0, attention_mask=mask, output_hidden_states=False)
        return out["last_hidden_state"]

    def readout(self, h):  # per-slice head (Eq. 13)
        B, T, D = h.shape
        K = T // SEG_FRAMES
        z = self.head(h.reshape(B * K, SEG_FRAMES, D))
        return z.reshape(B, T, -1)

    def forward(self, audio, valid=None):
        return self.readout(self.encode(audio, valid))


class OnsetHead(nn.Module):
    """Sec. 3.5: 1024->128, GroupNorm+GELU, 4 depthwise-separable dilated residual blocks (1,2,4,8), 128->1.
    ASSUMPTION (from appendix summary, unverified): GroupNorm(8) and dropout 0.15 inside blocks, kernel 3."""

    def __init__(self, dim=1024, hid=128, p=0.15):
        super().__init__()
        self.inp = nn.Conv1d(dim, hid, 1)
        self.gn = nn.GroupNorm(8, hid)
        self.blocks = nn.ModuleList()
        for d in (1, 2, 4, 8):
            self.blocks.append(nn.ModuleDict(dict(
                dw=nn.Conv1d(hid, hid, 3, padding=d, dilation=d, groups=hid),
                pw=nn.Conv1d(hid, hid, 1), gn=nn.GroupNorm(8, hid), drop=nn.Dropout(p))))
        self.out = nn.Conv1d(hid, 1, 1)

    def forward(self, h):  # [B, T, D] -> [B, T]
        x = F.gelu(self.gn(self.inp(h.transpose(1, 2))))
        for b in self.blocks:
            x = x + b["drop"](F.gelu(b["gn"](b["pw"](b["dw"](x)))))
        return self.out(x).squeeze(1)


# ----------------------------------------------------------------------------- losses

def wbce(z, y, a):
    """Eq. 3: -a*y*log s(z) - (1-y)*log(1-s(z))."""
    return -(a * y * F.logsigmoid(z) + (1 - y) * F.logsigmoid(-z))


def pos_weights(recs) -> dict:
    """Eq. 6 on training data: a_c = clip(sqrt((N - N_c)/max(N_c,1)), 1, 8), for frame and clip level."""
    fr = np.concatenate([r.y[r.valid] for r in recs])
    nf = fr.shape[0]; nfc = fr.sum(0)
    cl = []
    for r in recs:
        for j in range(r.n_segs):
            sl = slice(j * SEG_FRAMES, (j + 1) * SEG_FRAMES)
            dur = r.y[sl][r.valid[sl]].sum(0) / FPS
            cl.append(dur >= max(0.05, 0.01 * r.seg_valid_sec(j)))
    cl = np.array(cl, dtype=np.float64)
    nc = cl.shape[0]; ncc = cl.sum(0)
    f = lambda N, Nc: np.clip(np.sqrt((N - Nc) / np.maximum(Nc, 1)), 1, 8)
    return {"frame": f(nf, nfc).tolist(), "clip": f(nc, ncc).tolist(),
            "frame_counts": nfc.tolist(), "clip_counts": ncc.tolist()}


def activity_loss(z, y, valid, valid_sec, a_frame, a_clip):
    """Eq. 7-9: L_f + 0.25 L_c. z,y: [B,T,7]; valid [B,T]; valid_sec [B,K]."""
    v = valid.float().unsqueeze(-1)
    lf = (wbce(z, y, a_frame) * v).sum() / (NUM_CLASSES * v.sum().clamp(min=1))
    B, T, C = z.shape
    K = T // SEG_FRAMES
    zs = z.reshape(B, K, SEG_FRAMES, C); ys = y.reshape(B, K, SEG_FRAMES, C)
    vs = valid.reshape(B, K, SEG_FRAMES, 1).float()
    zmax = zs.masked_fill(vs == 0, -1e4).max(2).values
    zmean = (zs * vs).sum(2) / vs.sum(2).clamp(min=1)
    xi = 0.65 * zmax + 0.35 * zmean  # Eq. 4
    dur = (ys * vs).sum(2) / FPS
    thr = torch.clamp(0.01 * valid_sec, min=0.05).unsqueeze(-1)
    l = (dur >= thr).float()  # Eq. 5
    segv = (vs.sum(2) > 0).float()  # [B,K,1]
    lc = (wbce(xi, l, a_clip) * segv).sum() / (NUM_CLASSES * segv.sum().clamp(min=1))
    return lf + 0.25 * lc, lf.detach(), lc.detach()


def onset_target(onsets, n_frames) -> np.ndarray:
    """Eq. 15: Gaussian (sigma=0.9 frames) around alpha_e = 25*tau_e - 1/2, support +-3.5 frames, max over events."""
    q = np.zeros(n_frames, dtype=np.float32)
    cls = np.full(n_frames, -1, dtype=np.int64)
    best = np.zeros(n_frames, dtype=np.float32)
    for tau, c in onsets:
        al = FPS * tau - 0.5
        lo, hi = max(0, math.floor(al - 3.5)), min(n_frames - 1, math.ceil(al + 3.5))
        for t in range(lo, hi + 1):
            g = math.exp(-((t - al) ** 2) / (2 * 0.81))
            if g > q[t]:
                q[t] = g
    return q


def onset_rarity(onsets, n_frames, rho_c) -> np.ndarray:
    """rho_nu: max(1, weights of classes whose support covers frame nu).
    ASSUMPTION (appendix summary): rho_c = clip(sqrt(median_count / n_c), 1, 8)."""
    rho = np.ones(n_frames, dtype=np.float32)
    for tau, c in onsets:
        al = FPS * tau - 0.5
        lo, hi = max(0, math.floor(al - 3.5)), min(n_frames - 1, math.ceil(al + 3.5))
        rho[lo:hi + 1] = np.maximum(rho[lo:hi + 1], rho_c[c])
    return rho


def onset_loss(u, q, rho, v):
    """Eq. 16: rarity-weighted BCE + 0.1 * soft Dice. All [B,T]."""
    v = v.float()
    w = 1 + q * (12 * rho - 1)
    bce = (v * w * wbce(u, q, 1.0)).sum() / v.sum().clamp(min=1)
    r = torch.sigmoid(u)
    dice = 1 - (2 * (v * r * q).sum() + 1) / ((v * (r + q)).sum() + 1)
    return bce + 0.1 * dice


# ----------------------------------------------------------------------------- inference

def window_starts(n_segs: int, K: int, stride: int | None):
    """Non-overlapping (stride=None) or overlapping windows over a recording's segments.
    Overlap: stride in segments, plus a final shifted window covering the chain end."""
    if n_segs <= K:
        return [(0, n_segs)]
    if stride is None:
        return [(s, min(K, n_segs - s)) for s in range(0, n_segs, K)]
    starts = list(range(0, n_segs - K + 1, stride))
    if starts[-1] + K < n_segs:
        starts.append(n_segs - K)
    return [(s, K) for s in starts]


@torch.no_grad()
def predict_recording(model, rec, K, stride=None, device="cuda", return_hidden=False):
    """Eq. 14: average logits over covering windows, then sigmoid. Returns probs [n_frames,7]
    (valid frames only) and optionally per-window last hidden states."""
    T = rec.n_segs * SEG_FRAMES
    acc = np.zeros((T, NUM_CLASSES), dtype=np.float64)
    cnt = np.zeros(T, dtype=np.float64)
    hid = []
    for s, n in window_starts(rec.n_segs, K, stride):
        aud, _, val, _ = window_batch([rec], [(0, s, n)])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.encode(aud.to(device), val.to(device))
            z = model.readout(h)
        z = z.float()[0].cpu().numpy()
        vv = val[0].numpy()
        sl = slice(s * SEG_FRAMES, (s + n) * SEG_FRAMES)
        acc[sl][vv] += z[vv]; cnt[sl][vv] += 1
        if return_hidden:
            hid.append((s, n, h.float()[0].cpu()))
    p = np.zeros_like(acc)
    m = cnt > 0
    p[m] = 1 / (1 + np.exp(-acc[m] / cnt[m, None]))
    p = p[: rec.n_frames]
    return (p, hid) if return_hidden else p


# ----------------------------------------------------------------------------- metrics

def frame_f1(preds, labels, th=0.5):
    """Pooled counts across recordings; class F1 = 2TP/(2TP+FP+FN), 0 if denom 0."""
    tp = np.zeros(NUM_CLASSES); fp = np.zeros(NUM_CLASSES); fn = np.zeros(NUM_CLASSES)
    for p, y in zip(preds, labels):
        b = p >= th; y = y > 0.5
        tp += (b & y).sum(0); fp += (b & ~y).sum(0); fn += (~b & y).sum(0)
    d = 2 * tp + fp + fn
    pc = np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)
    dm = 2 * tp.sum() + fp.sum() + fn.sum()
    return {"micro_f1": float(2 * tp.sum() / dm) if dm else 0.0, "macro_f1": float(pc.mean()),
            "per_class_f1": dict(zip(CLASS_NAMES, pc.tolist()))}


def match_count(ref_t, est_t, tol=0.05):
    """One-to-one matching within tolerance (max bipartite, mir_eval)."""
    if len(ref_t) == 0 or len(est_t) == 0:
        return 0
    import mir_eval
    return len(mir_eval.util.match_events(np.asarray(ref_t), np.asarray(est_t), tol))


def event_f1(refs, ests, tol=0.05):
    """refs/ests: per recording list of (time, class). Same recording+class, |dt|<=50 ms, one-to-one."""
    tp = np.zeros(NUM_CLASSES); nr = np.zeros(NUM_CLASSES); ne = np.zeros(NUM_CLASSES)
    for R, E in zip(refs, ests):
        for c in range(NUM_CLASSES):
            rt = sorted(t for t, k in R if k == c); et = sorted(t for t, k in E if k == c)
            nr[c] += len(rt); ne[c] += len(et); tp[c] += match_count(rt, et, tol)
    d = nr + ne
    pc = np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)
    return {"micro_f1": float(2 * tp.sum() / max(d.sum(), 1)), "macro_f1": float(pc.mean()),
            "micro_precision": float(tp.sum() / max(ne.sum(), 1)), "micro_recall": float(tp.sum() / max(nr.sum(), 1)),
            "per_class_f1": dict(zip(CLASS_NAMES, pc.tolist())),
            "n_ref": dict(zip(CLASS_NAMES, nr.astype(int).tolist())),
            "n_est": dict(zip(CLASS_NAMES, ne.astype(int).tolist()))}


# ----------------------------------------------------------------------------- run bookkeeping

def save_meta(run_dir: Path, args: dict):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "meta").mkdir(exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(args, indent=2))
    g = lambda *c: subprocess.run(c, cwd=REPO, capture_output=True, text=True).stdout
    (run_dir / "meta" / "git.txt").write_text(
        g("git", "rev-parse", "HEAD") + g("git", "status", "--short"))
    (run_dir / "meta" / "git.diff").write_text(g("git", "diff", "HEAD"))
    (run_dir / "meta" / "env.txt").write_text(
        f"torch {torch.__version__}\n" + g(os.sys.executable, "-m", "pip", "freeze"))
    (run_dir / "meta" / "hardware.txt").write_text(
        g("nvidia-smi") + g("hostname"))


def write_status(run_dir: Path, **kw):
    import time
    kw["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    tmp = run_dir / "status.json.tmp"
    tmp.write_text(json.dumps(kw, indent=2))
    os.replace(tmp, run_dir / "status.json")


def log_jsonl(run_dir: Path, rec: dict):
    import time
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}
    with open(run_dir / "logs" / "metrics.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
