"""MuQ-LC decoupled onset head (Sec. 3.5, Eq. 15-17).

Encoder frozen at the adapted 18 s checkpoint (B1 best). Hidden states are cached for
18 s windows with 6 s stride (450 frames / 150 frames). Onset head trained with
Eq. 16 loss; AdamW lr 4e-4, wd 0.007, batch 2, clip 1, max 24 epochs, patience 5
(patience/batch from appendix summary: ASSUMPTION). Selection: validation event macro
F1 with the default decoder; the decoder is then tuned on validation (decode.tune).

The same pass also stores B2 activity probabilities (overlapping 18 s / 6 s inference).

  python muqlc/train_onset.py --b1 runs/guzheng/muqlc_repro/B1_s42/best.pt --out runs/guzheng/muqlc_repro/onset_s42
"""
from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CLASS_NAMES, NUM_CLASSES, SEG_FRAMES, MuQLC, OnsetHead, event_f1, load_split, log_jsonl,
    onset_loss, onset_rarity, onset_target, predict_recording, save_meta, write_status,
)
import decode as D  # noqa: E402

K, STRIDE = 6, 2  # 18 s windows, 6 s stride (in 3 s segments)
WT = K * SEG_FRAMES  # 450


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b1", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--wd", type=float, default=0.007)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--sampling", default="uniform", choices=["uniform", "paper"],
                    help="paper (App. C): windows drawn with weight 1 + 2 I[yaozhi] + 0.7 I[merged] + 0.4 I[dianyin] "
                         "(with replacement: ASSUMPTION), validation at epoch 1, every second epoch and the last one")
    ap.add_argument("--max_recs", type=int, default=0)
    ap.add_argument("--tune_grid", default="full", choices=["full", "small"])
    return ap.parse_args()


def cache_split(model, recs, path: Path):
    """Per recording: B2 activity probs [n_frames,7] and list of (start_frame, n_valid, H[450,1024] fp16)."""
    if path.exists():
        return pickle.load(open(path, "rb"))
    out = []
    for r in recs:
        p, hid = predict_recording(model, r, K, STRIDE, "cuda", return_hidden=True)
        wins = []
        for s, n, h in hid:
            f0 = s * SEG_FRAMES
            nv = min(n * SEG_FRAMES, r.n_frames - f0)
            hh = torch.zeros(WT, h.shape[-1], dtype=torch.float16)
            hh[:nv] = h[:nv].half()
            wins.append((f0, nv, hh))
        out.append({"id": r.id, "p": p.astype(np.float32), "wins": wins})
        print(f"  cached {r.id}: {len(wins)} windows", flush=True)
    pickle.dump(out, open(path, "wb"), protocol=4)
    return out


@torch.no_grad()
def onset_probs(head, cache_rec, n_frames, dev="cuda"):
    """Eq. 17: average sigmoid onset probabilities over valid covering windows."""
    acc = np.zeros(n_frames); cnt = np.zeros(n_frames)
    for f0, nv, h in cache_rec["wins"]:
        u = head(h.float().unsqueeze(0).to(dev))[0].cpu().numpy()
        acc[f0:f0 + nv] += 1 / (1 + np.exp(-u[:nv])); cnt[f0:f0 + nv] += 1
    return np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)


def main():
    a = parse()
    out = Path(a.out); (out / "logs").mkdir(parents=True, exist_ok=True)
    save_meta(out, vars(a))
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda"
    splits = {s: load_split(s) for s in ("train", "validation", "test")}
    if a.max_recs:
        splits = {k: v[: a.max_recs] for k, v in splits.items()}

    model = MuQLC().to(dev).eval()
    model.load_state_dict(torch.load(a.b1, map_location="cpu", weights_only=False)["model"])
    cdir = out / "cache"; cdir.mkdir(exist_ok=True)
    cache = {s: cache_split(model, splits[s], cdir / f"{s}.pkl") for s in splits}
    del model; torch.cuda.empty_cache()

    # rarity weights: rho_c = clip(sqrt(median_count / n_c), 1, 8) (ASSUMPTION, appendix summary)
    n_c = np.zeros(NUM_CLASSES)
    for r in splits["train"]:
        for _, c in r.onsets:
            n_c[c] += 1
    rho_c = np.clip(np.sqrt(np.median(n_c) / np.maximum(n_c, 1)), 1, 8)
    (out / "rarity.json").write_text(json.dumps({"n_c": n_c.tolist(), "rho_c": rho_c.tolist()}, indent=2))

    # training windows
    items, win_w = [], []
    for r, c in zip(splits["train"], cache["train"]):
        q = onset_target(r.onsets, r.n_frames); rho = onset_rarity(r.onsets, r.n_frames, rho_c)
        for f0, nv, h in c["wins"]:
            qq = np.zeros(WT, np.float32); rr = np.ones(WT, np.float32); vv = np.zeros(WT, bool)
            qq[:nv] = q[f0:f0 + nv]; rr[:nv] = rho[f0:f0 + nv]; vv[:nv] = True
            items.append((h, qq, rr, vv))
            cs = {c for t, c in r.onsets if f0 <= int(t * 25) < f0 + nv}
            win_w.append(1 + 2 * (5 in cs) + 0.7 * (4 in cs) + 0.4 * (6 in cs))  # Tech99 class order
    print(f"train windows: {len(items)}  rho_c: {np.round(rho_c, 2).tolist()}", flush=True)

    head = OnsetHead().to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
    va, vc = splits["validation"], cache["validation"]
    refs_v = [r.onsets for r in va]
    best, best_ep, bad = -1.0, -1, 0
    t0 = time.time()
    for ep in range(a.epochs):
        head.train()
        rng = random.Random(a.seed * 1000 + ep); idx = list(range(len(items))); rng.shuffle(idx)
        if a.sampling == "paper":
            idx = rng.choices(range(len(items)), weights=win_w, k=len(items))
        ls = []
        for i in range(0, len(idx), a.bs):
            b = [items[j] for j in idx[i:i + a.bs]]
            h = torch.stack([x[0] for x in b]).float().to(dev)
            q, rho, v = (torch.from_numpy(np.stack([x[k] for x in b])).to(dev) for k in (1, 2, 3))
            loss = onset_loss(head(h), q, rho, v)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step()
            ls.append(loss.item())
        if a.sampling == "paper" and ep % 2 == 0 and ep not in (0, a.epochs - 1):
            continue  # validate at epochs 1, 2, 4, 6, ... (1-based) and the last one
        head.eval()
        r_list = [onset_probs(head, c, r.n_frames) for r, c in zip(va, vc)]
        ests = D.decode(r_list, [c["p"] for c in vc], D.DEFAULT)
        m = event_f1(refs_v, ests)
        improved = m["macro_f1"] > best
        if improved:
            best, best_ep, bad = m["macro_f1"], ep, 0
            torch.save({"head": head.state_dict(), "epoch": ep, "val": m}, out / "best.pt")
        else:
            bad += 1
        log_jsonl(out, {"split": "val", "epoch": ep, "train_loss": float(np.mean(ls)),
                        "event_macro_f1": m["macro_f1"], "event_micro_f1": m["micro_f1"],
                        "per_class_f1": m["per_class_f1"], "best": best, "best_epoch": best_ep})
        write_status(out, state="running", stage="onset", epoch=ep, best=best, best_epoch=best_ep,
                     elapsed_s=int(time.time() - t0))
        print(f"== ep {ep} loss {np.mean(ls):.4f} val event MA {100*m['macro_f1']:.2f} "
              f"MI {100*m['micro_f1']:.2f} {'*' if improved else ''}", flush=True)
        if bad >= a.patience:
            print("early stop"); break

    # tune decoder on validation with the selected head, then decode test
    head.load_state_dict(torch.load(out / "best.pt", map_location="cpu")["head"]); head.eval()
    if a.tune_grid == "small":
        D.THETAS, D.NMS_MS, D.DPLUS_MS, D.DMINUS_MS = [0.5], [80], [0, 40], [0]
    probs = {}
    for s in ("validation", "test"):
        probs[s] = {"r": [onset_probs(head, c, r.n_frames) for r, c in zip(splits[s], cache[s])],
                    "p": [c["p"] for c in cache[s]], "ids": [r.id for r in splits[s]]}
    params = D.tune(probs["validation"]["r"], probs["validation"]["p"], refs_v)
    (out / "decoder.json").write_text(json.dumps(params, indent=2))
    res = {"decoder": params}
    for s in ("validation", "test"):
        ests = D.decode(probs[s]["r"], probs[s]["p"], params)
        res[s] = event_f1([r.onsets for r in splits[s]], ests)
        pickle.dump({**probs[s], "events": ests}, open(out / f"pred_{s}.pkl", "wb"))
    (out / "events.json").write_text(json.dumps(res, indent=2))
    t = res["test"]
    print(f"TEST event MA {100*t['macro_f1']:.2f} MI {100*t['micro_f1']:.2f}  "
          + " ".join(f"{k} {100*v:.1f}" for k, v in t["per_class_f1"].items()))
    write_status(out, state="finished", stage="onset", best=best, best_epoch=best_ep,
                 test_event_macro=t["macro_f1"], test_event_micro=t["micro_f1"])


if __name__ == "__main__":
    main()
