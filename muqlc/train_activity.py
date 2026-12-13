"""MuQ-LC activity training (B0: K=1 / 3 s, B1: K=6 / 18 s).

Sec. 4.2: AdamW, encoder lr 3e-6, head lr 1e-4, wd 0.005, grad clip 1, ~8 original
3 s segments per update, max 24 epochs, patience 8, checkpoint selected by
validation frame macro-F1 at threshold 0.5 (non-overlapping inference).

  python muqlc/train_activity.py --stage B0 --K 1 --out runs/guzheng/muqlc_repro/B0_s42
  python muqlc/train_activity.py --stage B1 --K 6 --init runs/guzheng/muqlc_repro/B0_s42/best.pt \
         --out runs/guzheng/muqlc_repro/B1_s42
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    MuQLC, activity_loss, frame_f1, load_split, log_jsonl, make_groups, pos_weights,
    predict_recording, save_meta, window_batch, write_status,
)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--K", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=None, help="checkpoint to start from (B1: B0 best)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--segs_per_update", type=int, default=8)
    ap.add_argument("--lr_enc", type=float, default=3e-6)
    ap.add_argument("--lr_head", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.005)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=0, help="debug: stop epoch after N updates")
    ap.add_argument("--max_recs", type=int, default=0, help="debug: limit recordings per split")
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def main():
    a = parse()
    out = Path(a.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    save_meta(out, vars(a))
    set_seed(a.seed)
    dev = "cuda"

    tr, va = load_split("train"), load_split("validation")
    if a.max_recs:
        tr, va = tr[: a.max_recs], va[: a.max_recs]
    pw = pos_weights(tr)
    (out / "pos_weights.json").write_text(json.dumps(pw, indent=2))
    a_f = torch.tensor(pw["frame"], device=dev); a_c = torch.tensor(pw["clip"], device=dev)

    model = MuQLC().to(dev)
    if a.init:
        sd = torch.load(a.init, map_location="cpu", weights_only=False)["model"]
        print("init from", a.init, model.load_state_dict(sd, strict=True))
    opt = torch.optim.AdamW([
        {"params": model.encoder_params(), "lr": a.lr_enc},
        {"params": model.head.parameters(), "lr": a.lr_head},
    ], weight_decay=a.wd)

    groups = make_groups(tr, a.K)
    best, best_ep, bad, ep0 = -1.0, -1, 0, 0
    if a.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        best, best_ep, bad, ep0 = ck["best"], ck["best_ep"], ck["bad"], ck["epoch"] + 1
        print("resumed at epoch", ep0)
    n_upd = 0
    t0 = time.time()
    for ep in range(ep0, a.epochs):
        model.train()
        rng = random.Random(a.seed * 1000 + ep)
        # batches with equal n_seg (residual groups batched with each other)
        by_n = {}
        for g in groups:
            by_n.setdefault(g[2], []).append(g)
        batches = []
        for n, gs in by_n.items():
            rng.shuffle(gs)
            b = max(1, round(a.segs_per_update / n))
            batches += [gs[i:i + b] for i in range(0, len(gs), b)]
        rng.shuffle(batches)
        tl, tlf, tlc = [], [], []
        for bi, items in enumerate(batches):
            aud, y, v, vs = window_batch(tr, items)
            aud, y, v, vs = aud.to(dev), y.to(dev), v.to(dev), vs.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = model(aud, v)
            loss, lf, lc = activity_loss(z.float(), y, v, vs, a_f, a_c)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
            opt.step(); n_upd += 1
            tl.append(loss.item()); tlf.append(lf.item()); tlc.append(lc.item())
            if bi % 50 == 0:
                print(f"ep {ep} it {bi}/{len(batches)} loss {np.mean(tl[-50:]):.4f} "
                      f"(f {np.mean(tlf[-50:]):.4f} c {np.mean(tlc[-50:]):.4f}) gn {gn:.2f}", flush=True)
                log_jsonl(out, {"split": "train", "epoch": ep, "it": bi, "step": n_upd,
                                "loss": float(np.mean(tl[-50:])), "grad_norm": float(gn)})
                write_status(out, state="running", stage=a.stage, epoch=ep, it=bi, n_it=len(batches),
                             epochs=a.epochs, best=best, best_epoch=best_ep, elapsed_s=int(time.time() - t0))
            if a.max_steps and bi + 1 >= a.max_steps:
                break

        model.eval()
        preds = [predict_recording(model, r, a.K, None, dev) for r in va]
        m = frame_f1(preds, [r.y[: r.n_frames] for r in va])
        score = m["macro_f1"]
        improved = score > best
        if improved:
            best, best_ep, bad = score, ep, 0
            torch.save({"model": model.state_dict(), "epoch": ep, "val": m, "args": vars(a)}, out / "best.pt")
        else:
            bad += 1
        rec = {"split": "val", "epoch": ep, "step": n_upd, "train_loss": float(np.mean(tl)),
               "frame_macro_f1": m["macro_f1"], "frame_micro_f1": m["micro_f1"],
               "per_class_f1": m["per_class_f1"], "best": best, "best_epoch": best_ep}
        log_jsonl(out, rec)
        print(f"== ep {ep} val frame MA {100*m['macro_f1']:.2f} MI {100*m['micro_f1']:.2f} "
              f"{'*' if improved else ''} (best {100*best:.2f} @ {best_ep})", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep,
                    "best": best, "best_ep": best_ep, "bad": bad}, out / "last.pt")
        if bad >= a.patience:
            print("early stop"); break
    write_status(out, state="finished", stage=a.stage, best=best, best_epoch=best_ep,
                 elapsed_s=int(time.time() - t0))


if __name__ == "__main__":
    main()
