import json
import math
import os
import time
from dataclasses import dataclass
from glob import glob
from typing import Optional

import numpy as np
import torch
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from config_cbf import device, INITIAL_LR, MOMENTUM, WEIGHT_DECAY, GRAD_CLIP_NORM
from lib import sp_loss, onset_loss
from metrics_cbf import evaluate_cbf_ipt


@dataclass
class TrainResult:
    best_score: float
    best_epoch: int
    best_checkpoint: Optional[str]
    last_epoch: int


class TrainerCBF:
    """
    Trainer for CBF IPT models.

    scheduler="legacy_per_epoch" reproduces the official MERTech / Guzheng baseline loop
    (`function/fit.py` with USE_FIXED_OPTIMIZER_SCHEDULER=False): a fresh SGD optimizer each
    epoch with a per-batch cosine LambdaLR over 100 steps (lrf=0.01).
    scheduler="cosine" is a single epoch-level cosine over `epochs`.
    """

    def __init__(
        self,
        model,
        epochs: int,
        lr: float = INITIAL_LR,
        use_onset_loss: bool = True,
        onset_weight: float = 0.5,
        scheduler: str = "cosine",
        val_interval: int = 1,
        early_stopping: Optional[int] = None,
        save_dir: Optional[str] = None,
        metrics_path: Optional[str] = None,
        frame_th: float = 0.5,
        onset_tolerance: float = 0.05,
    ):
        if scheduler not in ("cosine", "legacy_per_epoch"):
            raise ValueError(f"unknown scheduler: {scheduler}")
        self.model = model
        self.epochs = epochs
        self.lr = lr
        self.use_onset_loss = use_onset_loss
        self.onset_weight = onset_weight
        self.scheduler = scheduler
        self.val_interval = max(1, int(val_interval))
        self.early_stopping = early_stopping
        self.save_dir = save_dir
        self.metrics_path = metrics_path
        self.frame_th = frame_th
        self.onset_tolerance = onset_tolerance

    @torch.no_grad()
    def predict(self, loader: DataLoader):
        """Returns concatenated (pred_prob [C, N*T], tar [C, N*T], tar_onset [1, N*T])."""
        self.model.eval()
        preds, tars, onsets = [], [], []
        for x, y, _, y_o in loader:
            tech_logits, _ = self.model(x.to(device))  # [B, C, T]
            preds.append(torch.sigmoid(tech_logits).cpu().numpy())
            tars.append(y.numpy())
            onsets.append(y_o.numpy())

        def _ct(a):
            a = np.concatenate(a, axis=0)  # [N, C, T]
            return np.transpose(a, (1, 0, 2)).reshape((a.shape[1], -1))

        return _ct(preds), _ct(tars), _ct(onsets)

    def evaluate(self, loader: DataLoader):
        pred, tar, tar_onset = self.predict(loader)
        return evaluate_cbf_ipt(
            pred, tar, tar_onset, frame_th=self.frame_th, onset_tolerance=self.onset_tolerance
        )

    def _make_optimizer(self):
        params = filter(lambda p: p.requires_grad, self.model.parameters())
        return optim.SGD(params, lr=self.lr, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)

    def _log(self, record: dict):
        if self.metrics_path:
            with open(self.metrics_path, "a") as f:
                f.write(json.dumps(record) + "\n")

    def fit(self, tr_loader: DataLoader, va_loader: DataLoader, class_weights: torch.Tensor) -> TrainResult:
        st = time.time()

        optimizer = scheduler = None
        if self.scheduler == "cosine":
            optimizer = self._make_optimizer()
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        best_score = -1.0
        best_epoch = 0
        best_ckpt = None
        e = 0

        for e in range(1, self.epochs + 1):
            if self.scheduler == "legacy_per_epoch":
                optimizer = self._make_optimizer()
                lrf, steps = 0.01, 100
                lf = lambda x: ((1 + math.cos(x * math.pi / steps)) / 2) * (1 - lrf) + lrf
                scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)

            self.model.train()
            loss_total = 0.0
            for x, y, _, y_o in tr_loader:
                x = x.to(device)
                y = y.to(device)
                y_o = y_o.to(device)

                tech_logits, onset_logits = self.model(x)
                loss = sp_loss(tech_logits, y, class_weights)
                if self.use_onset_loss:
                    loss = loss + self.onset_weight * onset_loss(onset_logits, y_o)

                optimizer.zero_grad()
                loss.backward()
                clip_grad_norm_(self.model.parameters(), GRAD_CLIP_NORM)
                optimizer.step()
                if self.scheduler == "legacy_per_epoch":
                    scheduler.step()

                loss_total += float(loss.detach().cpu())

            if self.scheduler == "cosine":
                scheduler.step()

            train_loss = loss_total / max(1, len(tr_loader))
            if e % self.val_interval != 0 and e != self.epochs:
                print(f"epoch={e}/{self.epochs} loss={train_loss:.4f} elapsed_s={int(time.time()-st)}", flush=True)
                continue

            metrics = self.evaluate(va_loader)
            score = float(metrics["frame_micro_f1"])
            improved = score > best_score
            if improved:
                best_score = score
                best_epoch = e
                if self.save_dir:
                    for p in glob(os.path.join(self.save_dir, "best_e_*.pt")):
                        os.remove(p)
                    best_ckpt = os.path.join(self.save_dir, f"best_e_{e}.pt")
                    torch.save(self.model.state_dict(), best_ckpt)

            self._log({"epoch": e, "train_loss": train_loss, "val": metrics, "best": improved})
            print(
                f"epoch={e}/{self.epochs} loss={train_loss:.4f} "
                f"val_frame_mi_f1={metrics['frame_micro_f1']:.4f} "
                f"val_frame_ma_f1={metrics['frame_macro_f1']:.4f} "
                f"val_event_mi_f1={metrics['event_micro_f1']:.4f} "
                f"val_event_ma_f1={metrics['event_macro_f1']:.4f} "
                f"best={best_score:.4f}@{best_epoch} "
                f"elapsed_s={int(time.time()-st)}",
                flush=True,
            )

            if self.early_stopping and e - best_epoch >= self.early_stopping:
                print(f"Early stopping at epoch {e} (best epoch {best_epoch})", flush=True)
                break

        return TrainResult(best_score=best_score, best_epoch=best_epoch, best_checkpoint=best_ckpt, last_epoch=e)
