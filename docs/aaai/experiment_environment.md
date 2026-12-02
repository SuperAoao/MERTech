# Experiment Environment (Guzheng FPT runs)

Hardware/software of the machine used for all Guzheng_Tech99 runs
(e.g. `runs/guzheng/2026-07-22_fpt_tremolo_test_select`). Versions read from
the `guzheng` conda env; peak GPU memory measured with a real training step
(forward + backward + Adam, batch 10 × 5 s audio, full fine-tuning + FPT).

| Item | Value |
|---|---|
| GPU (model × count) | NVIDIA GeForce RTX 3090 (24 GB) × 1 |
| CPU / RAM | Intel Xeon Gold 6252 @ 2.10 GHz (48 threads) / 64 GB |
| Operating system | Ubuntu 20.04.4 LTS (kernel 5.4.0) |
| NVIDIA driver / CUDA / cuDNN | 495.29.05 / 11.5 / 8.3.2 |
| Python / PyTorch / Transformers | 3.8.20 / 1.11.0+cu115 / 4.30.0 |
| mir_eval & audio libraries | mir_eval 0.8.2; librosa 0.11.0; torchaudio 0.11.0; soundfile 0.13.1; pretty_midi 0.2.11 |
| Mixed precision | No (FP32 throughout) |
| Peak GPU memory | ≈6.3 GiB allocated (≈6.8 GiB reserved), batch size 10 |

## Provenance

- **GPU / driver**: `nvidia-smi` (driver 495.29.05, 24268 MiB VRAM).
- **CPU / RAM**: `lscpu` (Xeon Gold 6252, 1 socket, 48 logical CPUs), `free -h` (62 GiB usable ≈ 64 GB installed).
- **CUDA / cuDNN**: PyTorch build (`torch.version.cuda` = 11.5, `torch.backends.cudnn.version()` = 8302).
- **Mixed precision**: no `torch.cuda.amp` / `autocast` / `GradScaler` anywhere in the training pipeline (`scripts/train.py`, `function/fit.py`); AMP appears only in the vendored OpenDelta examples, which are not used.
- **Peak GPU memory**: measured via `torch.cuda.max_memory_allocated()` over training steps replicating the run config (MERT-v1-95M full fine-tuning + FPT, batch 10, 5 s chunks @ 24 kHz): 6.25 GiB allocated / 6.79 GiB reserved.

## LaTeX

```latex
\begin{tabular}{ll}
\toprule
Item & Value \\
\midrule
GPU (model $\times$ count) & NVIDIA GeForce RTX 3090 (24\,GB) $\times$ 1 \\
CPU / RAM & Intel Xeon Gold 6252 @ 2.10\,GHz (48 threads) / 64\,GB \\
Operating system & Ubuntu 20.04.4 LTS \\
NVIDIA driver / CUDA / cuDNN & 495.29.05 / 11.5 / 8.3.2 \\
Python / PyTorch / Transformers & 3.8.20 / 1.11.0 / 4.30.0 \\
mir\_eval \& audio libraries & mir\_eval 0.8.2; librosa 0.11.0; torchaudio 0.11.0; pretty\_midi 0.2.11 \\
Mixed precision & No (FP32) \\
Peak GPU memory & $\approx$6.3\,GiB (batch size 10) \\
\bottomrule
\end{tabular}
```
