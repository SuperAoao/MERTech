# Computational Cost (Baseline / GuzPyramidNet / GuzPyramidNet + OCER)

Measured on the machine in `experiment_environment.md` (1 × RTX 3090, FP32,
PyTorch 1.11). Both systems: MERT-v1-95M backbone, full fine-tuning (feature
extractor frozen), batch size 10, 5 s chunks @ 24 kHz. GuzPyramidNet = MERT +
Temporal Pyramid Transformer (FPT, L3/N1/H8), no PN head. OCER is the
evaluation-time tremolo onset-suppression decoder: it adds **no parameters and
no training cost**, only a CPU-side decoding step at inference.

| Item | Baseline | GuzPyramidNet | GuzPyramidNet + OCER |
|---|---|---|---|
| Total parameters | 95.4 M | 120.2 M | 120.2 M |
| Trainable parameters | 91.2 M | 116.0 M | 116.0 M |
| Peak GPU memory (training) | 5.7 GiB | 6.6 GiB | 6.6 GiB |
| Training time | 25.8 s/epoch (~16 h to best ckpt, epoch 2225) | 30.6 s/epoch (~18 h to best ckpt, epoch 1050) | same as GuzPyramidNet (post-hoc, training-free) |
| Inference time (per 5 s chunk) | 8.9 ms (RTF 0.0018) | 11.0 ms (RTF 0.0022) | 14.4 ms = 11.0 GPU + 3.4 CPU decode (RTF 0.0029) |

## Measurement protocol

- **Parameters**: `sum(p.numel())` over `SSLNet` with `USE_FPT` off/on
  (L3/N1/H8). The 4.2 M non-trainable parameters in both systems are the frozen
  MERT convolutional feature extractor. FPT adds 24.8 M parameters
  (3 pyramid levels × pre-LN encoder layer ≈ 21.3 M, 2 strided Conv1d
  downsamplers ≈ 3.5 M, LayerNorms).
- **Peak GPU memory**: `torch.cuda.max_memory_allocated()` over training steps
  (forward + backward + Adam, batch 10 × 5 s). Reserved: 6.0 / 7.4 GiB.
- **Training time**: measured mean step time (171 / 203 ms over 10 steps after
  warm-up) × 151 steps per epoch (1,508 train chunks, batch 10); excludes
  per-5-epoch validation. Time-to-best: baseline best_e_2225 × 25.8 s ≈ 16 h
  (estimate; original run predates wall-clock logging); GuzPyramidNet
  best_e_1050 ≈ 17–18 h (its recorded score-chase run:
  33.2 h wall for 2,051 epochs incl. validation, train+validation data).
- **Inference time**: batch-1 forward per 5 s chunk (as in `scripts/test.py`),
  mean of 30 runs after warm-up; RTF = time / 5 s audio. Full 188-chunk test
  set: 1.7 s (baseline), 2.1 s (GuzPyramidNet), 2.7 s (+OCER). OCER overhead
  measured on the actual decode functions (`align_onset_peaks_into_tremolo` +
  `suppress_tremolo_onsets_same_pitch` + `extract_notes`), 3.4 ms/chunk on CPU.

## LaTeX

```latex
\begin{tabular}{lccc}
\toprule
 & Baseline & GuzPyramidNet & \,+\,OCER \\
\midrule
Total parameters & 95.4\,M & 120.2\,M & 120.2\,M \\
Trainable parameters & 91.2\,M & 116.0\,M & 116.0\,M \\
Peak GPU memory & 5.7\,GiB & 6.6\,GiB & 6.6\,GiB \\
Training time (per epoch) & 25.8\,s & 30.6\,s & 30.6\,s \\
Inference time (per 5\,s chunk) & 8.9\,ms & 11.0\,ms & 14.4\,ms \\
\bottomrule
\end{tabular}
```
