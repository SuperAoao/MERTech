# Model Structure Parameters (Guzheng FPT, MERT-v1-95M)

Values read from `function/model.py` (backbone MERT-v1-95M, d_model = 768).
Joint-head activation 与 dropout 共用一格，共 8 格。

| Parameter | Value |
|---|---|
| Joint-head hidden dimension | 512 |
| Joint-head activation / dropout | ReLU / 0.2 |
| Transformer feed-forward dimension | 3072 (4 × d_model) |
| Transformer activation | GELU |
| Transformer normalization order | Pre-LN (`norm_first=True`) |
| Positional encoding | None (no explicit PE; temporal structure from MERT features and strided-conv pyramid) |
| Interpolation `align_corners` | False (linear upsampling) |
| Refinement attention heads | 1 |

## Provenance

- **Joint head** = shared IPT×pitch classifier `Backend`: `Linear(768→512) → Dropout(0.2) → ReLU → Linear(512→NUM_LABELS×52)` (`function/model.py`, `Backend`, hidden_dim=512, dropout=0.2).
- **Transformer** = per-level encoder in `TemporalPyramidTransformer`: `nn.TransformerEncoderLayer(d_model=768, dim_feedforward=4*d_model=3072, activation="gelu", norm_first=True)`.
- **Positional encoding**: no positional encoding module anywhere in the FPT or refinement stages; encoders operate directly on MERT frame features.
- **Interpolation**: coarse→fine top-down fusion uses `F.interpolate(mode="linear", align_corners=False)`.
- **Refinement attention** = `Backend_Attnet` → `self_attn(feature_dim, num_heads=1)` (single-head `nn.MultiheadAttention` with residual add), applied to both IPT and pitch streams.

## LaTeX

```latex
\begin{tabular}{ll}
\toprule
Parameter & Value \\
\midrule
Joint-head hidden dimension & 512 \\
Joint-head activation / dropout & ReLU / 0.2 \\
Transformer feed-forward dimension & 3072 ($4\times d_{\text{model}}$) \\
Transformer activation & GELU \\
Transformer normalization order & Pre-LN \\
Positional encoding & None \\
Interpolation \texttt{align\_corners} & False \\
Refinement attention heads & 1 \\
\bottomrule
\end{tabular}
```
