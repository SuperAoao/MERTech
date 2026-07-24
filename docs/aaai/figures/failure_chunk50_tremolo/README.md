# Failure case figure — PPT / AAAI assets

Original PNG:  
`runs/guzheng/2026-06-28_fpt_onset_bypass/failure_inspection/epoch0016_chunk0050_tremolo_ff10.99_ef10.00.png`

## Use these for AAAI / PPT (epoch-16 faithful redraw)

| File | Use |
|------|-----|
| **`fig_epoch16_chunk50_tremolo_vector.svg`** | **Best for PPT** — Insert → Pictures → SVG → right-click **Convert to Shape / Ungroup** (editable paths + text) |
| **`fig_epoch16_chunk50_tremolo_vector.pdf`** | LaTeX / Overleaf |
| **`fig_epoch16_chunk50_tremolo.pptx`** | Ready deck: slide 1 = figure, slide 2 = native editable shape kit |
| `fig_epoch16_chunk50_tremolo_vector.png` | Preview |
| `arrays_epoch16_digitized.npz` | Digitized curves for replot |

## Also available (same chunk, best ckpt — cleaner onset, less illustrative)

| File | Note |
|------|------|
| `fig_failure_chunk50_tremolo.*` | From `best_e_1355`; onset already cleaner |

## PowerPoint workflow

1. Open `fig_epoch16_chunk50_tremolo.pptx`, **or**
2. In your deck: **Insert → Pictures → This Device →** select the `.svg`
3. Select the SVG → **Graphics Format → Convert to Shape** (or Ungroup twice)
4. Slide 2 callouts are already native PPT rectangles/text — drag freely

## Regenerate

```bash
conda activate guzheng
# best-ckpt redraw
python docs/aaai/figures/make_failure_chunk50_vector.py
# epoch16 digitize redraw is inlined in the last agent script; arrays in arrays_epoch16_digitized.npz
```
