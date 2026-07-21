# Datasets

Corpora live under this directory (large files; gitignored).

| ID | Path | Notes |
|----|------|-------|
| `Guzheng_Tech99` | `datasets/Guzheng_Tech99/` | Guzheng IPT (`data/` + `labels/`) |
| `CBFdataset` | `datasets/CBFdataset/` | Bamboo flute, player CV |
| `EG_Solo` | `datasets/EG_Solo/` | Erhu / EG solo; native `audio/` + `note_label/` + `tech_label/` (ignore `tech_phrase_label`). Split: `data/splits/eg_solo/eg_solo_train_test_13.json` (59 train / 13 test; no val; ckpt on test). Train: `configs/eg_solo/{baseline,fpt}.yaml` → `runs/eg_solo/`. |



YAML / config still use the short **dataset id** (e.g. `dataset: Guzheng_Tech99`).
Paths resolve via `DATASETS_ROOT` (`datasets` by default) in `function/config.py`.

```bash
# Guzheng download
# https://huggingface.co/datasets/ccmusic-database/Guzheng_Tech99
# Place under: datasets/Guzheng_Tech99/{data,labels}/
```
