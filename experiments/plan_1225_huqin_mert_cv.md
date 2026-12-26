# HuQin 5 折，MERT 基线（2026-12-25，训练前写定）

目的：4.21 中 MERT 的"投票 − 逐帧"在 HuQin 上只测了 12 段录音、7 首曲目，且是事后检验。这里扩到全部 57 段、29 首曲目。

- **模型**：`mertech_baseline`，seed 42，每折 1 个，协议 `huqin_cv_fold{0..4}`，除划分外与 `huqin_lrfix` 完全相同。划分 `data/splits/huqin/cv5_s42_fold*.json`（同一曲目不跨折），与 MuQ-LC 的 HuQin 5 折相同。不训练 note_or。
- **主要比较**：同一模型上投票 − 逐帧，event **MI 与 MA7**，**最后一个 epoch 的权重**，五折合并，**按曲目（29）配对 bootstrap** 10000 次，双侧。
- 次要：按录音重采样；按 val 帧 F1 选中的 checkpoint；MA10。
- 所有折都报告，不论好坏。分析脚本 `scripts/bootstrap_readout_cv_mert.py`；EG-Solo 的 MERT 5 折用同一脚本（最后一个 epoch 为主，见 `plan_1224_3day.md` 补充）。

性质：方案在这 5 个模型训练前写定，但官方划分的 7 首 test 曲目上的结果已经看过（也包含在 29 首里），MuQ-LC 的 5 折结果也看过。因此它是预先写定的扩展，不是完全独立的重复；论文里如实说明。另报告去掉这 7 首后的结果（次要）。

## Deviation (2026-12-27): folds 1 and 2 have no PaoG in training

All 24 PaoG notes fall in one part of the split, so the training sets of folds 1 and 2 contain none. `get_weight` in
`scripts/train.py` then gave PaoG an infinite class weight, and the loss of fold 1 was NaN from the first iteration
(stopped at epoch ~1335 of 2000, discarded, directory kept as `mertech_baseline_s42_nan_1227`).
Fix: a class with no training frame gets weight 1. The weights of all other classes and the losses of folds 0, 3 and 4
are unchanged, so these folds are not rerun. Folds 1 and 2 are trained from scratch with the fix.
The models of folds 1 and 2 never see PaoG; the test part of fold 2 holds all 24 PaoG notes, so PaoG F1 is expected
to be about 0 and lowers the 10-class MA. MA7 does not include PaoG.
