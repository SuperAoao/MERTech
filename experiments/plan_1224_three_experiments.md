# 三个补充实验的预定方案（2026-12-24，开跑前写定）

全部折、seed、变体的结果都会报告，不挑选。选 epoch 和阈值只用验证集。指标：frame 原始 / frame PP / event，各报 MI、MA、子集 MA（Tech99 MA-T，HuQin MA7）、P/R、每类 F1。

## 1. NoteHead 消融（冻结 MuQ-LC 特征，官方划分，seed 42 / 123 / 3407 / 2026 / 2027）
变体：full（attention + mean + max + 长度，标注 onset 切音符）；att；mean；max（都保留长度）；nolen（三种池化，去掉长度）；pred（训练音符由预测 onset 切）；mix（每首每个 epoch 各 50%）。
比较：每个变体 − full，按 seed 配对，看 val 和 test 的 event MA、MA-T。这是消融，不用来改主方法；即使某个变体在 test 上更好，主表仍用 full。

## 2. Tech99 按曲目 5 折交叉验证（MuQ-LC）
- 划分 `data/splits/tech99/cv5_s42_fold{0..4}.json`，只用标签和时长生成（seed 42）。每折 train 69–70 / val 10 / test 19–20 首，99 首各做一次测试。
- 每折从预训练 MuQ 重新训练 B0、B1、onset 头（seed 42），解码器和阈值在该折 val 上调。不能用官方划分的 B0，会泄漏。
- 每折 NoteHead 跑 5 个 seed（同上），编码器只有 1 个 seed。
- **主要比较：NoteHead − 投票，event MA-T**，99 首合并计数，5 个 NoteHead seed 平均，按曲目配对 bootstrap 10000 次，双侧。次要：MA、MI，以及 NoteHead − 规则解码器、投票 − 规则解码器。
- 局限：每折编码器只有一个 seed；和官方划分的数字不可直接比较。

## 3. HuQin 上的 MuQ-LC（10 类，和 MERT 相同的按曲目划分）
- 超参数与 Tech99 完全相同。B0 用 seed 42，B1 / onset / NoteHead 用 42 / 123 / 3407 / 2026 / 2027（同 Tech99 做法）。
- 比较：规则解码器 / 投票 / NoteHead，5 seed 均值，按曲目 bootstrap（test 12 首），主要指标 event MA7。
- 事件协议是 MuQ-LC 的（25 Hz、50 ms、整首匹配），和 MERT HuQin 表（75 Hz、5 s 切块）不完全相同，对照时要注明；另存 `ours_protocol` 口径。
