# 3 天队列方案（2026-12-24 启动，开跑前写定）

所有折、seed、方法的结果都报告，不论好坏。选 epoch、阈值只用各折 val。检验：按曲目配对 bootstrap 10000 次，双侧。

1. **主结论检验（已完成，不训练）**：MERT 官方划分，同一 baseline 模型上 投票 − 逐帧，event MI 与子集 MA。`experiments/analysis/bootstrap_readout_mert_*.json`。
2. **HuQin 5 折（MuQ-LC）**：57 首各测一次，同一曲目（piece，共 29 个）不跨折。每折 B0 用 seed 42，B1 / onset / NoteHead 用 42 / 123 / 3407 / 2026 / 2027。
   主要比较：NoteHead − 投票，MA7；次要：两者 − 规则解码器，MI。同一曲目有多段，另做按 piece 重采样的敏感性分析。
3. **Tech99 5 折补齐编码器 seed**：在已有 seed 42 之外加 123 / 3407 / 2026 / 2027（B0 共用各折 seed 42）。NoteHead seed 与编码器 seed 相同。
   主要比较：NoteHead − 投票，MA-T。结果取代"每折只有 1 个编码器 seed"的版本。
4. **EG-Solo（第三个数据集，电吉他独奏 + 伴奏）**
   - 发布的标注与音频每首差一个固定偏移（中位数约 0.5 s），用 `scripts/align_eg_solo.py` 校正；不看技法标签，按训练前写定的 4 条标准保留 49 / 72 首，27.6 分钟。旧的 EG-Solo 实验用了未校正的标注，作废。
   - 9 类；MA7 只算事件 ≥ 50 且曲目 ≥ 10 的 7 类（去掉 harmonic、tap）。5 折，5 seed，超参数与 Tech99 相同，onset 头均匀采样。
   - MuQ-LC 主要比较：投票 − 规则解码器、NoteHead − 投票，MA7。
   - MERT：每折训练 baseline 和 note_or 各 1 个（seed 42，协议同 huqin_lrfix）。主要比较：投票 − 逐帧（同一模型），MA7 与 MI。

## 补充（12-24 20:05，EG-Solo MERT 还没有任何 test 结果，见 RESULTS 4.21）

- EG-Solo MERT 的投票 − 逐帧在两种权重上都报告：最后一个 epoch（主要，不受 checkpoint 选择影响）和按 val 帧 F1 选中的 checkpoint。第 1 个模型的 val 曲线此时已经产生，test 没有看过。
- 第 1 项（MERT 官方划分）是事后检验，不是预先设定的比较。
- HuQin 5 折除按录音外，按 piece（29 个）重采样的结果一并报告。
