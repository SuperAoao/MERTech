# CSV-TD 补充实验方案（2026-12-25，训练前写定）

目的：在一件西方乐器上检验音符级读出（投票、NoteHead）。**补充实验**，不代替 EG-Solo：EG-Solo 的结果照常报告。所有 seed、方法的结果都报告，不论好坏。

- **数据**：CSV-TD（合成小提琴，CC BY 4.0，MIDI 用 Embertone Joshua Bell Violin 渲染）。`scripts/prepare_csvtd.py` 按 seed 42 从官方 train 里抽 900 个文件：train 500 / val 100 / test 300（约 166 / 33 / 97 分钟）。
  - 每个 MID-FiLD id 只取一个文件；旋律按音程序列去重（移调也算相同），重复旋律不跨划分。
  - 不用官方 test：它只含 12 种技法中的 7 种（看过各划分的技法计数后决定，没有看模型结果）。
- **类别（10）**：bowed（sustain + legato_bow）、slur、portamento、harmonic、pizzicato、ricochet、spiccato、staccato、trill（大、小二度合并）、tremolo。MA 对全部 10 类平均。
- **标注时间校正**：采样音源的发音比 MIDI 晚，延迟随奏法不同（连弓约 100 ms，拨弦约 15 ms），超过 50 ms 容差。用 train 音频的 onset 强度曲线，按（技法，是否与前音相连，前音长 / 短）估计固定延迟，加到所有划分的标注上。没有用到模型输出。
- **模型**：MuQ-LC 流程，超参数与 HuQin / EG-Solo 相同，onset 头均匀采样；B0 用 seed 42，B1 / onset / NoteHead 用 42 / 123 / 3407 / 2026 / 2027。固定划分，不做交叉验证。不跑 MERT。
- **主要比较**：投票 − 规则解码器、NoteHead − 投票，event MA。次要：同样两个比较的 event MI。按文件配对 bootstrap 10000 次，双侧，5 seed 平均。

已知局限（写进论文）：音频是合成的，只有一件虚拟乐器；技法由数据集作者按音符时长等规则随机分配，不是演奏者的选择。只用参考音符时长猜技法（30 个分位箱，取多数类），test 上 MI 34.4 / MA 10.5，说明时长线索很弱。
