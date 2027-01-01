# MERTech / FPT / NoteHead：实验结果记录

更新：2026-12-13 17:30（AEDT）。分支 `exp-snapshot-2026-12-02`。

> **口径更正（12-13）**：MERTech 原文 Table 1 的 frame 指标（90.0 / 80.4）是在后处理之后算的：先用 onset 加帧激活提取事件，再把事件铺回帧来计算。我们之前主表里的 frame 指标是原始帧预测，没有经过后处理，两者口径不同。从这一版起，主表同时给出两种 frame 指标。

数据集：Guzheng_Tech99。官方划分为 train 79 首、validation 10 首、test 10 首；validation 切成 170 个 5 秒片段，test 切成 188 个。
共 7 个类别：vibrato、plucks、UP、DP、glissando、tremolo、PN。

**评估口径**
- **frame（原始）**：用原始帧概率计算，阈值 0.5，不经过后处理（数据来自测试结果 JSON 的 `ipt_default.frame`）。可以和 MERTech 原文中没有后处理的那一行（IPT+Pitch+Onset：91.4 / 84.5），以及 MuQ-LC 的数字比较。
- **frame（PP）**：MERTech 的口径。用 `compute_metrics_with_note` 从 onset 和帧激活中提取事件，再用 `notes_to_frames` 把事件铺回帧计算。MI 来自 `prepost.after.frame_f1`，MA 是 `prepost.per_class_frame_f1_after` 中 7 个类别的平均。可以和 MERTech 原文的主结果（90.0 / 80.4）比较。
- **event**：用共享 onset 加类别帧激活来提取事件。onset 容差 50 ms，不计 offset，类别在 onset 那一帧判定。
- **MI / MA**：micro F1 和 macro F1。
- **event MA-T**：去掉 tremolo 后其余 6 类的 event macro F1。test 集只有 1 首曲子含 tremolo，共 11 个事件，波动很大，详见 §4.3。
- **checkpoint 选择**：在 validation 上进行。表格中的 test 数字都是用选中的那个 checkpoint 跑一次得到的。

自动生成的全量索引见 `experiments/runs_index.csv`（由 `scripts/runs_index.py` 生成），人工标注见 `experiments/run_annotations.yaml`。

---

## 0. 当前状态

| run | 状态 |
|---|---|
| `paper_repro_lrfix/fptunet_L3N1H8_note_s42` | 训练中，到第 266/2000 个 epoch（12-13 17:28）。目前 validation best 在第 191 个 epoch：frame MI 91.4，frame MA 83.1，event MI 91.5，event MA 70.3。门控在 0.33–0.62 之间。预计 12-14 晚上结束，结束后自动在 test 上评估 |

队列已经排空，下一批实验还没有决定。

---

### 排队中（12-13 23:43 起）
按顺序执行，每一项都等前一项结束：
1. `paper_repro_lrfix/fptunet_L3N1H8_note_s42`（U-Net + NoteHead）：12-14 21:34 完成，结果已写入主表。
2. MuQ-LC 复现（s42）：12-14 22:30 完成，结果见 §4.7。tmux 会话 `muqlc_repro`，输出在 `runs/guzheng/muqlc_repro/`，计划见 `experiments/muqlc_repro_plan.md`。
3. HuQin 同域训练：12-14 22:30 开始，baseline 和 baseline + NoteHead 已完成，结果见 §5.1；FPN 于 12-16 15:28 完成，队列已全部跑完。tmux 会话 `huqin_queue`，协议 `huqin_lrfix`，输出在 `runs/huqin/huqin_lrfix/`。
   - 3 个模型依次跑：mertech_baseline → mertech_baseline_note → fpt_L2N1H8（都是 s42）。
   - 10 个类别：Normal、Vibrato、UPort、DPort、Trill（含打音）、DTG（顿弓 + 跳弓）、Tremolo、Pizz、DianG、PaoG。
   - 按曲目划分，同一曲目的各段都在同一侧：train 36 段 48.5 分钟，val 9 段 11.5 分钟，test 12 段 17.4 分钟。
   - 已知限制：
     - PaoG 只出现在一首曲子（Sai_Ma）里，它被分进了 train，所以 test 里没有 PaoG，这一类的 F1 恒为 0，会拉低 MA。
     - test 中 Pizz 只有 4 个、DianG 只有 5 个，这两类的结果不稳定。
     - 因此报告时要另外给出只算 test 事件数 ≥ 10 的类别的 MA。

## 1. 协议与可比性

| 协议 | 优化器 | 训练长度 | 状态 |
|---|---|---|---|
| `paper_repro` | 沿用上游的写法：每个 epoch 重建 SGD 和 LambdaLR，动量每个 epoch 清零 | early stop，patience 1000 | 已冻结 |
| `paper_repro_lrfix` | SGD 只建一次（lr 1e-3，momentum 0.9，wd 1e-4）；CosineAnnealingLR 每个 batch 更新一次，周期为 2000 epoch × 150 iter，学习率从 1e-3 降到 1e-5 | 固定 2000 epoch，不做 early stop | 已冻结 |

- 这两个协议下的 run 都在 validation 上选 checkpoint，可以互相比较，但它们混了"优化器修复"这一个变量。
- **2026-11 之前的旧 run 不能直接比较**。协议不统一：有的用 legacy 调度、有的开了 TSOS、有的带 PN 头，`eval_split` 也大多没有记录。其中 6 个是在 **test 上选的 checkpoint**，已在 `run_annotations.yaml` 里标为 `invalid`（见 §3）。

---

## 2. 主结果：Guzheng_Tech99 test

| 协议 | 模型 | best epoch | frame MI 原始 | frame MA 原始 | frame MI PP | frame MA PP | event MI | event MA | event MA-T |
|---|---|---|---|---|---|---|---|---|---|
| — | *MERTech 原文（有后处理）* | | *91.4* | *84.5* | *90.0* | *80.4* | *91.6* | *76.1* | |
| paper_repro | baseline s42 | 2225 | 91.1 | 82.4 | 89.9 | 80.9 | 91.3 | 74.5 | 81.4 |
| paper_repro | baseline s2026 | 775 | 91.0 | 81.1 | 88.7 | 74.1 | 89.8 | 65.9 | 73.5 |
| paper_repro | baseline s2027 | 3680 | 91.4 | 85.1 | 89.8 | 80.5 | 91.7 | 75.4 | 81.6 |
| **paper_repro** | **baseline（3 个 seed 的均值 ± 标准差）** | | **91.2 ± 0.2** | **82.8 ± 2.0** | **89.4 ± 0.7** | **78.5 ± 3.8** | **90.9 ± 1.0** | **71.9 ± 5.3** | 78.8 ± 4.6 |
| lrfix | baseline + NoteHead s42 | 1325 | 91.1 | 83.3 | 90.7 | 82.1 | 92.4 | **77.7** | **84.0** |
| lrfix | FPN（L2N1H8） s42 | 930 | **91.9** | **85.1** | 89.9 | 78.4 | 91.7 | 75.5 | 81.1 |
| lrfix | FPN + NoteHead s42 | 1605 | 91.6 | 84.0 | **90.8** | **82.4** | **92.7** | 75.1 | 83.2 |
| lrfix | U-Net（L3N1H8） s42 | 415 | 91.6 | 83.8 | 89.2 | 77.8 | 90.7 | 70.5 | 78.1 |
| lrfix | U-Net + NoteHead s42 | 1050 | 90.9 | 80.7 | 89.7 | 74.1 | 92.2 | 72.4 | 78.5 |

MERTech 原文那一行中，"原始"两列取自原文中没有后处理的 IPT+Pitch+Onset 行，"PP"两列和 event 两列取自原文的 MERTech 主结果行。

**复现是否成功**：按 PP 口径，paper_repro s42 的 frame 是 89.9 / 80.9，原文是 90.0 / 80.4，几乎一致。原始口径的 91.1 / 82.4 应该和原文中没有后处理的那一行（91.4 / 84.5）比较。

**各类别 frame F1（PP 口径，test）**

| 模型 | vibrato | plucks | UP | DP | glissando | tremolo | PN |
|---|---|---|---|---|---|---|---|
| repro s42 | 79.7 | 94.9 | 82.8 | 81.8 | 97.4 | 81.9 | 48.0 |
| repro s2026 | 79.3 | 94.3 | 76.6 | 45.8 | 97.2 | 90.2 | 35.5 |
| repro s2027 | 80.9 | 94.4 | 80.9 | 77.9 | 93.8 | 80.4 | 54.9 |
| baseline + Note | 81.0 | 95.6 | 81.6 | 80.1 | 94.0 | 90.8 | 51.3 |
| FPN | 79.9 | 95.1 | 82.9 | 72.3 | 94.1 | 74.3 | 50.4 |
| FPN + Note | 82.7 | 95.2 | 84.8 | 87.2 | 96.5 | 91.6 | 38.5 |
| U-Net | 79.8 | 94.6 | 79.4 | 78.8 | 96.7 | 82.8 | 32.3 |
| U-Net + Note | 80.7 | 95.2 | 85.2 | 85.0 | 93.9 | 62.5 | 16.1 |

**各类别 event F1（test）**

| 模型 | vibrato | plucks | UP | DP | glissando | tremolo | PN |
|---|---|---|---|---|---|---|---|
| repro s42 | 80.0 | 95.3 | 88.7 | 77.4 | 96.0 | 33.3 | 51.0 |
| repro s2026 | 78.8 | 94.6 | 80.6 | 53.8 | 96.5 | 20.0 | 36.7 |
| repro s2027 | 82.6 | 95.2 | 86.6 | 73.3 | 94.9 | 38.1 | 57.1 |
| baseline + Note | 82.8 | 96.0 | 86.6 | **89.7** | 94.5 | 40.0 | 54.2 |
| FPN | 80.9 | 95.8 | 86.4 | 76.9 | 94.9 | 41.7 | 51.7 |
| FPN + Note | 82.8 | 96.5 | 88.5 | **89.7** | 97.0 | 26.1 | 44.9 |
| U-Net | 81.0 | 95.2 | 82.2 | 76.9 | 94.9 | 25.0 | 38.6 |
| U-Net + Note | 82.0 | 96.4 | 89.9 | 85.7 | 94.9 | 36.4 | 21.7 |

**validation best（选 checkpoint 时的分数）**

| 模型 | frame MI | frame MA | event MI | event MA |
|---|---|---|---|---|
| repro s42 / s2026 / s2027 | 91.3 / 91.0 / 91.1 | 81.6 / 82.1 / 80.5 | 91.0 / 89.5 / 90.7 | 69.7 / 65.7 / 70.3 |
| baseline + Note | 91.1 | 81.8 | 92.0 | 75.3 |
| FPN | 91.2 | 82.0 | 91.3 | 71.2 |
| FPN + Note | 90.9 | 81.3 | 92.5 | 73.6 |
| U-Net | 92.3 | 84.2 | 90.5 | 69.3 |
| U-Net + Note | 92.2 | 84.3 | 93.0 | 73.5 |

**目前的结论**（lrfix 下都只有 seed 42 一个 seed）
- **NoteHead 对 DP 的提升最稳定**：在 baseline 和 FPN 上都从约 77 升到 89.7，event MA-T 提高 2–3 个点。
- **FPN 只在原始口径下提升 frame 指标**：原始 frame MA 85.1，是目前最高的；但按 PP 口径只有 78.4，比 repro s42 还低。原因是 FPN 的类别激活经常在 onset 之后才亮起，经过后处理就被删掉了（见 §4.6）。
- **NoteHead 让帧输出和事件输出保持一致**：两个带 NoteHead 的模型经过 PP 后只掉 1.2–1.6 个点，PP 口径下的 frame MA 是目前最高的两个（82.1 和 82.4）。
- **FPN 加 NoteHead 没有叠加出更好的 event MA**：拖后腿的是 tremolo 和 PN，这两类样本很少，波动大。
- **U-Net 不如 FPN**：event MA 低 5 个点，best epoch 也很早（第 415 个）。
- **U-Net + NoteHead 没有带来 baseline/FPN 上那样的收益**：event MI 92.2 和 DP 85.7 有提升，但 event MA 72.4 被 tremolo（36.4）和 PN（21.7，三个 NoteHead 模型里最低）拉低；PP 口径 frame MA 只有 74.1，掉了 6.6 个点，主要是 tremolo 从 93.5 掉到 62.5。validation 上它的 frame MA 84.3、event MI 93.0 都是最高之一，说明是 test 上 tremolo/PN 这两个小类的问题。
- **NoteHead 的门控**：在训练中从 0 涨到 0.40–0.63，说明音符头确实被使用了。
- **还缺什么**：lrfix 下不带 NoteHead 的 baseline（用来拆开优化器修复和 NoteHead 各自的作用），以及多个 seed。

---

## 3. 旧 run（2026-05 至 11，validation best，不同协议之间不可比）

数字取自 `runs_index.csv`，都是 validation 上 best checkpoint 的分数。

| 系列 | run | frame MI | frame MA | event MI | event MA | 备注 |
|---|---|---|---|---|---|---|
| baseline | 2026-07-05_baseline | 90.5 | 82.1 | 90.9 | 71.4 | `NOT_CANONICAL_BASELINE.md` |
| baseline | 2026-10-25_baseline_seed2026 / 2027 | 90.7 / 90.4 | 81.4 / 79.8 | 89.3 / 90.2 | 65.0 / 69.7 | |
| PN 头系列 | 2026-06-22 至 07-08（L3N1H8 + PN 的各种变体） | 90.1–90.6 | 80.4–83.0 | 89.8–90.9 | 66.6–71.3 | PN 头一直没有带来收益 |
| hparam（+PN） | L2N1H4 / L2N1H8 / L2N2H4 / L2N2H8 / L3N1H4 | 90.2–91.0 | 81.4–84.0 | 90.2–91.2 | 67.9–73.9 | 都是 fixed 调度 + TSOS |
| hparam（L4） | L4N1H4 / L4N1H8 / L4N2H4 / L4N2H8 | 91.4–91.8 | 80.8–82.2 | 89.0–89.9 | 64.7–66.2 | |
| flat L1N3H8 | 主 run / s2026 / s2027 | 91.7 / 92.0 / 91.3 | 80.9 / 81.5 / 80.0 | 91.6 / 91.1 / 91.1 | 71.9 / 68.5 / 69.6 | |
| level sweep（N1H8） | L1 / L2 / L3 / L5 / L6 | 92.4 / 91.9 / 92.0 / 91.6 / 91.7 | 82.3 / 82.1 / 82.6 / 81.0 / 79.8 | 91.8 / 91.6 / 92.0 / 89.5 / 89.6 | 70.7 / 71.7 / 68.9 / 64.3 / 61.0 | L2 的 event 最好；层数越多，event 越差 |
| level sweep（L1） | N1H4 / N2H4 / N2H8 | 92.0 / 91.8 / 91.9 | 82.0 / 82.9 / 82.0 | 91.7 / 91.2 / 92.1 | 71.4 / 68.9 / **74.6** | |
| **invalid** | 07-22 tremolo_test_select、07-25 gate1、10-25 test_select s2026/s2027、10-29 gate1 s2026/s2027 | — | — | — | — | 在 test 上选的 checkpoint，不能报告 |
| EG_Solo | 07-21 fpt、07-24 baseline_onset05 | — | — | — | — | 在 test 上选的 checkpoint，只作参考 |

---

## 4. 离线分析（不训练，只用已有 checkpoint）

结果都在 `experiments/analysis/` 下，脚本在 `scripts/` 下。

### 4.1 边界误差（`analyze_boundary_errors.py`，validation）
- 各模型离类别边界 ≤3 帧的错误都在 1220 个左右，占全部错误的 11–13%；约 64% 的错误离任何边界都 ≥16 帧。
- 就算把所有 ≤3 帧的边界错误都修好，frame MI 最多也只能提高约 1 个点。
- FPT 的提升来自远离边界的错误减少，否定了"粗层会把边界弄模糊"的假设。

### 4.2 零参数音符投票（`analyze_note_voting.py`，validation event MA）

| checkpoint | 不投票 | onset_only 投票 |
|---|---|---|
| repro s42 / s2026 / s2027 | 69.7 / 65.7 / 70.3 | 71.6 / 70.7 / 72.8 |
| L1N1 / L2 / L1N2 / L6 | 70.5 / 71.6 / 74.4 / 61.0 | 74.3 / 76.4 / 76.9 / 76.2 |

- 投票对 frame 指标的影响在 ±0.4 以内。提升主要来自 tremolo、DP、glissando 和 vibrato，对 PN 没有作用。
- 投票后 baseline 三个 seed 之间的差距缩小了一半。
- 这对应 Li 等人在 ISMIR 2022 提出的规则式融合，在论文里应当作为 NoteHead 的对照基线。

### 4.3 tremolo 事件（`analyze_tremolo_events.py`）
- 含 tremolo 的曲子：test 只有 1 首（11 个事件），validation 2 首（9 个事件），train 10 首（56 个事件）。
- **test 里有 5 个 tremolo 事件被所有 6 个 checkpoint 都漏掉了**。原因是预测的 onset 比标注晚 5–10 帧（65–130 ms）。其他类别的 onset 有 99–100% 落在 ±3 帧以内。
- 从音频看，tremolo 中标注 onset 与起音能量峰的时间差超过 50 ms 的比例是 29–50%，其他类只有 0–7%。
- 把容差放宽到 100 / 150 ms 后，tremolo 的 F1 从 26–42 升到 50–61 / 58–78。已有的 TSOS 后处理只带来 +0–9。
- 结论：tremolo 的 event F1 主要受 onset 时间偏差和样本太少影响，帧分类本身没问题，数据增强解决不了。

### 4.4 PN（之前的分析）
- PN 事件数：train 160 个，validation 17 个，test 32 个（来自 3 首曲子）。
- 模型输出的 PN 概率两极分化，调阈值没有用。validation 上 17 段 PN 里有 6 段完全没检出。
- 漏掉的 PN 被判成了 pluck 或 vibrato；误报的 PN 大多出现在 vibrato 上。

### 4.5 NoteHead 池化窗口上限（`eval_note_pool_window.py`）

只在推理时截短池化窗口，不重新训练。event MA 写成 val / test：

| 窗口上限 | baseline + Note | FPN + Note |
|---|---|---|
| 不限制 | **75.3 / 77.7** | **73.6 / 75.1** |
| 1 s | 75.3 / 77.7 | 73.7 / 75.1 |
| 0.5 s | 74.7 / 77.1 | 71.9 / 74.2 |
| 0.2 s | 74.4 / 75.8 | 71.3 / 74.3 |
| 0.05 s | 73.7 / 73.3 | 67.3 / 68.7 |

- 截得越短越差，DP 掉得最多（test 89.7 → 82.8）。下滑音的音高变化发生在起音之后，整段池化正好能看到。
- Tech99 的标注中，93.6% 的音符 offset 正好等于下一个音符的 onset，5.9% 和后一个音重叠，0.5% 后面有静音。所以"onset 到下一个 onset"的切法和标注的定义基本一致。

### 4.6 MERTech 后处理对 frame 指标的影响（test，`prepost` 字段）

| 模型 | frame MA：原始 → PP | 变化 | frame R：原始 → PP | frame P：原始 → PP |
|---|---|---|---|---|
| repro s42 | 82.4 → 80.9 | −1.5 | 89.7 → 86.8 | 92.0 → 93.3 |
| FPN | 85.1 → 78.4 | **−6.7** | 90.6 → 86.2 | 92.9 → 93.8 |
| U-Net | 83.8 → 77.8 | −6.0 | 90.0 → 84.7 | 92.8 → 94.1 |
| baseline + Note | 83.3 → 82.1 | −1.2 | 89.8 → 88.9 | 91.9 → 92.6 |
| FPN + Note | 84.0 → 82.4 | −1.6 | 89.9 → 88.0 | 92.9 → 93.9 |
| U-Net + Note | 80.7 → 74.1 | **−6.6** | 89.1 → 86.4 | 92.3 → 93.2 |

表中 P 和 R 的"原始"值取自 `prepost.before`，它是用 mir_eval 在所有片段拼接后的结果上算的，和主表的原始 frame 有 0.2–0.3 的差别。

- **原因**：后处理只保留"从 onset 那一帧开始的连续类别激活"里的帧。类别激活比 onset 晚亮、onset 漏检、或者激活中途断开时，这些帧都会被删掉。所以 recall 下降，precision 略升。
- **FPN 损失最大**：tremolo 从 94.6 降到 74.3，DP 从 83.9 降到 72.3，UP 从 89.8 降到 82.9。
- **NoteHead 在 baseline/FPN 上几乎不受影响**（U-Net + NoteHead 例外，tremolo 93.5 → 62.5，原因待查）：FPN + NoteHead 的 tremolo 从 92.1 到 91.6，DP 从 87.4 到 87.2。因为 NoteHead 把整个音符的判断广播到包括 onset 那一帧在内的整段，类别激活从 onset 开始就是亮的，而且整段连续。
- **报告要求**：论文表格必须注明 frame 指标是原始口径还是 PP 口径。和 MERTech 原文主结果比较时用 PP 口径，和 MuQ-LC 或原文没有后处理的那一行比较时用原始口径。

### 4.7 MuQ-LC 复现（arXiv 2611.37483v1，s42，`runs/guzheng/muqlc_repro/`，`eval_s42.json`）

> **已更新（12-24）**：本节 MuQ-LC 的 event 数字用了有偏差的 NMS，以 §4.17 为准；MERT 和 frame 数字不受影响。

按原文协议：25 Hz 帧，frame MA 取 0.5 阈值，event 用 onset head 加解码器，容差 50 ms，一对一匹配。

| 阶段 | val frame MA / MI | test frame MA / MI | 原文 s42 test frame MA | 原文 3 seed 均值 |
|---|---|---|---|---|
| B0（3 s） | 79.08 / 88.66 | 81.48 / 89.52 | ≈82.35 | 82.89 |
| B1（18 s） | 83.41 / 91.42 | 86.75 / 92.36 | ≈85.89 | 85.80 |
| B2（18 s 窗，6 s 步长重叠推理） | 82.81 / 91.54 | **88.25 / 92.96** | ≈87.88 | 88.11 |

- **frame 复现成功**：B2 test MA 88.25，比原文 s42 高 0.4。B0→B1→B2 的递增趋势和原文一致。
- **event 没复现到**：test event MA 75.07、MI 91.69，原文是 81.06 / 92.74。各类 event F1：vibrato 86.1、plucks 96.4、UP 91.3、DP 87.5、glissando **69.1**、tremolo 35.7、PN 59.4。差距主要在 glissando，我们的 MERT 模型这一类都在 95 左右，所以可能是解码器的问题（glissando 时长长，160 ms 窗口和 NMS 的设定可能不合适），有待排查。解码器在 validation 上调过，val event MA 是 81.2。
- **训练开销**：B0 22 分钟，B1 26 分钟，onset 加解码调参 3 分钟，单张 3090。
- **和我们的模型比较**：MuQ-LC 的原始 frame MA 是 87.8（把 25 Hz 重复到 75 Hz，按我们的切片算），比 FPN 的 85.1 高 2.7 个点。event MA 75.1 和 baseline + Note 的 77.7、FPN + Note 的 75.1 相当；PN 59.4 比我们所有模型都高。
- **按我们口径算的 PP 和 extract_notes event 没有意义**：PP frame 46.8、event 20.1。原因是 MuQ-LC 的 onset head 输出的是 25 Hz 的高斯软目标，峰值通常低于 extract_notes 的 0.5 阈值，重复到 75 Hz 后也不是单帧峰。和 MuQ-LC 比较时，应当用原始 frame 和它自己的解码器给出的 event。

### 4.8 免参数音符投票 vs NoteHead（test，`analyze_note_voting.py --split test`，12-16）

onset_only 投票：在预测 onset 切出的每个音符段内平均 IPT 概率，只写回音符开头 4 帧，不训练、不调参（变体和阈值在 2026-11 已在 Tech99 validation 上定好）。

**HuQin**（MA7 = 事件数 ≥ 10 的 7 类）

| 模型 | frame MI / MA10 / MA7 | event MI / MA10 / MA7 |
|---|---|---|
| baseline | 86.7 / 60.2 / 78.7 | 61.4 / 33.2 / 47.5 |
| baseline + onset_only 投票 | 86.7 / 60.4 / 78.8 | 79.2 / 48.1 / **68.7** |
| FPN + onset_only 投票 | 87.1 / 57.7 / 75.8 | 79.7 / 49.4 / **70.5** |
| baseline + NoteHead | 87.0 / 61.3 / 80.1 | 72.5 / 45.3 / 60.6 |
| baseline + NoteHead + 投票 | 87.1 / 61.6 / 80.6 | 80.6 / 50.8 / 68.5 |

**Tech99**

| 模型 | event MI / MA / MA-T：不投票 → onset_only 投票 |
|---|---|
| repro s42 | 91.3 / 74.5 / 81.4 → 92.1 / 76.8 / 83.5 |
| repro s2026 | 89.8 / 65.9 / 73.5 → 91.7 / 73.9 / 80.7 |
| repro s2027 | 91.7 / 75.4 / 81.6 → 92.6 / 80.6 / 84.5 |
| repro 3 seed 均值 | 90.9 / 71.9 / 78.8 → 92.1 / 77.1 / 82.9 |
| FPN s42 | 91.7 / 75.5 / 81.1 → 93.1 / 78.3 / 84.7 |
| baseline + NoteHead s42 | 92.4 / 77.7 / 84.0 → 92.4 / 77.6 / 84.2 |

- **NoteHead 在 event 上的收益基本能被免参数投票复现**。HuQin 上投票让 baseline 的 event MA7 从 47.5 升到 68.7，比 NoteHead 的 60.6 高 8 个点；NoteHead 再加投票也只有 68.5。Tech99 上 baseline 投票后的 3 seed 均值（77.1 / 82.9）和 NoteHead s42（77.7 / 84.0）相当，FPN 投票后（78.3 / 84.7）还更高。
- 投票几乎不改变原始 frame 指标；NoteHead 在 HuQin 上原始 frame MA7 比 baseline 高 1.4（加投票后高 1.8），这是它目前唯一投票给不了的部分，且只有一个 seed。
- 投票在 NoteHead 模型上没有作用，说明 NoteHead 学到的正是"音符内一致"这件事，但同样的效果不用训练也能拿到。
- **对论文的影响**：把 NoteHead 当作主贡献、声称 event 提升，审稿人用投票基线就能否定。需要重新定位（见对话中的讨论）。

### 4.9 NoteHead 的判定方式诊断，以及 NoteHead v2 筛选（12-16）

**诊断**（`scripts/posthoc_note.py diag`，只用缓存的推理输出，不训练）：把 NoteHead 的音符级判断直接写进音符开头 4 帧（事件标签取自这里），而不是只按门控加到帧输出上。

| 模型（s42） | 划分 | 门控相加（原输出） | baseline + 投票 | NoteHead 判断直接决定事件 |
|---|---|---|---|---|
| HuQin baseline + Note | test | 72.5 / 45.3 / 60.6 | 79.1 / 48.1 / 68.7 | **80.8 / 53.1 / 72.3** |
| HuQin baseline + Note | val | 64.8 / 42.4 / 55.9 | 71.5 / 43.9 / 61.1 | **72.2 / 51.7 / 63.1** |
| Tech99 baseline + Note | test | 92.4 / 77.7 / 84.0 | 92.1 / 76.8 / 83.5（repro s42） | 92.1 / 77.6 / 83.8 |
| Tech99 baseline + Note | val | 92.0 / 75.3 / 83.5 | — | 92.3 / 77.9 / 84.2 |
| Tech99 FPN + Note | test | 92.7 / 75.1 / 83.2 | 93.1 / 78.3 / 84.7（FPN 无 Note） | 92.5 / 75.2 / 83.0 |

数值为 event MI / MA / 子集 MA（HuQin MA7，Tech99 MA-T）。

- **HuQin 上，NoteHead 的音符分类器本身比投票好**：直接决定事件后，test MA7 比 baseline + 投票高 3.6，val 高 2.0。之前输给投票，是门控相加冲淡了它。
- **Tech99 上和投票持平**：古筝是弹拨乐器，技法主要由起音决定，取平均已经够用。
- **冻结模型上训练新分类器的筛选方式不可行**：HuQin baseline 在 train 上 frame MA 97、投票后 event MA 97.7，train 缓存几乎完美，学不到测试时需要的纠错。

**NoteHead v2**（`function/model.py`，commit b8d0b78），新增三项可开关的改动：
- `note_head_decision: onset_replace`：推理时由音符判断决定事件标签（训练不变）。
- `note_head_pitch`：从音高头取音符内的音高轨迹（16 点相对音高和置信度、斜率、范围、标准差、摆动次数、与前后音符的音高差），投票拿不到这些信息。
- `note_head_ctx`：在一个片段内的音符序列上加 BiGRU，看相邻音符。
- `note_head_train_segments: mix`：训练时一半用标注 onset、一半用预测 onset。

**筛选**（协议 `huqin_screen`：huqin_lrfix 改为 400 个 epoch，只用于筛选；tmux `q_screen`，12-16 17:40 开始，每个约 5 小时）：依次为 note_or（只改判定方式）、note_pcm（全部改动）、baseline（同预算下的投票参照）、note_p、note_pc。成功标准：在 val 和 test 上都明显超过同预算 baseline + 投票。

**筛选结果（12-17，HuQin，s42，400 epoch，`runs/huqin/huqin_screen/`）**：

| 模型 | best ep | test Frame 原始 MI / MA10 / MA7 | test Frame PP MI / MA10 / MA7 | test Event MI / MA10 / MA7 | val Event MI / MA10 / MA7 |
|---|---|---|---|---|---|
| baseline | 200 | 86.8 / 59.3 / 78.1 | 53.1 / 39.4 / 49.5 | 45.3 / 25.4 / 34.8 | 39.5 / 23.4 / 30.5 |
| baseline + 投票 | 200 | 86.9 / 59.7 / 77.9 | — | 79.4 / 48.7 / 66.7 | 72.5 / 44.3 / 60.3 |
| **note_or** | 290 | 87.3 / 61.6 / 79.4 | 84.5 / 58.9 / **76.4** | **80.5 / 52.3 / 71.2** | 71.7 / 51.2 / **63.0** |
| note_p | 250 | 87.2 / 60.8 / 79.5 | 84.6 / 58.3 / 76.4 | 79.9 / 52.0 / 70.7 | 72.1 / 52.0 / 63.0 |
| note_pcm | 175 | 86.8 / 60.7 / 79.0 | 84.4 / 58.8 / 76.3 | 80.5 / 50.5 / 68.6 | 71.4 / 49.9 / 62.7 |
| note_pc | 95 | 86.9 / 59.1 / 78.3 | 82.8 / 45.8 / 65.4 | 79.5 / 44.4 / 63.5 | 71.6 / 36.3 / 51.8 |

投票结果见 `experiments/analysis/note_voting_huqin_screen_{test,validation}.json`。

- **筛选通过**：note_or 的 event MA7 比同预算 baseline + 投票高 4.5（test）和 2.7（val），MA10 高 3.6 和 6.9。
- **起作用的是判定方式**。音高轨迹无额外收益（note_p 与 note_or 持平）。BiGRU 上下文有害，主要伤 Tremolo（pcm test Tremolo event 35.7，note_pc 13.3）。
- note_pc 按 val frame MI 选在第 95 个 epoch，Tremolo 尚未学出。但它在 val 上的 event MA7 到第 351 个 epoch 也只有 61.3，仍低于 note_or。
- **下一步**：note_or 跑完整协议 s42，先 Tech99（`paper_repro_lrfix`，12-17 10:48 开始），再 HuQin（`huqin_lrfix`）。之后跑多 seed。

### 4.10 NoteHead 的解码实验（12-19，`scripts/note_decode_exp.py`，缓存，不训练）

event MI / MA / 子集 MA（HuQin MA7，Tech99 MA-T），以及 frame 子集 MA（原始）。结果见 `experiments/analysis/note_decode/`。

| 模型（test） | A note_or（写开头 4 帧） | B 写满整个音符 | C 用帧和低阈值 onset 补 onset（val 选参） | 标注 onset + note_or（上限） |
|---|---|---|---|---|
| HuQin note s42 | 80.8 / 53.1 / 72.3，frame 79.7 | 事件同 A，frame 74.5 | 80.7 / 53.1 / 72.3（+82 个 onset） | 92.8 / 62.4 / 84.4 |
| HuQin note s2026 | 80.7 / 53.0 / 72.9，frame 78.9 | 事件同 A，frame 74.7 | 80.8 / 53.2 / 73.1（+91） | 92.7 / 60.7 / 81.9 |
| Tech99 note s42 | 92.1 / 77.6 / 83.8，frame 81.8 | 事件同 A，frame 81.7 | 92.1 / 77.6 / 83.8（+3） | 93.1 / 83.2 / 84.1 |

- **写满整个音符没有好处**：事件不变（事件只读开头几帧），HuQin 的原始 frame 子集 MA 降约 5 个点。很多技巧只占音符的一部分，帧分类头在这一点上更准。`fill_max`（取两者较大值）也降，事件还会变差。
- **用帧补 onset 基本无效**：在 val 上能涨 0.7–1.3，但到 test 上只有 0–0.2，属于在 val 上调参过拟合。漏检的 onset 不多，帧分类头也救不回来。
- **onset 是 HuQin 的主要瓶颈**：换成标注 onset 后，event MA7 提高 9–12 个点（72 → 82–84）。Tech99 上只提高 0.3（MA 提高 5.6，主要是 tremolo）。要进一步提升 HuQin，应该改进 onset 检测本身（例如 MuQ-LC 那种独立优化的 onset 头），而不是在解码时补救。

---

## 5. 泛化：CCOM-HuQin 零样本迁移（`eval_huqin_zeroshot.py`）

- **数据**：57 段，77.4 分钟，二胡、高胡、板胡、坠胡等拉弦乐器，7 位演奏者。只评估和古筝共有的 vibrato、UP（来自 UPort）、DP（来自 DPort）三类，MA3 为三类的平均。
- **标签检查**：UPort 段的音高中位数上升 1.7 个半音，DPort 段下降 2.6 个半音，vibrato 段基本不变。

| 模型 | frame MA3 | event MA3 | event MA3（用标注 onset） | segment MA3 |
|---|---|---|---|---|
| repro baseline（3 个 seed） | 57.2 ± 1.2 | 28.9 ± 0.7 | 42.1 ± 1.4 | 57.8 ± 3.0 |
| FPN | **60.6** | 28.6 | 42.9 | 60.8 |
| U-Net | 58.5 | 20.2 | 38.8 | **61.5** |
| FPN + Note | 54.6 | 23.5 | 36.2 | 51.5 |
| baseline + Note | 47.5 | 23.1 | 33.7 | 44.8 |

- vibrato 迁移最好，frame F1 在 71–78。
- event 指标低，主要因为拉弦连弓没有明显起音：标注里有 13041 个段起点，模型只预测出 6000–6800 个 onset 峰。
- **NoteHead 在 HuQin 上反而有害**：onset 漏检会让多个音符被合成一段，DP 的 frame F1 从约 55 降到 31.8。推理时关掉融合，可以挽回约一半的损失，另一半来自骨干网络本身。
- 结论：NoteHead 依赖 onset 切分的质量。

---

### 5.1 HuQin 同域训练（协议 `huqin_lrfix`，10 类，按曲目划分，s42，test）

MA7 只算 test 中事件数 ≥ 10 的 7 类：Normal、Vibrato、UPort、DPort、Trill、DTG、Tremolo。Pizz、DianG 在 test 中太少，PaoG 在 test 中没有。

| 模型 | best epoch | frame MI / MA10 / MA7（原始） | frame MI / MA10 / MA7（PP） | event MI / MA10 / MA7 | onset 峰 F1 |
|---|---|---|---|---|---|
| mertech_baseline | 295 | 86.7 / 60.2 / 78.7 | 66.6 / 43.7 / 57.7 | 61.4 / 33.2 / 47.5 | 89.2 |
| baseline + NoteHead | 285 | 87.0 / 61.3 / 80.1 | **79.4 / 54.9 / 71.2** | **72.5 / 45.3 / 60.6** | 89.4 |
| FPN（L2N1H8） | 305 | 87.1 / 57.6 / 75.6 | 67.7 / 42.2 / 54.2 | 64.5 / 32.6 / 46.5 | 89.9 |

baseline 各类 frame / event F1：Normal 88.7 / 68.7、Vibrato 92.4 / 59.1、UPort 69.7 / 44.3、DPort 79.0 / 42.1、Trill 84.7 / 51.7、DTG 57.0 / 51.2、Tremolo 79.3 / 15.4、Pizz 0 / 0、DianG 51.4 / 0、PaoG 0 / 0。

- **帧分类可以，事件很差**：onset 峰 F1 有 89.2，但 event MI 只有 61.4。PP 后 recall 从约 87 掉到 52.8，说明类别激活经常不是从 onset 那一帧开始连续亮起。拉弦乐器连弓换音时，同一技法会跨好几个音符，帧分类本身对，按音符切开后就错。这正是 NoteHead 想解决的问题，等 baseline + NoteHead 的结果来验证。
- **checkpoint 选择偏向早期**：按 validation frame F1 选出第 295 个 epoch（val frame MA 57.5、event MA 32.2），但 val event MA 一直在涨，到 2000 个 epoch 时是 41.9。如果按 event 指标选，test event 可能会高不少。
- **NoteHead 在 HuQin 上收益很大**：onset 峰 F1 两者几乎一样（89.2 / 89.4），但 event MI 从 61.4 升到 72.5，event MA7 从 47.5 升到 60.6（+13.1），PP frame MI 从 66.6 升到 79.4，PP 后的 recall 从 52.8 升到 71.7。各类 event F1 涨幅：Vibrato +16.1、UPort +18.3、DPort +21.2、Trill +23.6、DianG 0 → 28.6；Tremolo 没变（15.8）。原始 frame 基本持平（MA7 78.7 → 80.1）。这印证了上面的判断：baseline 的帧分类没问题，错在按音符切开时，NoteHead 把整个音符的判断广播到整段，正好解决这一点。比 Tech99 上的提升（event MA-T +2.6）大得多，可以作为论文里 NoteHead 的主要证据之一。
- **NoteHead 的 checkpoint 选择问题小一些**：val event MA 在第 500 个 epoch 前后达到约 47.5，之后稳定在 45 左右，不像 baseline 那样一直上涨。
- **FPN 在 HuQin 上没有收益**：event MI 64.5 比 baseline 高 3.1，但 MA7 46.5 比 baseline 的 47.5 还低，原始 frame MA7 也从 78.7 降到 75.6，主要是 DTG（57.0 → 49.9）和 Tremolo（79.3 → 62.0）这两个小类变差。PP 口径的表现和 Tech99 上一样：类别激活和 onset 对不齐，PP 后 recall 只有 54.4。
- **结论（单 seed）**：在 HuQin 上，NoteHead 是唯一有明显收益的改动；FPN 的多尺度特征没有带来帮助。论文里的 HuQin 表可以用 baseline / FPN / baseline + NoteHead 三行说明这一点；如果要报 FPN + NoteHead 还需要再跑。
- **耗时**：每个 run 约 13–14 小时。

**s2026（12-18）**，test：

| 模型 | best epoch | frame MI / MA10 / MA7（原始） | frame MI / MA10 / MA7（PP） | event MI / MA10 / MA7 | event P / R |
|---|---|---|---|---|---|
| mertech_baseline | 170 | 87.0 / 61.2 / 79.9 | 50.9 / 37.1 / 48.0 | 48.4 / 27.1 / 35.1 | 62.0 / 39.8 |
| baseline + NoteHead | 270 | 87.1 / 61.0 / 79.1 | 79.0 / 55.4 / 70.9 | 73.8 / 44.8 / 61.9 | 79.9 / 68.5 |

判定诊断（`posthoc_note.py diag`，不重新训练，`experiments/analysis/posthoc_note/diag_hq_*_s2026.json`），event MI / MA10 / MA7：

| 划分 | baseline + 投票 | Note + 投票 | Note 判断直接决定事件 |
|---|---|---|---|
| test | 79.2 / 52.3 / 68.3 | 80.5 / 50.7 / 69.9 | **80.7 / 53.0 / 72.9** |
| val | 73.1 / 44.9 / 59.9 | **72.5 / 48.0 / 62.5** | 71.8 / 46.5 / 61.1 |

- test 上 Note 直接决定事件的 MA7 比 baseline + 投票高 4.6，和 s42 的 3.6 方向一致。
- val 上只高 1.2，而且比 Note + 投票低 1.4。s42 在 val 上是 Note 决定更好（63.1 对 61.1）。两个 seed 在 val 上不一致，要等 note_or 完整协议多 seed 的结果再下结论。
**note_or 完整协议（12-18，8GPU 服务器 GPU 0 / 6，commit 5fbda5a，test）**：

| seed | best ep | frame 原始 MI / MA10 / MA7 | frame PP MI / MA10 / MA7 | event MI / MA10 / MA7 | event P / R | val event MI / MA10 / MA7 |
|---|---|---|---|---|---|---|
| s42 | 560 | 86.9 / 60.4 / 79.3 | 84.3 / 58.7 / 77.0 | 80.5 / 52.0 / 70.2 | 79.9 / 81.3 | 72.1 / 50.3 / 62.0 |
| s2026 | 270 | 87.1 / 60.7 / 78.9 | 83.7 / 58.1 / 75.3 | 80.7 / 53.0 / 72.9 | 79.4 / 82.1 | 71.8 / 46.9 / 61.6 |
| s2027 | 670 | 87.0 / 59.7 / 79.3 | 84.6 / 57.0 / 75.6 | 80.5 / 48.3 / 69.0 | 80.4 / 80.8 | 72.2 / 44.6 / 61.7 |
| s2028（12-21，本机） | 420 | 86.8 / 60.6 / 78.8 | 83.8 / 57.8 / 75.0 | 80.0 / 51.0 / 70.2 | 79.7 / 80.5 | 72.6 / 46.9 / 65.7 |
| **3 seed 均值 ± 标准差** | | 87.0 / 60.3 / 79.2 ± 0.2 | 84.2 / 57.9 / 76.0 ± 0.9 | 80.6 / 51.1 / **70.7 ± 2.0** | | 72.0 / 47.3 / **61.8 ± 0.2** |

s2027 的 Tremolo event 只有 33.3（s42 42.1，s2026 57.1），DianG 为 0，是 MA7 偏低的主因。 s2028 event per-class：Normal 84.9、Vibrato 75.6、UPort 61.4、DPort 64.6、Trill 85.3、DTG 75.9、Tremolo 43.5、DianG 18.2；frame PP per-class：86.8 / 88.2 / 64.0 / 74.0 / 82.9 / 68.6 / 60.6。均值行仍是 3 个 seed，等 s2029 和对应 baseline 跑完后改成 5 个 seed。

**HuQin baseline s2027（12-20，本机，huqin_lrfix）**：best 第 990 个 epoch。test：

| test | MI | MA10 | MA7 | P / R |
|---|---|---|---|---|
| frame 原始 | 87.0 | 59.1 | 78.7 | 88.8 / 84.9 |
| frame PP | 76.2 | 47.0 | 62.2 | 89.8 / 66.2 |
| event | 74.3 | 41.0 | 58.6 | 77.2 / 71.8 |

event per-class F1：Normal 80.4、Vibrato 70.9、UPort 58.3、DPort 54.8、Trill 69.6、DTG 68.1、Tremolo 8.3、Pizz / DianG / PaoG 0。不投票的 baseline 三个 seed 的 event MA7 为 47.5 / 35.1 / 58.6（均值 47.1），波动很大。

投票（`analyze_note_voting.py`，`experiments/analysis/note_voting_huqin_base_s2027_{test,validation}.json`），event MI / MA10 / MA7：

| 变体 | test | val |
|---|---|---|
| none | 74.3 / 41.0 / 58.6 | 67.0 / 44.0 / 55.3 |
| seg_all（整段平均 + 0.5 阈值，不是 Li 2022 的规则，见 4.28） | 79.0 / 43.7 / 62.4 | 71.1 / 43.5 / 56.3 |
| onset_only | 79.4 / 47.3 / **67.5** | 72.5 / 49.7 / **61.3** |

onset_only 的 test event per-class：Normal 84.0、Vibrato 77.5、UPort 66.3、DPort 66.6、Trill 79.0、DTG 69.7、Tremolo 29.6。

**3 seed 对照（event MA7，均值 ± 标准差）**：

| | test | val |
|---|---|---|
| baseline | 47.1 ± 11.8 | — |
| baseline + 投票（onset_only） | 68.2 ± 0.6（68.7 / 68.3 / 67.5） | 60.8 ± 0.8（61.1 / 59.9 / 61.3） |
| **NoteHead note_or** | **70.7 ± 2.0**（70.2 / 72.9 / 69.0） | **61.8 ± 0.2**（62.0 / 61.6 / 61.7） |
| 差值（同 seed 配对） | +2.5（+1.5 / +4.6 / +1.5） | +1.0（+0.9 / +1.7 / +0.4） |
| 配对 t 检验（df = 2） | t = 2.45，p ≈ 0.13 | t = 2.64，p ≈ 0.12 |

- 三个 seed 在 test 和 val 上都是 NoteHead 更高，方向一致，但 3 个 seed 的配对 t 检验不显著（p ≈ 0.12–0.13）。
- 要给出显著性，可以改用按曲目的配对 bootstrap（同一 test 曲目上比较两种方法），样本量比 seed 大得多。

**按曲目配对 bootstrap（`scripts/bootstrap_note_vs_vote.py`）**：对每个 chunk、每类统计 event TP / 参考数 / 预测数，按曲目求和后有放回重采样曲目（10000 次），各 seed 用同一组重采样，统计量是 seed 平均的 event MA7 差值（note_or − onset_only 投票）。HuQin test 12 首、validation 9 首。
- **更正**：12-20 记录的初步结果（+4.1，p = 0.033）实际是按 chunk（216 个）重采样的：脚本当时没切到 HuQin 配置，退回了 chunk 级，而且 s42 用的是本机 note 的 checkpoint。chunk 级会低估方差，那组数字作废。
- **4 个 seed（12-21，s42 / s2026 / s2027 / s2028，都用报告的 checkpoint：baseline best_e_295 / 170 / 990 / 195，note_or best_e_560 / 270 / 670 / 420）**：

| | s42 | s2026 | s2027 | s2028 | 均值差 | 95% CI | 单侧 p |
|---|---|---|---|---|---|---|---|
| test 投票 / note_or | 68.7 / 70.2 | 68.3 / 72.9 | 67.5 / 69.0 | **72.3 / 70.2** | +1.4 | [−0.0, +6.8] | 0.027 |
| val 投票 / note_or | 61.1 / 62.0 | 59.9 / 61.1 | 61.3 / 61.8 | 63.2 / 65.8 | +1.4 | [−2.4, +6.1] | 0.33 |

- s2028 在 test 上投票反而更高（72.3 对 70.2）。4 个 seed 的平均差值从 3 个 seed 时的 +2.5 降到 +1.4；按曲目 bootstrap 只有 test 单侧勉强显著，val 不显著。**结论：HuQin 上 NoteHead 和强投票基本持平，略好但不稳健，不能作为主要卖点。**
- HuQin baseline s2028 / s2029（8GPU，best_e_195 / 295）test event MI / MA10 / MA7：不投票 51.4 / 28.9 / 41.3、62.2 / 30.8 / 44.0；onset_only 投票 80.0 / 55.0 / 72.3、80.0 / 49.6 / 70.8；val 投票 MA7 63.2、62.5。frame 原始 MI / MA10 / MA7：87.1 / 62.2 / 79.9、87.2 / 59.0 / 78.3；frame PP：54.8 / 35.9 / 49.5（P / R 90.2 / 39.3）、65.7 / 40.7 / 53.1（90.2 / 51.7）。
- Tech99 baseline s2026 / s2027（8GPU，best_e_895 / 730）test：frame 原始 MI / MA / MA-T 91.4 / 80.7 / 78.8、91.5 / 83.9 / 82.4；PP 90.4 / 75.3 / 73.6（P / R 93.2 / 87.8）、90.2 / 80.2 / 78.2（93.9 / 86.9）；event 91.9 / 70.8 / 76.2、91.8 / 74.4 / 79.8（P / R 92.1 / 91.7、92.5 / 91.2）。onset_only 投票后 event MA-T：test 80.1、82.5，val 82.8、82.8。Tech99 同 seed 对照（test / val event MA-T）：s42 note_or 83.8 / 84.2 对投票 81.4 / 81.5；s2026 note_or 80.9 / 82.7 对投票 80.1 / 82.8。
- 投票结果文件：`experiments/analysis/note_voting_huqin_base_s{2028,2029}_{test,validation}.json`；bootstrap：`experiments/analysis/bootstrap_note_vs_vote_huqin_4seed_{test,validation}.json`。

- note_or 和 note 的训练完全相同，判定方式只在推理时起作用。s2026 两者选到同一个 epoch（270），test event 与判定诊断的结果完全一致（80.7 / 53.0 / 72.9）。s42 因为在不同机器上训练，选到第 560 个 epoch（note 是第 285 个）。
- 按 val event MA7 看，最好的 epoch 是第 606 个（s42，64.6）和第 386 个（s2026，64.2），都比按 frame MI 选出的 epoch 高 2–3 个点。

**Tech99 note_or 完整协议 s42（12-19，本机）**：best 第 1325 个 epoch（与 note s42 相同）。test frame 原始 MI / MA / MA-T 91.0 / 83.1 / 81.8，PP 90.7 / 82.0 / 80.6，event 92.1 / 77.6 / 83.8（P / R 92.2 / 92.0），与判定诊断完全一致。同机同 seed 时 note_or 与 note 训练相同，所以以后只需训练 note、两种判定都评测。Tech99 上 note_or（83.8）≈ note 门控相加（84.0）≈ baseline + 投票（s42 83.5，3 seed 均值 82.9）。

**Tech99 note_or s2026（12-20，本机）**：best 第 950 个 epoch。test：

| test | MI | MA | MA-T | P / R |
|---|---|---|---|---|
| frame 原始 | 91.1 | 81.3 | 80.0 | 92.2 / 89.6 |
| frame PP | 90.5 | 78.8 | 78.5 | 93.0 / 88.2 |
| event | 92.1 | 72.7 | 80.9 | 92.3 / 91.9 |

- event per-class：vibrato 84.3、plucks 96.0、UP 88.1、DP 82.8、glissando 93.3、tremolo 23.5、PN 40.7。frame 原始 per-class：84.1 / 95.4 / 86.6 / 82.3 / 92.6 / 88.9 / 38.8。
- val event MI / MA / MA-T：91.8 / 72.4 / 82.7（s42 为 84.2）。
- test event MA-T 比 s42 低 2.9（80.9 对 83.8），主要是 PN（40.7）。同 seed 的 baseline + 投票要等 8GPU 的 Tech99 baseline s2026。

**Tech99 baseline 同协议 s42（`paper_repro_lrfix`，12-19，best 第 990 个 epoch，test）**：frame 原始 MI / MA / MA-T 90.3 / 81.3 / 79.4，PP 89.2 / 75.9 / 74.5，event 91.0 / 70.9 / 76.3（P / R 91.7 / 90.2）。投票后 event test 91.7 / 76.2 / 81.4，val 92.0 / 74.1 / 81.5（不投票的 val 为 91.8 / 72.2 / 82.1）。和同协议的 baseline + 投票比，note_or 的 MA-T test 高 2.4（83.8 对 81.4），val 高 2.7（84.2 对 81.5）。之前说 Tech99 上持平，比的是旧 `paper_repro` 协议的 baseline，不是同协议的对照。

- baseline 的 event 对 seed 很敏感：未投票时 test MA7 s42 为 47.5，s2026 为 35.1。但投票后两个 seed 接近（68.7 / 68.3），说明差别主要在 onset 后处理。

## 6. 相关工作对照（写论文时要用到）

- **Li 等，ISMIR 2022**：在音符内对帧概率求和，再取最大的一类（argmax），单标签、不可学习，并替换掉原来的帧预测。和我们的零参数投票有两处不同：我们只平均活跃帧，并保留所有 ≥ 0.5 的类。两者效果很接近，对比见 4.28（2026-12-26 更正：此处原写“等价”，不准确）。
- **MuQ-LC（arXiv 2611.37483，2026-11 预印本）**：Tech99 test 上 frame MA 88.11 ± 0.26，event MA 81.06 ± 0.24（5 个 seed）。用的是 MuQ 编码器加长上下文，和类别无关的 onset 头，以及基于 onset 前后窗口比较的规则。没有做音符段内池化。
- **NoteHead 和这些工作的区别**：可学习的池化、多标签、有音符级 loss、门控残差融合。

---

## 7. 待办（按优先级）

1. lrfix 下不带 NoteHead 的 baseline：用来拆开优化器修复和 NoteHead 的贡献。
2. 主要模型补跑 seed 2026 和 2027：baseline + Note、FPN、FPN + Note。
3. 可学习 NoteHead 与零参数投票在同一个 checkpoint 上的对比，以及门控固定为 0、各池化成分的消融。
4. 论文报告口径：
   - per-class 表注明各类事件数，同时给出 event MA-T；
   - frame 指标同时报告原始口径和 PP 口径；
   - 让 test.py 生成的报告直接输出 PP 口径的 frame MA（目前只能从 `prepost` 字段算出来）。
5. 可选：在 HuQin 上训练和评估，检验同领域切分下 NoteHead 是否有效；或者针对 PN 和 DP 做按类别的片段重采样。


### 4.11 MuQ-LC + NoteHead（12-21，post hoc，`muqlc/note_head.py`）

> **已更新（12-24）**：本节 MuQ-LC 的 event 数字用了有偏差的 NMS，以 §4.17 为准；MERT 和 frame 数字不受影响。

在冻结的 MuQ-LC 编码器（B1 best，18 s 窗口、6 s 步长，重叠窗口取平均得到逐帧 1024 维特征）上训练 NoteHead（结构同 MERT 版：attention + mean + max 池化 + log 长度，hidden 256）。训练用标注 onset 切出的音符（音符长度上限 3 s），40 个 epoch，AdamW lr 1e-3，按 validation event MA 选 epoch。解码时 onset 侧完全沿用 MuQ-LC 自己的 onset 峰值 + NMS（decoder.json），只把每类的接受规则（Eq. 18–20 的窗口比较）换成"NoteHead 概率 ≥ η'_c"，η'_c 在 validation 上逐类调。另加一个免训练的对照：音符内 seg_active 投票（同一组候选 onset，阈值同样在 validation 上调）。指标用 MuQ-LC 自己的 event 口径（25 Hz，50 ms，逐类一对一）。训练很快：每个 epoch 约 1 秒，整次约 1 分钟。

s42（MuQ-LC 复现 run，best 第 25 个 epoch），event MI / MA / MA-T：

| | val | test |
|---|---|---|
| MuQ-LC 解码器 | 93.3 / 81.2 / 82.1 | 91.7 / 75.1 / 81.6 |
| + 音符内投票 | 94.4 / 83.9 / 85.4 | 93.3 / 77.1 / 84.0 |
| **+ NoteHead** | 94.3 / 84.5 / 85.3 | **94.1 / 79.3 / 87.4** |

- test per-class（解码器 → NoteHead）：vibrato 86.1 → 89.9，plucks 96.4 → 98.0，UP 91.3 → 94.0，DP 87.5 → 93.3，glissando 69.1 → 71.7，tremolo 35.7 → 30.8，PN 59.4 → 77.1。
- 换掉 MuQ-LC 的规则解码器后 test event MA 提高 4.2，PN 提高 17.7；比投票高 2.2。但 val 上 NoteHead 和投票只差 0.6，需要多 seed 确认。
- 原文 MuQ-LC event MA 81.06（3 seed）；我们复现的解码器只有 75.1，加 NoteHead 后 79.3。
- **seed 计划（12-21 预先确定，全部报告）**：MuQ-LC 原文用 42 / 123 / 3407（Sec. 4.2，共用同一个任务适配初始化，只在 B1 续训时换 seed）。我们按原文做法共用 B0_s42，跑 42、123、3407，再加 2026、2027 补到 5 个 seed。每个 seed 跑完自动接 NoteHead 和投票对照（`muqlc/run_all.sh`，B0_INIT）。12-21 先开的 s2026 用的是它自己的 B0，与原文不一致，已中止，目录改名为 `_aborted_*`。
- 全部实验统一 5 个 seed：MERT（HuQin、Tech99）用 42 / 2026 / 2027 / 2028 / 2029，MuQ-LC 用 42 / 123 / 3407 / 2026 / 2027。

**5 个 seed 汇总（12-22，42 / 123 / 3407 / 2026 / 2027，全部共用 B0_s42，均值 ± 样本标准差）**

B2 frame test MA / MI：88.25 / 92.96、87.97 / 92.97、88.09 / 93.20、88.02 / 93.10、85.68 / 91.71，5 seed 均值 87.60 ± 1.08 / 92.79 ± 0.61。原文的 3 个 seed（42 / 123 / 3407）均值 88.10 ± 0.14，原文报告 88.11 ± 0.26，复现一致。s2027 的 frame MA 低 2.4，是明显的离群值。

event MI / MA / MA-T：

| | val | test |
|---|---|---|
| MuQ-LC 解码器 | 93.28 ± 0.35 / 81.13 ± 0.71 / 82.17 ± 0.54 | 91.60 ± 0.26 / 76.54 ± 1.52 / 82.04 ± 0.38 |
| + 音符内投票 | 94.30 ± 0.33 / 83.39 ± 1.23 / 84.32 ± 1.08 | 93.02 ± 0.37 / 78.07 ± 1.52 / 83.90 ± 0.90 |
| **+ NoteHead** | 94.40 ± 0.12 / 84.91 ± 0.62 / 85.05 ± 0.47 | 93.41 ± 0.55 / 78.90 ± 1.75 / 85.84 ± 1.11 |

逐 seed（test event MA / MA-T，解码器 / 投票 / NoteHead）：s42 75.1 / 77.1 / 79.3、81.6 / 84.0 / 87.4；s123 76.5 / 77.6 / 76.4、82.3 / 84.7 / 85.3；s3407 76.8 / 78.7 / 78.4、81.9 / 84.1 / 85.5；s2026 78.9 / 80.4 / 81.3、82.6 / 84.3 / 86.6；s2027 75.4 / 76.5 / 79.0、81.8 / 82.3 / 84.6。

配对 t 检验（5 seed，双侧）：

| 差值 | test MI | test MA | test MA-T | val MI | val MA | val MA-T |
|---|---|---|---|---|---|---|
| NoteHead − 解码器 | +1.80（p 0.0005） | +2.36（p 0.034） | +3.80（p 0.002） | +1.11（p 0.0007） | +3.79（p 0.0006） | +2.88（p 0.0001） |
| NoteHead − 投票 | +0.39（p 0.050） | +0.83（p 0.29） | +1.94（p 0.014） | +0.09（p 0.43） | +1.52（p 0.052） | +0.73（p 0.23） |

- test per-class 均值（解码器 / 投票 / NoteHead）：vibrato 85.6 / 87.8 / 89.2，plucks 96.2 / 97.4 / 97.5，UP 91.3 / 94.1 / 94.0，DP 86.3 / 83.6 / 90.5，glissando 69.0 / 69.4 / 68.5，tremolo 43.5 / 43.1 / 37.2，PN 63.7 / 71.0 / 75.3。
- NoteHead 对 MuQ-LC 解码器在 5 个 seed、两个划分、三个指标上全部提高，配对检验都显著。
- 对投票：test MA-T 5 个 seed 全部更高（+0.6 到 +3.3，p 0.014），val MA 5 个 seed 全部更高（+0.2 到 +3.2，p 0.052）。含 tremolo 的 test MA 不稳（−1.1 到 +2.4），原因是 test tremolo 只有 11 个事件，NoteHead 在这一类平均低 6 个点。
- event MA（解码器）复现只有 76.5，原文 81.06，差距仍在。

**Tech99 note_or s2027（12-22，本机）**：best 第 85 个 epoch（很早）。test：

| test | MI | MA | MA-T | P / R |
|---|---|---|---|---|
| frame 原始 | 90.9 | 83.4 | 81.8 | 91.8 / 89.4 |
| frame PP | 89.8 | 80.5 | 79.2 | 92.6 / 87.2 |
| event | 91.0 | 74.9 | 82.4 | 90.2 / 91.8 |

- event per-class：vibrato 84.0、plucks 95.0、UP 86.2、DP 82.8、glissando 88.2、tremolo 29.6、PN 58.5。frame 原始 per-class：84.9 / 94.8 / 86.7 / 86.1 / 90.3 / 93.2 / 47.7。
- val event MI / MA / MA-T：90.7 / 70.0 / 79.7。
- 同 seed 对照（test / val event MA-T）：note_or 82.4 / 79.7，baseline s2027 + 投票 82.5 / 82.8。这个 seed 上 note_or 在 test 与投票持平，val 低 3.1。Tech99 MERT 目前 3 个 seed（s42 / s2026 / s2027）note_or − 投票的 test 差值为 +2.4 / +0.8 / −0.1。

**HuQin note_or s2029（12-21，8GPU，best 第 675 个 epoch）**，test：frame 原始 MI / MA10 / MA7 86.9 / 60.1 / 79.4；PP 83.3 / 57.0 / 75.2（P / R 89.3 / 78.0）；event 80.8 / 50.9 / 69.2（P / R 81.6 / 80.0）。event per-class：Normal 85.8、Vibrato 79.0、UPort 64.4、DPort 66.2、Trill 80.0、DTG 70.6、Tremolo 38.1、Pizz 0、DianG 25.0、PaoG 0。val event 72.2 / 51.1 / 65.5。

**HuQin 按曲目配对 bootstrap，5 个 seed（12-22，s2029 用 baseline best_e_295、note_or best_e_675，其余同 4 seed）**，event MA7：

| | s42 | s2026 | s2027 | s2028 | s2029 | 均值差 | 95% CI | 单侧 p |
|---|---|---|---|---|---|---|---|---|
| test 投票 / note_or | 68.7 / 70.2 | 68.3 / 72.9 | 67.5 / 69.0 | 72.3 / 70.2 | 70.8 / 69.2 | +0.76 | [−0.47, +6.90] | 0.093 |
| val 投票 / note_or | 61.1 / 62.0 | 59.9 / 61.1 | 61.3 / 61.8 | 63.2 / 65.8 | 62.4 / 65.5 | +1.69 | [−0.86, +4.98] | 0.14 |

- 跨 seed 配对 t 检验（双侧）：test p 0.56，val p 0.030（val 5 个 seed 全部 note_or 更高）。
- **结论（5 seed）**：HuQin 上 NoteHead 与强投票在 test 上没有显著差别（2 个 seed 投票更高）；val 一致略高但按曲目 bootstrap 不显著。论文中 HuQin 只能写"与投票相当"。
- 文件：`experiments/analysis/bootstrap_note_vs_vote_huqin_5seed_{test,validation}.json`。

### 4.12 NoteHead 有没有必要：事后训练、与投票融合、赢在哪里（12-22）

> **已更新（12-24）**：本节 MuQ-LC 的 event 数字用了有偏差的 NMS，以 §4.17 为准；MERT 和 frame 数字不受影响。

所有方案在看 test 之前定好，全部 seed 都报告；选择只用验证集。

**(1) 冻结 MERT 上事后训练 NoteHead**（`scripts/posthoc_note.py train --feat --no_vote --segs mix`，按 val event 子集 MA 选 epoch；`--no_vote` 是 12-22 新加的，和 MuQ-LC 版一样不输入投票结果）。s42 先试了默认设置（从投票出发学修正量）：HuQin test 68.8 对投票 68.7，没有收益，所以改用 `--no_vote`。test event 子集 MA（投票 / 事后 NoteHead）：

| | s42 | s2026 | s2027 | s2028 | s2029 | 均值 |
|---|---|---|---|---|---|---|
| HuQin MA7 | 68.7 / 69.5 | 68.3 / 67.9 | 67.5 / 66.6 | 72.3 / 68.2 | 70.8 / 71.8 | 69.5 / 68.8 |
| Tech99 MA-T | 81.4 / 81.6 | 80.1 / 81.4 | 82.5 / 81.9 | — | — | 81.3 / 81.6 |

- **在冻结的 MERT 上事后训练不比投票好**。原因同 4.9：MERT baseline 训练 2000 个 epoch，训练集上几乎完美，冻结特征上学不到测试时需要的纠错（训练 loss 几个 epoch 就降到 0.05）。MuQ-LC 上事后训练有效（4.11），所以"即插即用"只在 MuQ-LC 上成立；MERT 上 NoteHead 需要端到端训练。
- 结果：`experiments/analysis/posthoc_note/{hq,t99}_base_s*_feat_novote.json`、`try_hq_base_s42_feat*.json`。

**(2) 投票 + NoteHead 融合**：音符向量 = w · NoteHead + (1 − w) · 投票，w ∈ {0, 0.25, 0.5, 0.75, 1}，在验证集上选 w，test 只测一次。

- MuQ-LC（`muqlc/note_combo.py`，按 val event MA 选 w，5 seed 选到 0.75 / 0.75 / 1 / 0.75 / 0.75）。test event MI / MA / MA-T：投票 93.02 / 78.07 / 83.90，NoteHead 93.41 / 78.90 / 85.84，**融合 93.57 ± 0.39 / 79.19 ± 1.22 / 86.40 ± 0.95**。融合 − 投票：MA +1.12（p 0.14），MA-T +2.50（p 0.003），MI +0.55（p < 0.001）。融合 − NoteHead：MA-T +0.56（p 0.10），val MA +0.32（p 0.021）。
- MERT（`scripts/combo_note_vote_mert.py`，在同一个 note_or 模型里融合它自己的 NoteHead 与对它自己帧输出的投票，按 val event 子集 MA 选 w）：HuQin 选到 0.75 / 0 / 1 / 1 / 0.5，test MA7 69.55，低于 note_or 本身（70.29）；Tech99 选到 1 / 0.75 / 0.5，82.45 对 82.37。**MERT 上融合没有收益**，w 在 seed 间也不稳定。
- 结果：`runs/guzheng/muqlc_repro/onset_s*/note_head_s*/combo.json`、`experiments/analysis/combo/*.json`。

**(3) 同一个模型内比较：NoteHead 判定 vs 对自己的帧输出投票**（来自 (2) 的 w = 1 和 w = 0，排除了"模型不同"的因素），test event：

| | 投票（同模型） | NoteHead | 差值（逐 seed） | 配对 t |
|---|---|---|---|---|
| HuQin MA7（5 seed） | 68.31 | 70.29 | +1.98（−0.6 / +4.3 / +2.3 / +2.7 / +1.3） | p 0.071 |
| HuQin MI | 79.63 | 80.49 | +0.86（5 个 seed 都 > 0） | p 0.002 |
| Tech99 MA-T（3 seed） | 82.20 | 82.37 | +0.17（−0.1 / −0.1 / +0.7） | p 0.57 |

- HuQin per-class（投票 / NoteHead）：Tremolo 34.7 / 42.8，Trill 80.1 / 82.8，DPort 64.2 / 66.3，Vibrato 75.8 / 77.3，DTG 74.0 / 72.7，其余持平。
- Tech99 per-class：PN 46.3 / 51.1，glissando 94.7 / 91.6，tremolo 35.0 / 31.1，其余持平。
- HuQin val MA7 62.41 / 63.25（4 / 5 个 seed 更高）。
- 和 baseline 模型上的投票（4.9 后的 5-seed bootstrap，69.5）比，note_or 只高 0.8；但同一模型内比高 2.0。说明联合训练 NoteHead 的模型，其帧输出上的投票反而更差（68.3 对 69.5），NoteHead 的判定在同一模型里是更好的读出方式。

**(4) MuQ-LC 上 NoteHead 赢在哪里**（5 seed 合并，test，每 seed 平均）：

- 召回（投票 / NoteHead）：DP 78.7 / 89.3（多检出约 1.6 个 / seed，共 15 个），vibrato 88.5 / 89.6；UP 93.7 / 91.1、tremolo 47.3 / 38.2 投票更好。
- 误报（投票 / NoteHead）：PN 18.2 / 13.6，vibrato 28.8 / 25.0，UP 3.8 / 2.0；glissando 7.8 / 11.2 更多。
- 按音符时长（非 plucks 类）：0.2–0.4 s 的音符召回 80.6 / 87.6，其余时长差别 ≤ 1.2。

**小结**：
- 音符层面的判定（投票或 NoteHead）相对规则 / 逐帧解码是大而稳定的提升，这是主要结论。
- NoteHead 相对投票的收益和乐器、backbone 有关：拉弦乐器 HuQin（技法在音符持续过程中展开，如 Tremolo、Trill）同模型内 +2.0；弹拨乐器 Tech99（技法主要由起音决定）基本持平；MuQ-LC 上稳定 +1.9 MA-T，主要来自 DP、vibrato 和更少的 PN 误报，以及 0.2–0.4 s 的短音符。
- 融合只在 MuQ-LC 上有小幅收益，不作为主方法。

### 4.13 Tech99 5 seed 收齐，全部改为按曲目检验（12-23）

> **已更新（12-24）**：本节 MuQ-LC 的 event 数字用了有偏差的 NMS，以 §4.17 为准；MERT 和 frame 数字不受影响。

s2028 / s2029 由 8GPU 跑完并同步（commit 5fbda5a，工作区干净）。checkpoint：baseline s2028 best_e_1410、s2029 best_e_470；note_or s2028 best_e_935、s2029 best_e_140。

test，MI / MA / MA-T，括号内 P / R：

| run | frame 原始 | frame PP | event | val event |
|---|---|---|---|---|
| baseline s2028 | 90.8 / 82.3 / 80.4（91.8 / 89.3） | 89.7 / 77.7 / 78.9（93.3 / 86.4） | 91.3 / 74.6 / 79.5（92.0 / 90.6） | 91.2 / 70.7 / 82.5 |
| baseline s2029 | 90.9 / 80.4 / 78.5（92.3 / 89.2） | 89.6 / 76.3 / 73.9（93.4 / 86.0） | 91.6 / 70.4 / 76.8（92.0 / 91.2） | 91.0 / 69.0 / 80.6 |
| note_or s2028 | 90.5 / 82.5 / 81.1（91.1 / 89.6） | 90.2 / 81.8 / 80.5（92.0 / 88.5） | 91.6 / 75.8 / 82.4（91.2 / 92.0） | 91.8 / 75.1 / 81.5 |
| note_or s2029 | 90.7 / 81.7 / 80.5（91.5 / 89.3） | 89.9 / 79.6 / 78.6（92.3 / 87.6） | 91.6 / 75.9 / 80.6（90.9 / 92.4） | 91.6 / 74.8 / 83.5 |

event per-class（vibrato / plucks / UP / DP / glissando / tremolo / PN）：baseline s2028 81.6 / 95.3 / 83.2 / 82.8 / 95.0 / 45.5 / 39.1；baseline s2029 82.7 / 95.6 / 88.4 / 71.4 / 95.9 / 32.0 / 26.7；note_or s2028 82.7 / 95.4 / 87.7 / 80.0 / 94.6 / 36.4 / 54.0；note_or s2029 81.9 / 95.8 / 89.2 / 86.7 / 91.9 / 47.6 / 37.9。

**5 seed 汇总**（42 / 2026 / 2027 / 2028 / 2029，test，均值 ± 样本标准差）：

| | frame 原始 | frame PP | event |
|---|---|---|---|
| baseline | 91.0 ± 0.5 / 81.7 ± 1.4 / 79.9 ± 1.6 | 89.8 ± 0.5 / 77.1 ± 1.9 / 75.8 ± 2.5 | 91.5 ± 0.4 / 72.2 ± 2.1 / 77.7 ± 1.8 |
| baseline + 投票 | — | — | 92.1 ± 0.3 / 75.5 ± 1.6 / 81.1 ± 1.1 |
| note_or | 90.9 ± 0.2 / 82.4 ± 0.9 / 81.0 ± 0.8 | 90.2 ± 0.4 / 80.6 ± 1.4 / 79.5 ± 1.0 | 91.7 ± 0.5 / 75.4 ± 1.8 / 82.0 ± 1.3 |
| 冻结 baseline + 事后 NoteHead | — | — | 92.2 ± 0.3 / 76.2 ± 1.2 / 81.7 ± 0.4 |

event MA-T：note_or − baseline +4.29（跨 seed 配对 t，p 0.008），投票 − baseline +3.38（p 0.003）。同模型融合 82.06 ± 1.34，对 note_or 无收益。

**NoteHead − 投票，按曲目 bootstrap**（10000 次，双侧 p）。`bootstrap_note_vs_vote.py` 新增 Tech99 的曲目映射（按文件名顺序切块，逐块核对标签），不再退回 chunk 级；新增 `--same_model`。MuQ-LC 用新脚本 `muqlc/bootstrap_note.py`，之前 4.11 / 4.12 的 MuQ-LC p 值只反映 seed 波动，没有考虑只有 10 首曲目。

| 对比（event 子集 MA） | 划分 | 差值 | 95% CI | bootstrap p | 跨 seed t 检验 p |
|---|---|---|---|---|---|
| Tech99 MERT，对 baseline 投票 | test（10 首） | +0.91 | [−6.74, +2.47] | 0.81 | 0.097 |
| | val（10 首） | −0.71 | [−2.16, +0.37] | 约 0.17 | 0.53 |
| Tech99 MERT，同模型投票 | test | +0.49 | [−3.67, +1.74] | 0.51 | 0.47 |
| | val | +1.35 | [−0.41, +2.49] | 0.13 | 0.22 |
| HuQin MERT，对 baseline 投票 | test（12 首） | +0.76 | [−0.47, +6.90] | 0.19 | 0.56 |
| | val（9 首） | +1.69 | [−0.86, +4.98] | 0.29 | 0.026 |
| HuQin MERT，同模型投票 | test | +1.98 | [−0.01, +2.71] | 0.052 | 0.071 |
| | val | +0.84 | [−0.12, +2.24] | 0.082 | 0.25 |
| MuQ-LC（Tech99），投票 | test | +1.94 | [+0.17, +13.92] | 0.036 | 0.014 |
| | val | +0.73 | [−2.78, +2.97] | 0.48 | 0.23 |

MuQ-LC NoteHead − 规则解码器：test MA-T +3.80 [+1.43, +5.92] p 0.001，MA +2.36 [+0.27, +4.91] p 0.025，MI +1.80 p < 0.001；val MI +1.11 p < 0.001，MA +3.79 p 0.051，MA-T +2.88 p 0.11。投票 − 规则解码器：test MI +1.42 p < 0.001，但 MA-T +1.86 p 0.25（CI 很宽）。

- **更正 4.11 / 4.12 的说法**：NoteHead 相对投票"在 MuQ-LC 上稳定更好"说得过强。test MA-T 过曲目级检验（p 0.036），但 val 不过，MA 和 MI 都不过；表里做了 10 次比较，没有校正多重比较，校正后不显著。
- 4.12 的"拉弦乐器收益大、弹拨乐器持平"是事后解释：两个数据集的差异没有直接检验，HuQin 同模型 +1.98 自身也只是边缘显著。只能写成假设。
- 可以放心写的：判定放到音符层面（投票或 NoteHead）明显好于逐帧读出；NoteHead 与投票相当，点估计多数为正。
- CI 很宽且不对称，因为 test 里 DP 只有 15 个、PN 32 个事件，集中在少数曲目；重采样漏掉这些曲目时该类 F1 会直接变成 0。
- 文件：`experiments/analysis/bootstrap_note_vs_vote_tech99_5seed_*.json`、`bootstrap_note_vs_vote_samemodel_*_5seed_*.json`、`bootstrap_muqlc_5seed_*.json`。

### 4.14 NoteHead 消融（12-24，冻结 MuQ-LC 特征，5 seed，方案见 `plan_1224_three_experiments.md`）

> **已更新（12-24）**：本节 MuQ-LC 的 event 数字用了有偏差的 NMS，以 §4.17 为准；MERT 和 frame 数字不受影响。

`muqlc/run_1224.sh` 第 1 部分，汇总 `muqlc/ablate_summary.py` → `experiments/analysis/note_head_ablation.json`。full 与 4.11 的结果逐位一致。这里只重训 NoteHead，编码器和 frame 输出不变，所以只列 event。均值 ± 样本标准差，括号内为与 full 按 seed 配对的差值。

| 变体 | val MI / MA / MA-T | test MI | test MA | test MA-T | test P / R |
|---|---|---|---|---|---|
| full（att + mean + max + 长度） | 94.40 / 84.91 / 85.05 | 93.41 ± 0.55 | 78.90 ± 1.75 | 85.84 ± 1.11 | 94.7 / 92.2 |
| 只用 attention | 94.27 / 84.76 / 84.70 | 93.42 ± 0.19 | 77.83 ± 1.24（−1.06） | 85.12 ± 0.52（−0.73） | 94.9 / 92.0 |
| 只用 mean | 94.21 / 84.62 / 84.58 | 93.49 ± 0.32 | 78.23 ± 1.46（−0.67） | 85.18 ± 0.89（−0.66） | 94.6 / 92.4 |
| 只用 max | 94.49 / 84.91 / 85.25 | 93.50 ± 0.41 | 79.63 ± 1.11（+0.74） | 85.75 ± 1.11（−0.09） | 94.6 / 92.4 |
| 去掉长度 | 94.27 / 84.89 / 84.83 | 93.34 ± 0.31 | 78.66 ± 1.31（−0.23） | 85.64 ± 0.83（−0.21） | 94.5 / 92.2 |
| 训练用预测 onset | 94.39 / 84.16 / 84.67 | 93.64 ± 0.29 | 78.91 ± 1.68（+0.02） | 85.57 ± 0.65（−0.27） | 95.0 / 92.4 |
| 训练混用两种 onset | 94.29 / 84.72 / 84.92 | 93.56 ± 0.41 | 78.44 ± 2.07（−0.46） | 84.59 ± 2.44（−1.25） | 95.1 / 92.1 |

- **NoteHead 对这些设计选择不敏感**：所有变体与 full 相差不超过约 1.3 个点，与 seed 波动同一量级。只用 max 就和 full 持平；attention 和长度没有可见的单独贡献。
- 24 次 MA / MA-T 比较里未校正 p < 0.05 的有 4 个（val：mean MA-T、pred MA；test：att MA、mean MA-T），只有"只用 mean"的 MA-T 在 val（−0.47，p 0.02）和 test（−0.66，p 0.04）上都偏低，说明只取平均可能略差，但幅度小，校正多重比较后不显著。t 检验也只反映 seed 波动。
- 论文里不能声称 attention 池化是关键；可以写"对池化方式稳健"。主方法仍为 full（预先规定）。
- test per-class（vibrato / plucks / UP / DP / glissando / tremolo / PN）：full 89.2 / 97.5 / 94.0 / 90.5 / 68.5 / 37.2 / 75.3；att 88.7 / 97.7 / 94.3 / 85.2 / 67.3 / 34.1 / 77.4；mean 89.5 / 97.7 / 94.4 / 88.8 / 67.2 / 36.5 / 73.7；max 89.0 / 97.7 / 93.9 / 91.1 / 67.9 / 42.9 / 74.9；nolen 89.0 / 97.5 / 94.6 / 90.3 / 68.0 / 36.8 / 74.3；pred 89.4 / 97.8 / 93.5 / 88.8 / 68.5 / 39.0 / 75.5；mix 89.4 / 97.9 / 93.8 / 87.6 / 67.6 / 41.6 / 71.2。

### 4.15 Tech99 按曲目 5 折交叉验证（12-24，MuQ-LC，99 首各测一次）

> **已更新（12-24）**：本节 MuQ-LC 的 event 数字用了有偏差的 NMS，以 §4.17 为准；MERT 和 frame 数字不受影响。

方案开跑前写在 `plan_1224_three_experiments.md`：每折从预训练 MuQ 重新训练 B0 / B1 / onset 头（seed 42，train 69–70 首），解码器和阈值在该折 val（10 首）上调，NoteHead 5 个 seed。99 首测试结果合并计数。结果 `experiments/analysis/bootstrap_muqlc_cv5_{test,validation}.json`，运行目录 `runs/tech99_cv5/fold{0..4}`。

test event（合并 99 首；NoteHead / 融合为 5 个 NoteHead seed 的均值 ± 样本标准差，规则解码器和投票不含 NoteHead，只有一个值）：

| | MI | MA | MA-T | P / R | vibrato | plucks | UP | DP | glissando | tremolo | PN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 规则解码器 | 91.68 | 71.43 | 76.64 | 91.8 / 91.6 | 82.1 | 96.3 | 90.6 | 82.9 | 67.6 | 40.2 | 40.3 |
| 投票 | 91.99 | 71.82 | 77.15 | 92.4 / 91.6 | 83.2 | 96.6 | 90.4 | 82.7 | 65.9 | 39.8 | 44.0 |
| **NoteHead** | 92.67 ± 0.13 | 72.91 ± 0.23 | 79.52 ± 0.28 | 93.6 / 91.8 | 84.4 | 96.9 | 92.4 | 86.9 | 66.1 | 33.2 | 50.3 |
| 融合 | 92.53 ± 0.19 | 72.64 ± 0.28 | 78.99 ± 0.18 | 93.5 / 91.6 | 84.1 | 96.9 | 92.0 | 86.0 | 65.3 | 34.5 | 49.6 |

按曲目配对 bootstrap（99 首，10000 次，双侧）：

| 对比 | MI | MA | MA-T |
|---|---|---|---|
| **NoteHead − 投票** | +0.68 [+0.41, +0.97] p < 0.001 | +1.09 [−0.29, +2.59] p 0.12 | **+2.37 [+1.06, +3.91] p 0.0004（预定的主要比较）** |
| NoteHead − 规则解码器 | +0.99 [+0.65, +1.34] p < 0.001 | +1.47 [−0.07, +3.32] p 0.059 | +2.88 [+1.57, +4.42] p < 0.001 |
| 投票 − 规则解码器 | +0.30 [+0.02, +0.58] p 0.033 | +0.38 [−0.63, +1.54] p 0.47 | +0.51 [−0.46, +1.48] p 0.29 |

逐折 test event MI / MA / MA-T（NoteHead 为 5 seed 均值）和 frame：

| 折 | 规则解码器 | 投票 | NoteHead | NoteHead − 投票 MA-T | B2 frame MI / MA（25 Hz） | frame 原始 MI / MA（75 Hz） | P / R | frame PP |
|---|---|---|---|---|---|---|---|---|
| 0 | 92.0 / 71.0 / 78.3 | 92.4 / 72.0 / 78.3 | 92.8 / 71.1 / 79.4 | +1.1 | 92.2 / 83.3 | 91.9 / 82.7 | 92.2 / 91.3 | 69.4 / 36.2 |
| 1 | 91.1 / 72.1 / 74.7 | 91.8 / 72.6 / 75.5 | 92.3 / 73.9 / 77.3 | +1.8 | 91.8 / 82.3 | 91.5 / 81.9 | 91.0 / 91.7 | 71.9 / 44.1 |
| 2 | 90.2 / 68.5 / 74.9 | 90.4 / 68.5 / 75.2 | 91.8 / 70.0 / 79.3 | +4.1 | 89.0 / 80.3 | 88.8 / 80.0 | 88.6 / 88.9 | 69.9 / 52.6 |
| 3 | 92.9 / 76.3 / 79.7 | 93.0 / 75.4 / 78.9 | 93.4 / 76.1 / 80.3 | +1.4 | 90.4 / 82.7 | 90.3 / 82.6 | 90.5 / 89.9 | 73.6 / 45.6 |
| 4 | 92.4 / 67.0 / 71.5 | 92.6 / 71.0 / 76.1 | 93.0 / 72.9 / 78.4 | +2.3 | 90.1 / 77.4 | 89.8 / 77.2 | 89.7 / 89.8 | 67.1 / 46.5 |

（frame PP 对 MuQ-LC 没有意义，见 4.7。）

- **主要比较成立**：在 MuQ-LC + Tech99 上，NoteHead 的 event MA-T 比投票高 2.37，5 折方向一致。这取代 4.13 里"MuQ-LC 上校正后不显著"的判断（那时只有 10 首曲目）。
- **适用范围**：只在这个 backbone 和数据集上成立；MERT 上（4.13）仍是相当。含 tremolo 的 MA 提高不显著，因为 tremolo 变差（39.8 → 33.2，77 个事件）。
- 提升主要来自 PN（+6.3）、DP（+4.2）、UP（+2.0）和 vibrato（+1.2）。
- **投票对规则解码器的优势在这里很小**（MA-T +0.51，不显著）。4.13 的"投票或 NoteHead 都明显好于逐帧读出"对 MERT 成立，对 MuQ-LC 的规则解码器只有 NoteHead 成立。
- 局限：每折编码器只有 1 个 seed；各折训练集有重叠，bootstrap 不反映重新训练编码器的波动。合并数字比官方划分低（训练曲目更少、测试曲目不同），不能和已发表结果直接比。val 上的差值（MA-T +2.12）参与了选 epoch 和调阈值，不作为证据。

### 4.16 HuQin 上的 MuQ-LC（12-24，10 类，5 seed：42 / 123 / 3407 / 2026 / 2027，共用 B0_s42）

> **已更新（12-24）**：本节 MuQ-LC 的 event 数字用了有偏差的 NMS，以 §4.17 为准；MERT 和 frame 数字不受影响。

超参数与 Tech99 完全相同，划分与 MERT HuQin 相同（test 12 首）。目录 `runs/huqin_muqlc`，检验 `experiments/analysis/bootstrap_muqlc_huqin_5seed_{test,validation}.json`。

event（MuQ-LC 协议：25 Hz、50 ms、整首匹配），均值 ± 样本标准差：

| | test MI | test MA10 | test MA7 | test P / R | val MI / MA10 / MA7 |
|---|---|---|---|---|---|
| 规则解码器 | 72.34 ± 1.10 | 47.76 ± 1.51 | 64.76 ± 0.72 | 70.8 / 74.1 | 66.4 / 54.9 / 60.8 |
| 投票 | 74.96 ± 0.81 | 48.48 ± 3.16 | 66.03 ± 2.67 | 78.1 / 72.2 | 68.9 / 58.4 / 65.3 |
| NoteHead | 76.50 ± 0.80 | 53.78 ± 3.51 | 67.89 ± 2.09 | 79.1 / 74.1 | 68.6 / 57.9 / 64.9 |
| 融合 | 76.13 ± 0.93 | 50.41 ± 2.42 | 67.89 ± 2.10 | 78.8 / 73.7 | 69.4 / 60.1 / 66.6 |

test MA7 逐 seed（规则解码器 / 投票 / NoteHead）：64.0 / 68.3 / 66.9、64.8 / 65.5 / 67.9、65.1 / 61.8 / 66.1、64.2 / 66.1 / 67.2、65.7 / 68.4 / 71.4。

test per-class（Normal / Vibrato / UPort / DPort / Trill / DTG / Tremolo / Pizz / DianG / PaoG）：规则解码器 77.4 / 72.9 / 61.4 / 60.3 / 72.0 / 43.7 / 65.6 / 2.9 / 21.4 / 0；投票 79.5 / 74.8 / 64.6 / 64.2 / 77.5 / 46.8 / 54.8 / 2.4 / 20.3 / 0；NoteHead 79.8 / 77.1 / 67.3 / 68.8 / 82.8 / 42.8 / 56.4 / 37.8 / 24.8 / 0。

frame test（NoteHead 不改变 frame 输出）：25 Hz B2 MI / MA10 / MA7 86.74 ± 0.30 / 58.80 ± 0.40 / 77.49 ± 0.23；75 Hz 原始 86.28 / 58.60 / 77.10（P / R 86.4 / 86.1），per-class 88.0 / 93.1 / 70.5 / 81.3 / 82.8 / 36.8 / 87.1 / 0 / 46.3 / 0；PP 53.58 / 34.62 / 44.29（P / R 76.7 / 41.2，对 MuQ-LC 没有意义，见 4.7）。

按曲目配对 bootstrap（双侧 p）：

| 对比 | test MI | test MA10 | test MA7（预定主要指标） | val MA7 |
|---|---|---|---|---|
| **NoteHead − 投票** | +1.54 [+0.76, +2.24] p < 0.001 | +5.29 [+0.35, +6.58] p 0.015 | **+1.86 [−0.30, +4.56] p 0.10** | −0.40 p 0.75 |
| NoteHead − 规则解码器 | +4.15 p < 0.001 | +6.01 p 0.008 | +3.12 [+0.83, +10.10] p 0.004 | +4.03 p 0.036 |
| 投票 − 规则解码器 | +2.61 p < 0.001 | +0.72 p 0.24 | +1.26 [+0.36, +6.56] p 0.009 | +4.43 p < 0.001 |

- **主要指标上 NoteHead 与投票没有显著差别**（MA7 +1.86，p 0.10；5 个 seed 里 4 个更高；val 上略低）。test MI 显著更高，但 val MI 为 −0.27，不一致。
- MA10 的 +5.29 主要来自 Pizz（test 只有 4 个事件），不能引用。
- 音符层面判定（投票或 NoteHead）好于规则解码器，在 HuQin 上也成立，NoteHead 的差值更大。
- **MuQ-LC 没有让 HuQin 的 event 更好**：MERT note_or 为 MI 80.5 / MA7 70.3，MuQ-LC + NoteHead 为 76.5 / 67.9。两边事件协议不同（75 Hz 5 s 切块对 25 Hz 整首），只能粗略对照；没有证据表明它的 onset 头缓解了 HuQin 的 onset 瓶颈。frame MA7 也略低（原始 77.1，MERT 约 79）。

**四组设置汇总：NoteHead − 投票（event 子集 MA，test）**：MuQ-LC Tech99 5 折 +2.37（p 0.0004），MuQ-LC HuQin +1.86（p 0.10），MERT HuQin +0.76（p 0.19），MERT Tech99 +0.91（p 0.81）。点估计都为正，只有 99 首的交叉验证显著。

### 4.17 MuQ-LC 的 NMS 修正与全部重跑（12-24，**取代 4.7、4.11–4.16 中所有 MuQ-LC 的 event 数字**）

> **已更新（12-25）**：本节的 Tech99 5 折（每折 1 个编码器 seed）以 §4.24 为准，HuQin 以 §4.22 为准。

方案 `experiments/plan_1224_nms_fix.md`，脚本 `muqlc/run_nms80.sh`，目录 `runs/muqlc_nms80/`，结果 `experiments/analysis/bootstrap_muqlc_nms80_{tech99,cv5,huqin}_{test,validation}.json`、`note_head_ablation_nms80.json`。编码器和 frame 数字不变。

**原因**：原文写 "80-ms NMS"，没写边界。旧代码要求候选间隔 > 80 ms，25 Hz 下实际是 ≥ 120 ms。训练集 95% 的 glissando 相邻间隔小于 120 ms，候选 onset 被删，test glissando 只有 69.0（原文 87.66）。现在间隔 ≥ 80 ms 就保留。另外按原文附录 C 加上训练窗口加权采样和验证间隔（按预定规则只看 val 选定：83.70 对 83.53）。旧结果可用 `MUQLC_NMS=gt` 复现。

**与原文对照（规则解码器）**：见下表。只取原文的 3 个 seed（42 / 123 / 3407）时，新实现 test 为 92.38 / 79.61，加 NoteHead 为 94.67 / 81.81。val 已达到原文水平，test 仍低约 1–2 点，差在 UP、DP、PN 等小类。注意：决定 NMS 边界时已经看过 test，依据是训练集间隔和 val，但不能说 test 完全未参与。

| | val event MA | test event MI / MA |
|---|---|---|
| 原文，3 seed | 83.06 | 92.74 / 81.06 |
| 旧实现，5 seed | 81.13 | 91.60 / 76.54 |
| 新实现，5 seed | 83.70 | 92.13 / 79.41 |
| 新实现 + NoteHead，5 seed | 88.62 | 94.64 / 82.00 |

**event，test（均值 ± 样本标准差；CV 的规则解码器和投票只有一个值）**

| 设置 | 方法 | MI | MA（HuQin 为 MA10） | MA-T / MA7 | P / R |
|---|---|---|---|---|---|
| Tech99 官方，10 首 | 规则解码器 | 92.13 ± 0.42 | 79.41 ± 1.20 | 85.28 ± 0.22 | 90.8 / 93.5 |
| | 投票 | 94.11 ± 0.31 | 80.15 ± 1.07 | 87.02 ± 0.83 | 94.2 / 94.1 |
| | NoteHead | 94.64 ± 0.40 | 82.00 ± 0.71 | 89.60 ± 0.67 | 94.6 / 94.6 |
| Tech99 5 折，99 首 | 规则解码器 | 92.27 | 75.36 | 80.17 | 91.5 / 93.0 |
| | 投票 | 93.04 | 76.61 | 81.46 | 92.5 / 93.6 |
| | NoteHead | 93.60 ± 0.17 | 77.06 ± 0.51 | 83.62 ± 0.43 | 93.4 / 93.8 |
| HuQin，12 首 | 规则解码器 | 75.21 ± 1.03 | 48.09 ± 2.10 | 65.16 ± 2.40 | 72.0 / 78.8 |
| | 投票 | 77.22 ± 0.96 | 48.01 ± 2.67 | 66.28 ± 3.54 | 79.1 / 75.5 |
| | NoteHead | 79.06 ± 1.17 | 51.69 ± 3.21 | 67.42 ± 3.61 | 80.2 / 77.9 |

per-class test（规则解码器 / 投票 / NoteHead）：
- 官方：vibrato 85.5 / 87.5 / 89.6，plucks 95.6 / 97.6 / 97.8，UP 90.8 / 93.6 / 92.9，DP 86.8 / 83.0 / 93.3，glissando 89.6 / 90.9 / 89.0，tremolo 44.2 / 38.9 / 36.4，PN 63.3 / 69.5 / 74.9。
- 5 折：vibrato 82.0 / 83.5 / 84.7，plucks 95.9 / 96.7 / 97.0，UP 90.4 / 90.4 / 91.8，DP 83.4 / 84.7 / 88.5，glissando 89.1 / 89.5 / 89.0，tremolo 46.5 / 47.5 / 37.7，PN 40.3 / 44.0 / 50.7。
- HuQin：Normal 81.8 / 83.6 / 84.0，Vibrato 71.8 / 73.6 / 76.5，UPort 60.7 / 62.5 / 66.1，DPort 60.9 / 64.5 / 69.2，Trill 73.3 / 72.4 / 80.7，DTG 42.6 / 48.6 / 41.6，Tremolo 65.1 / 58.7 / 53.9，Pizz 2.9 / 0 / 31.6，DianG 21.9 / 16.1 / 13.3，PaoG 0 / 0 / 0。

**按曲目配对 bootstrap（10000 次，双侧），MA-T / MA7**

| 设置 | NoteHead − 投票 | NoteHead − 规则解码器 | 投票 − 规则解码器 |
|---|---|---|---|
| **5 折，99 首（预定主要比较）** | **+2.15 [+0.93, +3.52] p < 0.001** | +3.45 [+2.19, +4.79] p < 0.001 | +1.29 [+0.31, +2.27] p 0.009 |
| 官方，10 首 | +2.58 [−0.32, +13.54] p 0.071 | +4.32 [+0.73, +7.16] p 0.025 | +1.75 [−11.31, +4.07] p 0.25 |
| HuQin，12 首 | +1.14 [−2.12, +4.77] p 0.49 | +2.26 [−0.88, +12.02] p 0.19 | +1.12 [+0.23, +7.62] p 0.014 |

- **主要结论不变**：5 折上 NoteHead 仍显著高于投票，5 折全部为正（+2.8 / +1.7 / +3.3 / +0.5 / +1.8）；MI +0.56（p < 0.001）；含 tremolo 的 MA +0.45（p 0.59），tremolo 47.5 → 37.7。
- **变弱的**：官方划分 NoteHead − 投票由 p 0.036 变为 0.071；HuQin NoteHead − 规则解码器的 MA7 由 p 0.004 变为 0.19（MI +3.85，p < 0.001，仍显著）；HuQin NoteHead − 投票 MA7 由 +1.86 变为 +1.14，val 为 −0.56。
- **变强的**：5 折上投票 − 规则解码器现在显著。
- HuQin 的 MA10 差值仍主要来自 Pizz（test 4 个事件），不能引用。

**消融（官方划分，test MI / MA / MA-T；val MA-T）**：full 94.64 / 82.00 / 89.60（88.53）；att 94.61 / 80.88 / 88.59（88.22）；mean 94.63 / 81.50 / 88.68（88.29）；max 94.62 / 81.95 / 88.96（88.99）；nolen 94.56 / 81.81 / 89.03（88.49）；pred 94.73 / 81.92 / 89.55（88.18）；mix 94.55 / 80.88 / 88.88（88.47）。val 上最大差距 0.8，仍是"对设计选择不敏感"。

### 4.18 错误分解：onset 还是类别读出（12-24，不训练）

`scripts/onset_label_oracle.py`（MERT）、`muqlc/onset_label_oracle.py`（MuQ-LC），结果 `experiments/analysis/onset_label_oracle_*_test.json`。阈值沿用报告值，没有重调。"标注类别"：每个预测 onset 一对一匹配 50 ms 内的标注 onset，赋予标注类别，匹配不上的丢弃，即只由 onset 决定的上限。MERT 为 75 Hz、5 s 切块，MuQ-LC 为 25 Hz、整首匹配，两者不可直接比较。

test event MI / MA-T 或 MA7，5 seed 均值：

| 设置 | 读出 | 预测 onset | 标注 onset | 预测 onset + 标注类别 |
|---|---|---|---|---|
| MERT HuQin | 逐帧 | 59.5 / 45.3 | 61.0 / 53.7 | 93.8 / 94.2 |
| | 投票 | 79.6 / 69.5 | 90.6 / 83.6 | |
| | NoteHead | 80.5 / 70.3 | 92.6 / 83.1 | 94.0 / 94.5 |
| MERT Tech99 | 逐帧 | 91.5 / 77.7 | 86.1 / 68.7 | 99.4 / 99.5 |
| | 投票 | 92.1 / 81.1 | 93.1 / 81.6 | |
| | NoteHead | 91.7 / 82.0 | 93.0 / 83.2 | 99.5 / 99.7 |
| MuQ-LC HuQin | 规则解码器 | 75.2 / 65.2 | 85.5 / 75.2 | 92.3 / 93.6 |
| | 投票 | 77.2 / 66.3 | 88.5 / 79.4 | |
| | NoteHead | 79.1 / 67.4 | 92.9 / 82.0 | |
| MuQ-LC Tech99 5 折 | 规则解码器 | 92.3 / 80.2 | 92.7 / 81.1 | 99.4 / 98.7 |
| | 投票 | 93.0 / 81.5 | 93.8 / 83.0 | |
| | NoteHead | 93.6 / 83.6 | 94.3 / 84.9 | |

- **逐帧读出是 HuQin 上的主要瓶颈**：给出完全正确的 onset，MERT 逐帧读出的 MI 也只有 61.0；不动 onset、只换成音符级读出就到约 80。
- **MERT Tech99 逐帧读出在标注 onset 下反而更差**（91.5 → 86.1）：帧激活常比标注 onset 晚亮，说明逐帧读出依赖预测 onset 与激活碰巧对齐。音符级读出没有这个问题。
- **换成音符级读出后，剩余错误的来源因数据集而异**：Tech99 主要是类别判错（标注 onset 只再提高约 1 点，标注类别接近 99）；HuQin 上两者都重要。
- "标注类别"同时去掉了多余的预测 onset，是上限，不是可达到的结果；两种替换的增益不能相加。

### 4.19 主结论检验：音符级读出 vs 逐帧读出（12-24，MERT，官方划分，5 seed，不训练）

> **HuQin 的差值被 checkpoint 选择放大，且本节是事后检验，必须与 4.21 一起引用。**

`scripts/bootstrap_readout.py`，按曲目配对 bootstrap 10000 次，双侧；结果 `experiments/analysis/bootstrap_readout_mert_*.json`。主要比较是**投票 − 逐帧**：同一个 baseline 模型，只换读出方式。NoteHead − 逐帧同时换了模型（note_or）。

| 数据集（test） | 指标 | 投票 − 逐帧 | NoteHead − 逐帧 |
|---|---|---|---|
| HuQin | MI | +20.05 [+16.57, +23.57] p < 0.001 | +20.97 [+17.80, +24.56] p < 0.001 |
| | MA10 | +18.22 [+14.78, +20.67] p < 0.001 | +18.81 [+14.58, +25.31] p < 0.001 |
| | MA7 | +24.21 [+18.47, +27.71] p < 0.001 | +24.97 [+19.18, +33.79] p < 0.001 |
| Tech99 | MI | +0.57 [+0.17, +1.04] p 0.001 | +0.17 [−0.70, +0.90] p 0.69 |
| | MA | +3.32 [+1.08, +4.76] p < 0.001 | +3.14 [−3.10, +5.66] p 0.29 |
| | MA-T | +3.38 [+0.95, +5.13] p 0.001 | +4.29 [−3.00, +6.79] p 0.21 |

- validation：HuQin 上两种比较的三个指标都 p < 0.001；Tech99 投票 − 逐帧 MI +1.00（p < 0.001）、MA +3.82（p < 0.001）、MA-T +2.07（p 0.020），NoteHead − 逐帧 MI +0.61（p 0.009）、MA +3.67（p 0.004）、MA-T +1.36（p 0.13）。
- **结论**：音符级读出优于逐帧读出，两个数据集上都显著（投票）。Tech99 上 NoteHead − 逐帧的 test 差值不显著，只有 10 首曲目，区间很宽。

### 4.20 EG-Solo 标注错位的修正（12-24）

- **问题**：发布的标注与音频每首差一个固定偏移。在原标注的 onset 处，音频起音强度与随机位置无异（z 均值 0.02）；校正后为 1.63（保留的 49 首）。偏移中位数 0.5 s，49 首中只有 1 首小于 50 ms。
- **影响**：此前所有 EG-Solo 结果（`runs/eg_solo/2026-*`）用的是未校正标注，**作废，不能引用**。
- **修正**：`scripts/align_eg_solo.py` 用标注音高处的 CQT 能量加 onset 处的起音强度估计每首的偏移，不用模型，也不看技法标签。保留 49 / 72 首、27.6 分钟；剔除的是偏移有歧义或前后不一致的曲目。保留标准在训练前写定，但在看过各首的偏移统计之后。偏移是估计值，不是人工核对的。
- 旧配置把它写成二胡，实为电吉他独奏加伴奏。5 折划分 `data/splits/eg_solo/cv5_s42_fold*.json`，方案见 `plan_1224_3day.md`。

### 4.21 对 4.19 的更正：checkpoint 选择、曲目聚类、检验的性质（12-24）

`scripts/bootstrap_readout_ckpt.py`，结果 `experiments/analysis/readout_ckpt_*.json`、`onset_label_oracle_mert_last_ckpt_test.json`。**引用 4.19 的 HuQin 差值时必须同时给出本节。**

**1. checkpoint 选择放大了 HuQin 的差值。** checkpoint 按 val 帧 F1 选，HuQin 常选中较早的 epoch（170–990），那时逐帧读出的 event 分数还很低。改用最后一个 epoch（不做任何选择；目前只有 seed 42 / 2026 / 2027 有权重）：

| HuQin test，MERT，同样 3 个 seed | 逐帧 MI / MA10 / MA7 | 投票 MI / MA10 / MA7 | 投票 − 逐帧 MI | MA10 | MA7 |
|---|---|---|---|---|---|
| 选中的 checkpoint | 61.4 / 33.8 / 47.1 | 79.2 / 49.2 / 68.2 | +17.92 [+14.32, +21.37] | +15.42 [+12.77, +17.51] | +21.10 [+17.04, +23.67] |
| **最后一个 epoch** | 76.4 / 42.9 / 61.3 | 79.7 / 48.1 / 68.7 | **+3.38 [+2.56, +4.40]** | **+5.22 [+2.18, +6.22]** | **+7.45 [+3.11, +8.88]** |

- 区间按 12 段录音重采样。最后一个 epoch 上差值仍全部为正（12/12 段、7/7 首曲目、3/3 seed）；val 为 MI +3.19、MA10 +3.68、MA7 +5.17。
- 投票对 checkpoint 不敏感：5 个 seed 选中的 checkpoint 上 MI 79.1–80.1，最后一个 epoch 79.5–80.0；逐帧读出为 48.4–74.3 和 76.2–76.5。
- **可以主张**：音符级读出更准，而且对 checkpoint 的选择稳健。**不能主张**：换读出方式本身带来约 20 点提升。
- Tech99（只有 seed 42）：选中 MI +0.76 / MA-T +5.01（p 0.11），最后一个 epoch MI +0.83 / MA-T +3.79。其余 seed 待补。

**2. 按曲目（piece）重采样。** HuQin test 的 12 段只来自 7 首曲目（val 9 段、5 首）。选中的 checkpoint、5 seed：MI +20.05 [+17.57, +22.00]，MA10 +18.22 [+13.42, +20.60]，MA7 +24.21 [+19.17, +27.13]。最后一个 epoch、3 seed：MI +3.38 [+2.60, +3.87]，MA7 +7.45 [+3.10, +8.54]。7 个聚类太少，bootstrap 区间偏窄，**不要报告 p < 0.001**；符号检验在 7 首中最小只能得到双侧 p = 0.016（7/7 为正，正好达到）。

**3. 4.19 是事后检验。** 它在看过这些模型的 test 结果之后才定下，不能写成预先设定的比较。启动前写定的比较见 `plan_1224_3day.md`。

**4. 4.18 的结论复查。** 最后一个 epoch 上给出标注 onset：HuQin 逐帧 MI 76.4 → **64.5**，投票 79.7 → **91.0**；Tech99 逐帧 91.5 → 85.8，投票 92.3 → 93.2。逐帧读出仍不能利用正确的 onset，这一点不受 checkpoint 影响。但 4.18 中"HuQin 逐帧读出只有约 60、换成音符级读出就到约 80"只对选中的 checkpoint 成立。

**5. 5 seed 补齐（12-24 20:30，取代本节第 1、2 点中 3 seed 和单 seed 的最后一个 epoch 数字）。** gpu8 上训练的 12 个 run 的最后权重已传回（SHA-256 一致；10 个 baseline 的 val event MI 与训练日志相差 ≤ 0.1）。缓存 `note_cache/last_model`，结果 `readout_ckpt_*_5seed_last_*.json`、`bootstrap_note_vs_vote_*_5seed_last_*.json`、`bootstrap_readout_mert_*_last_*.json`。

最后一个 epoch，5 seed 均值，test，event MI / MA / 子集 MA（MA7 或 MA-T）：HuQin 逐帧 76.2 / 43.2 / 61.7，投票 79.6 / 48.2 / 68.9；Tech99 逐帧 91.8 / 74.2 / 79.5，投票 92.3 / 76.6 / 82.5。

| 比较（按录音 bootstrap） | 指标 | HuQin test | Tech99 test |
|---|---|---|---|
| **投票 − 逐帧** | MI | **+3.40 [+2.59, +4.38]** | **+0.51 [+0.12, +1.04] p 0.003** |
| | MA | **+5.06 [+2.41, +5.94]** | **+2.35 [+0.02, +4.22] p 0.047** |
| | MA7 / MA-T | **+7.22 [+3.44, +8.48]** | **+3.08 [+0.32, +5.09] p 0.023** |
| NoteHead − 逐帧 | MI | +3.39 [+2.62, +4.40] | +0.23 [−0.30, +0.69] p 0.37 |
| | MA | +5.23 [+2.01, +8.24] | +0.63 [−3.96, +3.90] p 0.80 |
| | MA7 / MA-T | +7.47 [+2.87, +11.77] | +2.65 [−2.71, +4.78] p 0.32 |
| NoteHead − 投票 | MA7 / MA-T | +0.24 [−1.22, +4.21] p 0.52 | −0.43 [−5.29, +0.55]，不显著 |

- HuQin 按录音重采样时投票 − 逐帧的三个指标都是 0/10000 次不为正（p < 0.001），12/12 段、7/7 首曲目、5/5 seed 为正；按 piece：MI +3.40 [+2.86, +3.77]，MA7 +7.22 [+3.39, +8.31]。
- val：HuQin 投票 − 逐帧 MI +2.85、MA10 +3.33、MA7 +4.34；Tech99 MI +0.84、MA +3.80、MA-T +1.49（p 0.015），全部显著。
- **结论**：去掉 checkpoint 选择后，投票优于逐帧在两个数据集上仍然成立，幅度是 HuQin MI 约 3.4 / MA7 约 7，Tech99 MI 约 0.5 / MA-T 约 3。**论文正文用这一组数字。** MERT 上 NoteHead 与投票没有显著差别。

**6. 标注 onset 的复查：补齐 5 seed，加入 GOAT（12-27，取代第 4 点的 3 seed / 单 seed 数字）。** 最后一个 epoch，test，不训练，脚本 `scripts/ref_onset_readout.py`。event MI / 子集 MA（MA-T、MA7、MA8）：

| MERT | 逐帧，预测 onset | 逐帧，标注 onset | 投票，预测 onset | 投票，标注 onset |
|---|---|---|---|---|
| Tech99，5 seed | 91.8 / 79.5 | **86.4 / 70.4** | 92.3 / 82.5 | 93.2 / 82.9 |
| HuQin，5 seed | 76.2 / 61.7 | **64.6 / 55.9** | 79.6 / 68.9 | 90.9 / 81.9 |
| GOAT，3 seed | 76.4 / 39.8 | **78.2 / 41.7** | 81.2 / 45.5 | 89.1 / 55.6 |

- **GOAT 补到 5 个 seed（12-31，加入 2028、2029，设置不变）**：逐帧 76.3 / 38.1 → 77.9 / 40.8，投票 81.1 / 44.6 → 88.9 / 54.4（预测 onset → 标注 onset；上表的 3 seed 为 76.4 / 39.8 → 78.2 / 41.7，81.2 / 45.5 → 89.1 / 55.6）。结论不变：给出标注 onset 后，5 个 seed 的逐帧 MI 都略有提高（+1.1 到 +2.3，平均 +1.6），投票平均 +7.8。
- 逐帧读出在 Tech99 和 HuQin 上变差（每个 seed 的 MI 都下降），**在 GOAT 上没有变差**：MI +1.8，P 81.8 → 87.6，R 71.7 → 70.6。不能写成“逐帧读出在所有数据集上都变差”。
- 一致的现象是：投票在三个数据集上都随标注 onset 提高，而且在 HuQin 和 GOAT 上提高得多（MI +11.3 / +7.9）；逐帧读出几乎用不上更好的 onset。未做显著性检验。
- MuQ-LC 的规则解码器不是逐帧读出，给出标注 onset 后在各数据集上都提高（4.22–4.27）。

> **12-28 更正**：本节的“逐帧”是 MERTech 原样的规则（onset 那一帧，0.5）。允许在 validation 上选读取位置和阈值后，投票的优势大部分消失，见 4.32。

### 4.22 HuQin 5 折交叉验证（12-24，MuQ-LC，57 段录音 / 29 首曲目各测一次，5 个编码器 seed）

方案 `plan_1224_3day.md`（开跑前写定）。划分 `data/splits/huqin/cv5_s42_fold*.json`，同一曲目不跨折；每折 B0 用 seed 42，B1 / onset / NoteHead 用 42 / 123 / 3407 / 2026 / 2027。结果 `bootstrap_muqlc_cv3d_huqin_test.json`（按录音）、`..._huqin_piece_test.json`（按曲目）、`onset_label_oracle_muqlc_cv3d_huqin_test.json`。**取代 4.17 中 HuQin 官方划分（12 段）作为 HuQin 的主要 MuQ-LC 结果。**

Frame raw（B2，各折平均）MI 86.4 ± 0.2 / MA10 60.7 ± 0.6 / MA7 76.8 ± 0.6。Event（五折合并，5 seed 均值 ± 标准差）：

| 读出 | MI | MA10 | MA7 | P / R |
|---|---|---|---|---|
| 规则解码器 | 71.6 ± 1.1 | 49.8 ± 1.4 | 58.7 ± 1.5 | 67.9 / 75.9 |
| 投票 | 74.0 ± 1.1 | 50.9 ± 1.0 | 60.8 ± 1.4 | 74.8 / 73.3 |
| NoteHead | 74.5 ± 1.2 | 44.9 ± 1.8 | 58.7 ± 0.9 | 75.9 / 73.3 |

per-class（规则解码器 / 投票 / NoteHead）：Normal 78.4 / 80.4 / 80.1，Vibrato 66.5 / 67.6 / 69.5，UPort 58.7 / 60.4 / 62.1，DPort 61.4 / 64.7 / 67.6，Trill 65.0 / 68.1 / 72.6，DTG 40.5 / 43.1 / 36.5，Tremolo 40.9 / 41.5 / 22.4，Pizz 72.0 / 71.6 / 31.9，DianG 14.6 / 12.0 / 6.4，PaoG 0 / 0 / 0（24 个事件全部来自同一折的 test，训练集中没有）。

| 比较 | 指标 | 差值，按录音（57） | 按曲目（29） |
|---|---|---|---|
| **NoteHead − 投票（预定主要比较：MA7）** | MA7 | **−2.15 [−3.89, +0.25] p 0.093** | [−3.97, +0.23] p 0.087 |
| | MI | +0.50 [−0.20, +1.09] p 0.14 | [−0.23, +1.10] p 0.14 |
| | MA10 | −6.04 [−8.74, +0.91] p 0.11 | [−8.82, +0.71] p 0.10 |
| 投票 − 规则解码器 | MI | +2.40 [+1.88, +2.87] p < 0.001 | [+1.73, +2.94] p < 0.001 |
| | MA10 | +1.15 [−0.19, +2.98] p 0.089 | [−0.37, +3.25] p 0.12 |
| | MA7 | +2.08 [+0.51, +4.16] p 0.012 | [+0.15, +4.39] p 0.033 |
| NoteHead − 规则解码器 | MI | +2.90 [+1.97, +3.75] p < 0.001 | [+1.85, +3.78] p < 0.001 |
| | MA10 | −4.88 [−7.56, +2.56] p 0.26 | [−7.59, +2.44] p 0.27 |
| | MA7 | −0.06 [−1.85, +3.05] p 0.93 | [−2.04, +2.93] p 0.95 |

- **NoteHead 没有优于投票**：预定的主要比较为负且不显著。它在 Vibrato、UPort、DPort、Trill 上更好，在 DTG、Tremolo、Pizz、DianG 上更差，这几类的训练事件都少（每折 Tremolo 32–82、Pizz 34–79）。
- **投票优于规则解码器**，MI 与 MA7 都显著，按曲目重采样后仍成立。例外：第 2 折五个 seed 的 MA7 都低于规则解码器（平均 −2.1），每次都有 Tremolo 的下降。
- 给出标注 onset：规则解码器 84.0 / 70.7，投票 87.6 / 75.2，NoteHead 91.1 / 75.2（MI / MA7）；预测 onset + 标注类别 91.2 / 91.2。
- 某些 seed 的 val 按 MA10 选出 160 ms 的 NMS（如第 1 折 seed 123），召回率明显下降；结果照常计入。

### 4.23 EG-Solo 5 折交叉验证（12-25，MuQ-LC，49 首各测一次，5 个编码器 seed）

方案 `plan_1224_3day.md`（开跑前写定）。标注偏移已校正（4.20），划分 `data/splits/eg_solo/cv5_s42_fold*.json`；B0 用 seed 42，B1 / onset / NoteHead 用 42 / 123 / 3407 / 2026 / 2027。结果 `bootstrap_muqlc_cv3d_eg_test.json`、`onset_label_oracle_muqlc_cv3d_eg_test.json`。MA7 不含 harmonic / tap。

Frame raw（B2，各折平均）MI 68.2 ± 0.5 / MA9 35.7 ± 0.4 / MA7 45.9 ± 0.4。Event（五折合并，5 seed 均值 ± 标准差）：

| 读出 | MI | MA9 | MA7 | P / R |
|---|---|---|---|---|
| 规则解码器 | 56.9 ± 0.5 | 31.2 ± 1.0 | 40.0 ± 1.3 | 51.7 / 63.3 |
| 投票 | 55.3 ± 1.2 | 31.2 ± 1.0 | 40.1 ± 1.3 | 50.0 / 62.0 |
| NoteHead | 58.9 ± 1.3 | 32.5 ± 1.2 | 41.8 ± 1.6 | 57.9 / 60.0 |

per-class（规则解码器 / 投票 / NoteHead）：normal 71.3 / 70.4 / 70.8，slide 24.5 / 21.1 / 28.7，bend 68.6 / 71.1 / 76.4，trill 33.9 / 35.1 / 40.6，mute 20.7 / 19.2 / 11.7，pull 31.8 / 39.1 / 35.1，hammer 29.0 / 24.9 / 29.4，harmonic 0 / 0 / 0，tap 1.1 / 0 / 0。

| 比较 | MI | MA9 | MA7 |
|---|---|---|---|
| **投票 − 规则解码器（预定主要比较：MA7）** | −1.59 [−3.26, −0.07] p 0.038 | +0.02 [−0.91, +0.94] p 0.97 | **+0.18 [−1.04, +1.50] p 0.76** |
| **NoteHead − 投票（预定主要比较：MA7）** | +3.62 [+1.50, +5.61] p 0.002 | +1.31 [−0.49, +3.64] p 0.16 | **+1.68 [−0.63, +4.68] p 0.16** |
| NoteHead − 规则解码器 | +2.04 [−0.08, +4.11] p 0.057 | +1.33 [−0.40, +3.60] p 0.13 | +1.86 [−0.24, +4.75] p 0.084 |

- **两个预定的主要比较都不显著。** 投票的 MA7 与规则解码器持平，MI 反而更低：HuQin / Tech99 上投票优于规则解码器的结论在 EG-Solo 上没有复现。
- 中期结果随 seed 增加变小：投票 − 规则解码器 MA7 +2.22（1 seed，p 0.002）→ +1.74 → +0.80 → +0.23 → +0.18。中期值不能引用。
- NoteHead − 投票的 MI 更高，主要来自精确率（50.0 → 57.9）；各折差别大，第 4 折五个 seed 的 MA7 都是 NoteHead 更低（MI 五次里四次更低），其中 mute 每次都更差。
- 给出标注 onset：规则解码器 65.2 / 48.6，投票 63.5 / 50.1，NoteHead 69.5 / 54.9（MI / MA7）；预测 onset + 标注类别 89.6 / 85.3。类别错误仍是主要瓶颈。

### 4.24 Tech99 5 折交叉验证，5 个编码器 seed（12-25，MuQ-LC，99 首各测一次）

方案 `plan_1224_3day.md`（补跑 seed 123 / 3407 / 2026 / 2027 前写定；seed 42 的结果当时已看过，见 4.17）。每折 B0 用 seed 42，B1 / onset / NoteHead 用同一个 seed。结果 `bootstrap_muqlc_cv3d_tech99_test.json`、`onset_label_oracle_muqlc_cv3d_tech99_test.json`。**取代 4.17 中"5 折，每折 1 个编码器 seed"的全部数字。**

Frame raw（B2，各折平均）MI 91.0 ± 0.2 / MA 81.7 ± 0.3 / MA-T 80.0 ± 0.3。Event（五折合并，5 seed 均值 ± 标准差）：

| 读出 | MI | MA | MA-T | P / R |
|---|---|---|---|---|
| 规则解码器 | 92.1 ± 0.1 | 75.9 ± 0.6 | 80.6 ± 0.4 | 90.8 / 93.5 |
| 投票 | 93.1 ± 0.1 | 77.2 ± 0.7 | 82.1 ± 0.5 | 92.6 / 93.6 |
| NoteHead | 93.6 ± 0.1 | 77.4 ± 0.4 | 83.7 ± 0.5 | 93.4 / 93.8 |

per-class（规则解码器 / 投票 / NoteHead）：vibrato 81.8 / 83.7 / 85.0，plucks 95.9 / 96.7 / 96.9，UP 89.5 / 90.5 / 91.8，DP 85.7 / 85.2 / 88.1，glissando 89.3 / 89.4 / 88.9，tremolo 47.9 / 47.7 / 39.6，PN 41.4 / 47.4 / 51.6。

| 比较（按录音，99） | MI | MA | MA-T |
|---|---|---|---|
| **NoteHead − 投票（预定主要比较：MA-T）** | +0.55 [+0.28, +0.84] p < 0.001 | +0.18 [−1.19, +1.58] p 0.78 | **+1.58 [+0.57, +2.68] p 0.0024** |
| 投票 − 规则解码器 | +0.96 [+0.66, +1.29] p < 0.001 | +1.29 [+0.44, +2.13] p 0.0024 | +1.53 [+0.88, +2.12] p < 0.001 |
| NoteHead − 规则解码器 | +1.51 [+1.08, +1.97] p < 0.001 | +1.47 [+0.10, +2.86] p 0.036 | +3.11 [+2.15, +4.06] p < 0.001 |

- **预定的主要比较成立**：NoteHead 的 MA-T 高于投票，25 个折 × seed 组合中 22 个为正。幅度比单 seed 和 3 seed 时的 +2.15 小，以 +1.58 为准。
- 含 tremolo 的 MA 没有差别：NoteHead 的 tremolo 比投票低 8.1，抵消了 PN（+4.2）、DP（+2.9）等类的提升。glissando 也低 0.5。
- 投票优于规则解码器，三个指标都显著。
- 给出标注 onset（MI / MA-T）：规则解码器 92.7 / 81.7，投票 93.8 / 83.6，NoteHead 94.4 / 85.1；预测 onset + 标注类别 99.5 / 98.7。剩余错误主要是类别判错。
- **三个数据集合看（MuQ-LC 5 折，预定主要比较 NoteHead − 投票）**：Tech99 +1.58（p 0.0024），EG-Solo +1.68（p 0.16），HuQin −2.15（p 0.093）。NoteHead 的优势只在 Tech99 上得到证实，不能写成普遍结论。

### 4.25 EG-Solo 5 折交叉验证，MERT：投票 − 逐帧（12-25，49 首各测一次，seed 42）

方案 `plan_1224_3day.md` 第 14、18 行，test 结果出现前写定：主要比较为同一 baseline 模型上 投票 − 逐帧 的 MA7 与 MI，以最后一个 epoch 的权重为主，选中的 checkpoint 为辅。脚本 `scripts/bootstrap_readout_cv_mert.py`，结果 `readout_cv_mert_eg_last_test.json`、`readout_cv_mert_eg_selected_test.json`。

Event（五折合并）：

| 权重 | 读出 | MI | MA9 | MA7 | P / R |
|---|---|---|---|---|---|
| **最后一个 epoch（主要）** | 逐帧 | 54.5 | 27.0 | 31.2 | 60.3 / 49.7 |
| | 投票 | 56.1 | 30.1 | 35.2 | 59.2 / 53.4 |
| 选中的 checkpoint | 逐帧 | 52.3 | 24.7 | 30.5 | 57.9 / 47.8 |
| | 投票 | 56.0 | 32.3 | 36.8 | 57.5 / 54.5 |

| 投票 − 逐帧（按录音，49） | MI | MA9 | MA7 |
|---|---|---|---|
| **最后一个 epoch** | **+1.62 [+0.85, +2.48] p < 0.001** | +3.19 [+2.00, +4.25] p < 0.001 | **+3.96 [+2.53, +5.36] p < 0.001** |
| 选中的 checkpoint | +3.62 [+2.19, +5.24] p < 0.001 | +7.64 [+3.21, +10.10] p < 0.001 | +6.31 [+4.05, +8.77] p < 0.001 |

per-class（最后一个 epoch，逐帧 / 投票）：normal 66.9 / 68.0，slide 8.2 / 15.3，bend 58.6 / 59.8，trill 26.6 / 33.9，mute 14.0 / 18.0，pull 31.8 / 36.3，hammer 12.4 / 15.0，harmonic 24.0 / 25.0，tap 0 / 0。

Frame（选中的 checkpoint，各折平均）：raw MI 64.5 / MA9 33.0 / MA7 41.5，PP 56.9 / 24.3 / 31.1。

- **两个预先写定的主要比较都成立**，方向与 Tech99、HuQin 官方划分的事后检验一致。九类中八类提高，tap 两者都是 0。
- 各折 MI 五折都为正（+0.3 到 +3.1）；MA7 四折为正，第 3 折为 −0.4。按录音的 MI：33 首为正、14 首为负、2 首持平。
- 提升来自召回（49.7 → 53.4），精确率略降（60.3 → 59.2）。
- 局限：只有 1 个训练 seed，区间不含训练随机性；绝对分数低；标注偏移由自动估计校正，保留 49 / 72 首。
- 与 §4.23 不矛盾：MuQ-LC 上投票的对照是规则解码器，不是逐帧读出。不能写成"投票在所有 backbone 上都更好"。

### 4.26 CSV-TD 合成小提琴，5 个编码器 seed（12-25，MuQ-LC，补充实验，test 300 个文件）

方案 `plan_1225_csvtd.md`（训练前写定）。固定划分 500 / 100 / 300 个文件，旋律不跨划分；标注按技法校正采样音源的发音延迟。结果 `bootstrap_muqlc_csvtd_test.json`、`onset_label_oracle_muqlc_csvtd_test.json`。

Frame raw（B2）MI 76.4 ± 0.6 / MA10 84.8 ± 0.3。Event（5 seed 均值 ± 标准差）：

| 读出 | MI | MA10 | P / R |
|---|---|---|---|
| 规则解码器 | 76.9 ± 0.5 | 78.7 ± 0.7 | 70.7 / 84.3 |
| 投票 | 78.4 ± 1.5 | 80.5 ± 1.5 | 72.3 / 85.9 |
| NoteHead | 79.7 ± 1.1 | 81.4 ± 1.1 | 75.3 / 84.6 |

per-class（规则解码器 / 投票 / NoteHead）：bowed 68.5 / 69.9 / 70.6，slur 67.8 / 67.6 / 69.8，portamento 77.5 / 74.2 / 74.8，harmonic 81.4 / 80.7 / 80.0，pizzicato 88.7 / 94.5 / 95.9，ricochet 69.4 / 71.8 / 72.5，spiccato 87.2 / 90.8 / 91.4，staccato 88.0 / 92.3 / 92.7，trill 77.6 / 80.3 / 82.7，tremolo 81.3 / 83.3 / 83.3。

| 比较（按文件，300） | MI（次要） | MA10（主要） |
|---|---|---|
| **投票 − 规则解码器** | +1.53 [+0.95, +2.13] p < 0.001 | **+1.81 [+1.20, +2.37] p < 0.001** |
| **NoteHead − 投票** | +1.21 [+0.81, +1.61] p < 0.001 | **+0.83 [+0.24, +1.42] p 0.0072** |
| NoteHead − 规则解码器 | +2.74 [+2.10, +3.39] p < 0.001 | +2.64 [+1.89, +3.38] p < 0.001 |

- **两个预定的主要比较都成立**，MA10 的差值 5 个 seed 都为正。NoteHead 相对投票的提升小（+0.83），主要来自精确率（72.3 → 75.3），召回略降。
- portamento 上投票和 NoteHead 都低于规则解码器（77.5 → 74.2 / 74.8），harmonic 也略低。
- 给出标注 onset（MI / MA10）：规则解码器 81.2 / 86.4，投票 82.5 / 88.1，NoteHead 84.1 / 89.2；预测 onset + 标注类别 96.6 / 94.3。
- 局限：合成音频，单一虚拟乐器，技法由规则随机分配。样本多（300 个文件）使小差异也能显著，不能当作真实录音的证据。
- **MuQ-LC 四个数据集合看**：投票 − 规则解码器在 Tech99、HuQin、CSV-TD 上为正且显著，EG-Solo 上 MA7 持平、MI 更低；NoteHead − 投票在 Tech99、CSV-TD 上显著，EG-Solo、HuQin 上不显著（HuQin 为负）。

### 4.27 GOAT 电吉他，5 个编码器 seed（12-26，MuQ-LC，真实 DI 录音，test 34 段 / 24 首 / 11211 个事件）

方案 `plan_1226_goat.md`（训练前写定）。固定划分，歌曲不跨划分，8 类。结果 `bootstrap_muqlc_goat_test.json`（按录音，主要）、`bootstrap_song_muqlc_goat_test.json`（按歌曲，次要）、`onset_label_oracle_muqlc_goat_test.json`。

Frame raw（B2）MI 85.2 ± 0.5 / MA8 55.4 ± 1.0。Event（5 seed 均值 ± 标准差）：

| 读出 | MI | MA8 | P / R |
|---|---|---|---|
| 规则解码器 | 79.2 ± 0.2 | 48.6 ± 2.1 | 75.4 / 83.5 |
| 投票 | 81.0 ± 0.4 | 52.0 ± 1.5 | 78.7 / 83.5 |
| NoteHead | 81.0 ± 0.6 | 53.2 ± 0.8 | 79.7 / 82.4 |

per-class（规则解码器 / 投票 / NoteHead）：normal 86.0 / 86.7 / 86.9，dead 29.3 / 30.0 / 30.5，palm_mute 79.9 / 82.8 / 78.4，slide 44.9 / 45.1 / 52.3，bend 54.3 / 61.3 / 64.6，pull 29.3 / 31.1 / 40.4，hammer 44.7 / 51.8 / 50.0，vibrato 20.2 / 27.4 / 22.1。

| 比较 | MA8，按录音 34（主要） | MA8，按歌曲 24 | MI，按录音 | MI，按歌曲 |
|---|---|---|---|---|
| **投票 − 规则解码器** | **+3.46 [+1.42, +5.98] p < 0.001** | +3.46 [+1.18, +6.08] p 0.0028 | +1.81 [+1.10, +2.64] p < 0.001 | +1.81 [+1.05, +3.00] p < 0.001 |
| **NoteHead − 投票** | **+1.13 [−1.61, +3.79] p 0.55** | +1.13 [−1.42, +4.43] p 0.54 | −0.03 [−1.35, +0.98] p 0.97 | −0.03 [−0.68, +1.17] p 0.97 |
| NoteHead − 规则解码器 | +4.59 [+2.25, +7.48] p < 0.001 | +4.59 [+2.52, +7.87] p < 0.001 | +1.78 [+0.29, +3.03] p 0.020 | +1.78 [+0.84, +3.52] p < 0.001 |

- **投票 − 规则解码器成立**：5 个 seed 的 MA8（+3.7 / +2.2 / +4.7 / +3.4 / +3.3）和 MI 都为正，按歌曲重采样也显著。提升来自精确率（75.4 → 78.7），召回不变。
- **NoteHead − 投票不成立**：MA8 各 seed 为 +3.9 / −0.2 / +2.5 / +0.9 / −1.4，MI 没有差别。NoteHead 在 slide、bend、pull 上较高，在 palm_mute、vibrato、hammer 上较低。
- 给出标注 onset（MI / MA8）：规则解码器 88.0 / 59.6，投票 89.3 / 62.9，NoteHead 89.4 / 64.8；预测 onset + 标注类别 95.2 / 91.1。在这个数据集上，MA8 的损失主要在类别判定，不在 onset。
- 局限：约 78% 的录音来自同一位演奏者；技法取自谱，记号可能不全；标注时间为自动对齐；vibrato 在 test 中只有 56 个事件。
- **MuQ-LC 五个数据集合看**：投票 − 规则解码器在 Tech99、HuQin、CSV-TD、GOAT 上为正且显著，EG-Solo 上 MA7 持平、MI 更低；NoteHead − 投票在 Tech99、CSV-TD 上显著，EG-Solo、HuQin、GOAT 上不显著。

### 4.28 投票规则对比：我们的投票 vs Li et al.（ISMIR 2022）的融合规则（12-26，MERT，最后一个 epoch，不训练）

方案 `plan_1226_vote_rules.md`（计算 argmax 之前写定）。同一个模型、同一组预测 onset，只换音符内的合并规则。脚本 `scripts/bootstrap_vote_rules.py`，结果 `vote_rules_mert_{tech99,huqin,eg_cv}_last_test.json`。逐帧和我们的投票与 4.21、4.25 的数字完全一致。

event MI / sub-MA（Tech99 MA-T，其余 MA7），括号内为 P / R：

| 规则 | Tech99（5 seed，10 段） | HuQin（5 seed，7 首） | EG-Solo 5 折（1 seed，49 段） |
|---|---|---|---|
| 逐帧 | 91.8 / 79.5（92.5 / 91.2） | 76.2 / 61.7（79.3 / 73.4） | 54.5 / 31.2（60.3 / 49.7） |
| **整段 + argmax（Li et al. 的规则）** | 91.8 / 82.3（92.7 / 91.0） | 79.5 / 68.5（79.6 / 79.3） | 56.1 / 35.4（57.9 / 54.4） |
| 整段 + 阈值 0.5 | 92.4 / 82.0（93.0 / 91.7） | 78.9 / 62.7（82.0 / 76.0） | 55.1 / 33.7（62.1 / 49.6） |
| 活跃帧 + argmax | 91.9 / 82.1（93.0 / 90.9） | 79.6 / 68.9（80.2 / 79.1） | 56.1 / 35.2（59.1 / 53.3） |
| **活跃帧 + 阈值 0.5（我们的投票）** | 92.3 / 82.5（92.7 / 92.0） | 79.6 / 68.9（80.2 / 79.0） | 56.1 / 35.2（59.2 / 53.4） |

主要比较，我们的 − Li et al. 的规则（Holm 对 6 个比较校正）：

| 数据集 | MI | sub-MA |
|---|---|---|
| Tech99，按录音 | +0.50 [+0.20, +0.89] p < 0.001（Holm < 0.001） | +0.26 [−0.34, +1.19] p 0.35 |
| HuQin，按曲目 | +0.14 [+0.06, +0.21] p < 0.001（Holm 0.002） | +0.37 [+0.13, +1.73] p 0.003（Holm 0.010） |
| EG-Solo 5 折，按录音 | +0.04 [−0.33, +0.38] p 0.82 | −0.17 [−0.84, +0.45] p 0.62 |

各规则 − 逐帧（MI；sub-MA）：
- Li et al. 的规则：Tech99 +0.02（p 0.99）；+2.83（p 0.13）。HuQin +3.26；+6.85（p 均 < 0.001）。EG-Solo +1.58；+4.13（p 均 < 0.001）。
- 我们的投票：Tech99 +0.51（p 0.003）；+3.08（p 0.023）。HuQin +3.40；+7.22（p 均 < 0.001）。EG-Solo +1.62；+3.96（p 均 < 0.001）。

- **两种规则在实际效果上基本相同**：最大差值是 Tech99 的 MI +0.5，HuQin 上虽然显著，但只有 0.1 ～ 0.4 点，而且只有 7 个聚类，区间偏窄；EG-Solo 打平。不能写“我们的投票明显更好”。
- **音符级读出的收益不依赖具体规则**：HuQin 和 EG-Solo 上两种规则都显著优于逐帧，幅度接近。Tech99 上 Li et al. 的规则与逐帧没有显著差别。
- **阈值要配合活跃帧**：整段 + 阈值在 HuQin 的 MA7 上比我们低 6.24（p < 0.001），在 EG-Solo 上低 1.47（p < 0.001）。整段平均把静音帧算进去，概率被压到 0.5 以下。改用 argmax 就不受影响。所以之前“活跃帧比整段高约 6 点”的比较，对手不是 Li et al. 的规则，不能用来说明我们优于他们。
- 局限：只比较融合规则，没有复现 Li et al. 的模型和训练；官方 test 已用过多次；bootstrap 不含 seed 之间的波动。GOAT 见 4.33，HuQin 5 折和全部比较的 Holm 校正见 4.34。

### 4.29 从投票的局限出发改 NoteHead：未达到事先标准，停止（12-27，MuQ-LC 冻结特征，5 seed，只用 validation）

方案 `plan_1227_notehead_ctx.md`（训练前写定），脚本 `muqlc/note_head_ctx.py`，输出 `runs/nh_ctx/`。**没有跑 test。**

**投票错在哪里**（validation，参考 onset）：漏掉的音符里，没有任何一帧超过 0.5 的占 48%（Tech99）/ 67%（HuQin）/ 78%（EG-Solo）/ 64%（CSV-TD）/ 58%（GOAT），现有 NoteHead 能救回其中 15–43%；其余是有几帧超过、但被平均掉的，能救回 38–66%。漏掉的 hammer / pull 多被判成 normal（GOAT 83% / 62%，EG-Solo 50% / 64%）。

validation event 子集 MA（预测 onset，5 seed 均值；EG-Solo 合并 5 折），各变体减 base（用新脚本重训的现有 NoteHead）：

| 数据集 | 投票 | base | nb（前一个音） | loc（开头 160 ms + onset 前 3 帧） | **all（主方案）** | all_res（all 作为投票的修正量） |
|---|---|---|---|---|---|---|
| Tech99 MA-T | 87.7 | 88.6 | +0.16 | −0.26 | **+0.04** | −0.19 |
| HuQin MA7 | 66.3 | 65.6 | −2.18 | −0.30 | **−1.54** | +2.65 |
| EG-Solo MA7 | 50.7 | 55.8 | −0.92 | +0.87 | **+0.35** | −0.95 |
| CSV-TD MA10 | 86.0 | 87.0 | +0.18 | +0.23 | **+0.28** | +0.12 |
| GOAT MA8 | 65.7 | 67.8 | +0.47 | +0.44 | **+0.51** | +0.15 |
| 平均 | | | −0.46 | +0.20 | **−0.07** | +0.36 |

- 事先标准：平均 ≥ +1.0，且至少 4/5 个数据集为正。实际平均 −0.07，4/5 为正，**不通过**，按方案停止。
- 加入前一个音没有明显帮助：GOAT 的 hammer / pull 基本不变，EG-Solo 的 hammer 更低。这不支持"NoteHead 缺的是前一个音"这个解释。
- all_res 在 HuQin 上 5 个 seed 都为正（+0.7 到 +3.9），但它不是主方案，在 EG-Solo 上为负，只作描述，不据此改方案。
- checkpoint 和阈值都在同一份 validation 上选，绝对值偏乐观；base 复现了原来的 NoteHead（各数据集相差不超过 0.11）。

### 4.30 以投票为起点的可学习修正（修正头）：一次性测试，达到事先标准（12-27，MuQ-LC 冻结特征，5 seed）

方案 `plan_1227_vote_residual.md`（测试前写定并推送）。修正头 = 4.29 的 `all_res`：logit(投票) + 零初始化的音符级修正（当前音、前一个音、开头 160 ms、onset 前 3 帧）。脚本 `muqlc/note_residual_test.py`，结果 `note_residual_muqlc_*_test.json`。投票和 NoteHead 与已存结果逐个 seed 核对一致。按录音配对 bootstrap 10000 次，双侧。

| 数据集 | 读出 | MI | MA | 子集 MA | P / R |
|---|---|---|---|---|---|
| Tech99 5 折（99 首），MA-T | 规则解码器 | 92.1 ± 0.1 | 75.9 ± 0.6 | 80.6 ± 0.3 | 90.8 / 93.4 |
| Tech99 5 折（99 首），MA-T | 投票 | 93.1 ± 0.1 | 77.2 ± 0.7 | 82.1 ± 0.5 | 92.6 / 93.6 |
| Tech99 5 折（99 首），MA-T | NoteHead | 93.6 ± 0.1 | 77.4 ± 0.4 | 83.7 ± 0.5 | 93.4 / 93.8 |
| Tech99 5 折（99 首），MA-T | **修正头** | 93.5 ± 0.1 | 77.1 ± 0.9 | 82.4 ± 0.9 | 93.4 / 93.5 |
| HuQin 5 折（57 段），MA7 | 规则解码器 | 71.6 ± 1.1 | 49.8 ± 1.4 | 58.7 ± 1.5 | 67.9 / 75.9 |
| HuQin 5 折（57 段），MA7 | 投票 | 74.0 ± 1.1 | 50.9 ± 1.0 | 60.8 ± 1.4 | 74.8 / 73.3 |
| HuQin 5 折（57 段），MA7 | NoteHead | 74.5 ± 1.2 | 44.9 ± 1.8 | 58.7 ± 0.9 | 75.9 / 73.3 |
| HuQin 5 折（57 段），MA7 | **修正头** | 75.1 ± 1.0 | 49.3 ± 0.6 | 61.0 ± 0.7 | 76.4 / 74.0 |
| CSV-TD（300 段），MA10 | 规则解码器 | 76.9 ± 0.5 | 78.7 ± 0.7 | 78.7 ± 0.7 | 70.7 / 84.3 |
| CSV-TD（300 段），MA10 | 投票 | 78.4 ± 1.5 | 80.5 ± 1.5 | 80.5 ± 1.5 | 72.3 / 85.9 |
| CSV-TD（300 段），MA10 | NoteHead | 79.7 ± 1.1 | 81.4 ± 1.1 | 81.4 ± 1.1 | 75.3 / 84.6 |
| CSV-TD（300 段），MA10 | **修正头** | 79.4 ± 1.2 | 81.9 ± 1.1 | 81.9 ± 1.1 | 73.4 / 86.4 |
| GOAT（34 段），MA8 | 规则解码器 | 79.2 ± 0.2 | 48.6 ± 2.1 | 48.6 ± 2.1 | 75.4 / 83.5 |
| GOAT（34 段），MA8 | 投票 | 81.0 ± 0.4 | 52.0 ± 1.5 | 52.0 ± 1.5 | 78.7 / 83.5 |
| GOAT（34 段），MA8 | NoteHead | 81.0 ± 0.6 | 53.2 ± 0.8 | 53.2 ± 0.8 | 79.7 / 82.4 |
| GOAT（34 段），MA8 | **修正头** | 81.9 ± 0.2 | 54.6 ± 0.8 | 54.6 ± 0.8 | 80.9 / 82.8 |

| 数据集 | 修正头 − 投票，子集 MA（主要） | 修正头 − 投票，MI | 修正头 − NoteHead，子集 MA | 修正头 − NoteHead，MI |
|---|---|---|---|---|
| Tech99 5 折（99 首） | +0.27 [−0.44, +1.00] p 0.43 | +0.37 [+0.20, +0.54] p < 0.001 | −1.31 [−2.12, −0.56] p < 0.001 | −0.18 [−0.39, +0.04] p 0.11 |
| HuQin 5 折（57 段） | +0.20 [−0.96, +1.70] p 0.64 | +1.12 [+0.64, +1.57] p < 0.001 | +2.35 [+0.95, +3.48] p < 0.001 | +0.62 [+0.26, +0.97] p 0.0018 |
| CSV-TD（300 段） | +1.39 [+1.00, +1.79] p < 0.001 | +0.91 [+0.68, +1.15] p < 0.001 | +0.55 [+0.12, +1.03] p 0.013 | −0.30 [−0.63, +0.04] p 0.087 |
| GOAT（34 段） | +2.57 [+1.11, +4.17] p < 0.001 | +0.86 [+0.50, +1.27] p < 0.001 | +1.44 [−1.44, +4.59] p 0.32 | +0.89 [−0.01, +2.10] p 0.057 |
| **4 个数据集平均** | **+1.11 [+0.60, +1.71] p < 0.001** | | +0.76 [−0.08, +1.60] p 0.079 | |

per-class（投票 / NoteHead / 修正头）：
- Tech99 5 折：vibrato 83.7 / 85.0 / 84.0，plucks 96.7 / 96.9 / 96.9，UP 90.5 / 91.8 / 91.2，DP 85.2 / 88.1 / 85.8，glissando 89.4 / 88.9 / 89.4，tremolo 47.7 / 39.6 / 45.1，PN 47.4 / 51.6 / 47.1
- HuQin 5 折：Normal 80.4 / 80.1 / 80.6，Vibrato 67.6 / 69.5 / 70.2，UPort 60.4 / 62.1 / 63.3，DPort 64.7 / 67.6 / 67.9，Trill 68.1 / 72.6 / 71.6，DTG 43.1 / 36.5 / 42.2，Tremolo 41.5 / 22.4 / 31.4，Pizz 71.6 / 31.9 / 56.9，DianG 12.0 / 6.4 / 9.3，PaoG 0.0 / 0.0 / 0.0
- CSV-TD：bowed 69.9 / 70.6 / 70.1，slur 67.6 / 69.8 / 68.8，portamento 74.2 / 74.8 / 80.3，harmonic 80.7 / 80.0 / 80.7，pizzicato 94.5 / 95.9 / 96.2，ricochet 71.8 / 72.5 / 72.4，spiccato 90.8 / 91.4 / 91.8，staccato 92.3 / 92.7 / 93.2，trill 80.3 / 82.7 / 82.2，tremolo 83.3 / 83.3 / 83.6
- GOAT：normal 86.7 / 86.9 / 87.1，dead 30.0 / 30.5 / 31.1，palm_mute 82.8 / 78.4 / 81.3，slide 45.1 / 52.3 / 57.3，bend 61.3 / 64.6 / 66.3，pull 31.1 / 40.4 / 29.5，hammer 51.8 / 50.0 / 53.2，vibrato 27.4 / 22.1 / 31.0

- **事先标准通过**：修正头 − 投票的平均差值区间在 0 以上，4 / 4 个数据集为正，没有一个显著变差。单个数据集上，子集 MA 只在 CSV-TD 和 GOAT 上显著；Tech99 和 HuQin 只有 MI 显著（MI 是次要指标，4 个数据集都显著）。
- **相对 NoteHead 平均没有显著差别**（+0.76 [−0.08, +1.60] p 0.079）。HuQin、CSV-TD 上显著更高，**Tech99 上显著更低**（MA-T −1.31，主要是 PN 51.6 → 47.1、DP 88.1 → 85.8）。不能写“优于 NoteHead”。
- **HuQin 的稀有类比投票差**：Tremolo 41.5 → 31.4，Pizz 71.6 → 56.9，10 类 MA 为 −1.60（p 0.075）。但比 NoteHead（22.4 / 31.9）掉得少。它在 MA7 上高于 NoteHead 的 2.35 主要来自 Tremolo（+9.0）和 DTG（+5.7）；Pizz 不在 MA7 内。
- 去掉选方案时用过的录音（Tech99 10 首、HuQin 9 段），平均差值几乎不变：修正头 − 投票 +1.15 [+0.65, +1.85] p < 0.001；修正头 − NoteHead +0.73 [−0.07, +1.60] p 0.069。
- **必须写明**：它不是 4.29 的主方案（那个方案没有通过），而是看过 validation 后从 4 个变体里选出来的；本次 test 只跑了一次，没有再调参。投票和 NoteHead 的 test 结果在写方案时已知。
- 按方案，论文中的“可学习版本”改用修正头，NoteHead 作为对照一并报告。只在 MuQ-LC 上测过；MERT 上的可学习版本仍是 NoteHead。
- EG-Solo 没有测（方案里已说明，决定晚于它的结果）。HuQin 和 GOAT 没有做按曲目 / 歌曲重采样。

**三个真实录音数据集的平均（12-31 补算，事后分析）**：Tech99 5 折、HuQin 5 折、GOAT，子集 MA。用已保存的 bootstrap 抽样重新合并（`--combine`），没有训练，也没有重新跑 test。

| 差值 | 平均 | 95% 区间 | p（双侧） |
|---|---|---|---|
| 修正头 − 投票 | +1.02 | [+0.35, +1.81] | 0.0048 |
| 修正头 − NoteHead | +0.83 | [−0.28, +1.94] | 0.15 |
| NoteHead − 投票 | +0.19 | [−0.97, +1.50] | 0.76 |

- **这是事后分析**：数据集的范围（去掉合成的 CSV-TD）是看过 test 结果之后定的。事先写定的检验是上面四个数据集的平均（修正头 − 投票 +1.11 [+0.60, +1.71]），原结果保留不变。
- 文件：`experiments/analysis/note_residual_muqlc_mean3_test.json`。合并前先用同样的抽样复现了四个数据集的结果，与 `note_residual_muqlc_mean_test.json` 完全一致。

### 4.31 统一的主表：固定划分，A、B 各 5 seed；补测修正头（12-28）

方案 `plan_1228_fixed_split_tables.md`（补测前写定）。两张主表用相同的数据集、相同的 test 录音；A、B 之间不比较。版式是看过多数结果后按用户要求定的，不改变哪些检验是事先写定的。缺的 5 折见 `plan_1228_cv5_fill.md`，正在排队。NoteHead 作为对照列进两张表；A 用冻结特征上训练的版本（`plan_1228_notehead_control_mert.md`），以前端到端训练的 MERT NoteHead（4.21）换了整个模型，不放进这张表。

**主表 A：MERTech-style（MERT），最后一个 epoch，固定划分，5 seed（42 / 2026–2029）**，event MI / MA / 子集 MA

| 数据集 | 逐帧读出 | 投票 | NoteHead（冻结特征） | 修正头 |
|---|---|---|---|---|
| Tech99（10 首），MA-T | 91.8 / 74.2 / 79.5 | 92.3 / 76.5 / 82.5 | 92.2 / 76.3 / 82.3 | 92.3 / 76.7 / 82.3 |
| HuQin（12 段，7 首曲目），MA7 | 76.2 / 43.2 / 61.7 | 79.6 / 48.2 / 68.9 | 79.4 / 48.5 / 69.2 | 79.7 / 47.7 / 68.1（补充，不进三个数据集的平均） |
| GOAT（34 段，24 首），MA8 | 76.3 / 38.1 / 38.1 | 81.1 / 44.6 / 44.6 | 80.7 / 43.5 / 43.5 | 80.9 / 44.1 / 44.1 |

**主表 B：MuQ-LC，固定划分，5 seed（42 / 123 / 3407 / 2026 / 2027）**，event MI / MA / 子集 MA

| 数据集 | 规则解码器 | 投票 | NoteHead | 修正头 |
|---|---|---|---|---|
| Tech99（10 首），MA-T | 92.1 / 79.4 / 85.3 | 94.1 / 80.1 / 87.0 | 94.6 / 82.0 / 89.6 | 94.7 / 82.1 / 89.0 |
| HuQin（12 段，7 首曲目），MA7 | 75.2 / 48.1 / 65.2 | 77.2 / 48.0 / 66.3 | 79.1 / 51.7 / 67.4 | 79.2 / 50.5 / 69.5 |
| GOAT（34 段，24 首），MA8 | 79.2 / 48.6 / 48.6 | 81.0 / 52.0 / 52.0 | 81.0 / 53.2 / 53.2 | 81.9 / 54.6 / 54.6 |

**补充表：5 折**，event MI / 子集 MA

| 模型 | 数据集 | 原 decoder | 投票 | NoteHead | 修正头 |
|---|---|---|---|---|---|
| A，1 seed | Tech99（99 首） | `TBD-CV5` | `TBD-CV5` | `TBD-CV5` | `TBD-CV5` |
| A，1 seed | HuQin（57 段，29 首曲目） | 71.3 / 56.1 | 74.7 / 60.7 | 74.6 / 60.9 | 74.6 / 60.0 |
| A，1 seed | GOAT（123 段，95 首） | `TBD-CV5` | `TBD-CV5` | `TBD-CV5` | `TBD-CV5` |
| B，5 seed | Tech99（99 首） | 92.1 / 80.6 | 93.1 / 82.1 | 93.6 / 83.7 | 93.5 / 82.4 |
| B，5 seed | HuQin（57 段，29 首曲目） | 71.6 / 58.7 | 74.0 / 60.8 | 74.5 / 58.7 | 75.1 / 61.0 |
| B，5 seed | GOAT（123 段，95 首） | `TBD-CV5` | `TBD-CV5` | `TBD-CV5` | `TBD-CV5` |

**补测：B 的修正头，固定划分**（`fixed_note_residual_muqlc_{tech99,huqin}_test.json`，按录音 bootstrap 10000 次，双侧；补充结果，没有通过标准）

| | MI | MA | 子集 MA | P / R |
|---|---|---|---|---|
| Tech99，修正头 | 94.7 ± 0.1 | 82.1 ± 0.7 | 89.0 ± 0.8 | 94.3 / 95.0 |
| HuQin，修正头 | 79.2 ± 1.2 | 50.5 ± 3.1 | 69.5 ± 3.3 | 81.0 / 77.6 |

| 比较 | 指标 | Tech99（10 首） | HuQin（12 段 / 7 首） |
|---|---|---|---|
| 修正头 − 投票 | MI | +0.55 [+0.04, +0.96] p 0.036 | +2.02 [+1.22, +2.88] |
| | MA | +1.99 [−0.11, +12.29] p 0.056 | +2.53 [+0.81, +3.81] p 0.002 |
| | 子集 MA | +2.00 [−0.41, +14.22] p 0.074 | +3.23 [+1.86, +4.05] |
| 修正头 − NoteHead | 子集 MA | −0.58 [−1.87, +1.13] p 0.66 | +2.09 [−2.19, +4.35] p 0.33 |

per-class（规则解码器 / 投票 / NoteHead / 修正头）：
- Tech99：vibrato 85.5 / 87.5 / 89.6 / 88.8，plucks 95.6 / 97.6 / 97.8 / 97.8，UP 90.8 / 93.6 / 92.9 / 94.1，DP 86.8 / 83.0 / 93.3 / 89.6，glissando 89.6 / 90.9 / 89.0 / 89.2，tremolo 44.2 / 38.9 / 36.4 / 40.8，PN 63.3 / 69.5 / 74.9 / 74.6
- HuQin：Normal 81.8 / 83.6 / 84.0 / 84.3，Vibrato 71.8 / 73.6 / 76.5 / 77.2，UPort 60.7 / 62.5 / 66.1 / 66.4，DPort 60.9 / 64.5 / 69.2 / 68.2，Trill 73.3 / 72.4 / 80.7 / 79.9，DTG 42.6 / 48.6 / 41.6 / 49.7，Tremolo 65.1 / 58.7 / 53.9 / 60.7，Pizz 2.9 / 0 / 31.6 / 3.1，DianG 21.9 / 16.1 / 13.3 / 15.7，PaoG 0

- **偏乐观**：`all_res` 就是在这两个 validation 集上从 4 个变体里挑出来的；test 录音也已包含在 4.30 的 5 折测试里，不是独立证据。同一方法在 5 折上的子集 MA 差值小得多（+0.27 和 +0.20，都不显著），主张以 5 折和 4 个数据集的平均（4.30）为准。
- HuQin 只有 7 首曲目，按录音的区间偏窄，不要写 p < 0.001。

### 4.32 交叉两种 decoder：MERT + 规则解码器、MuQ-LC + 逐帧读出（12-28，不训练，test）

**这一节改变了主张的写法，引用 4.19、4.21 的“投票 − 逐帧”时必须同时引用本节。** 方案 `plan_1228_cross_readout.md`（test 之前提交；事后分析，没有通过标准）。脚本 `scripts/cross_rule_mert.py`、`muqlc/cross_frame.py`、`scripts/cross_readout_stats.py`，结果 `cross_readout_*.json`。模型和它自己的 onset 不变，只换类别判定。“调参” = 每类阈值在 validation 上选；逐帧读出还可在 onset 后 0 / 40 / 80 ms 中选一个位置，规则解码器选 d+/d−。固定划分和 5 折均为 5 seed。A 的 GOAT 等种子跑完再算。

event MI / MA / 子集 MA：

| 模型，数据集 | 逐帧，原样（0.5，0 ms） | 投票，原样（0.5） | 逐帧，调参 | 规则解码器，调参 | 投票，调参 |
|---|---|---|---|---|---|
| A Tech99（10 首） | 91.8 / 74.2 / 79.5 | 92.3 / 76.5 / 82.5 | 91.9 / 75.2 / 81.0 | 90.3 / 75.7 / 80.2 | 92.2 / 75.7 / 81.5 |
| A HuQin（12 段 / 7 首） | 76.2 / 43.2 / 61.7 | 79.6 / 48.2 / 68.9 | 79.2 / 46.1 / 65.9 | 76.7 / 46.3 / 64.3 | 79.3 / 49.0 / 67.8 |
| B Tech99（10 首） | 77.6 / 54.1 / 57.4 | 94.3 / 81.6 / 88.5 | 93.0 / 78.0 / 84.1 | 92.1 / 79.4 / 85.3 | 94.1 / 80.1 / 87.0 |
| B HuQin（12 段 / 7 首） | 52.9 / 30.9 / 42.6 | 77.5 / 48.6 / 66.4 | 77.9 / 47.3 / 63.7 | 75.2 / 48.1 / 65.2 | 77.2 / 48.0 / 66.3 |
| B GOAT（34 段 / 24 首） | 76.2 / 42.9 / 42.9 | 80.8 / 53.2 / 53.2 | 81.3 / 52.2 / 52.2 | 79.2 / 48.6 / 48.6 | 81.0 / 52.0 / 52.0 |
| B Tech99 5 折（99 首） | 79.0 / 54.5 / 57.6 | 93.2 / 77.5 / 82.4 | 92.6 / 75.7 / 80.6 | 92.1 / 75.9 / 80.6 | 93.1 / 77.2 / 82.1 |
| B HuQin 5 折（57 段 / 29 首） | 54.2 / 37.7 / 42.9 | 73.8 / 51.5 / 61.1 | 74.4 / 49.9 / 61.5 | 71.6 / 49.8 / 58.7 | 74.0 / 50.9 / 60.8 |

配对 bootstrap 10000 次，双侧；Tech99 按录音，HuQin 按曲目，GOAT 按歌曲：

| 模型，数据集 | 投票 − 逐帧（都调参），子集 MA | 同左，MI | 投票 − 规则解码器（都调参），子集 MA | 规则解码器 − 逐帧（都调参），子集 MA |
|---|---|---|---|---|
| A Tech99（10 首） | +0.57 [-3.29, +1.18] p 0.48 | +0.27 [-0.11, +0.68] p 0.28 | +1.29 [-2.31, +2.29] p 0.28 | -0.72 [-1.80, +0.73] p 0.18 |
| A HuQin（12 段 / 7 首） | +1.98 [-0.72, +3.28] 7 首，不报 p | +0.17 [-0.52, +1.23] 7 首，不报 p | +3.56 [+2.04, +5.10] 7 首，不报 p | -1.58 [-5.47, +0.60] 7 首，不报 p |
| B Tech99（10 首） | +2.91 [-7.10, +3.87] p 0.18 | +1.12 [+0.64, +1.65] p < 0.001 | +1.75 [-11.31, +4.07] p 0.25 | +1.16 [-2.15, +4.58] p 0.21 |
| B HuQin（12 段 / 7 首） | +2.54 [-2.93, +4.99] 7 首，不报 p | -0.68 [-1.82, +0.45] 7 首，不报 p | +1.12 [+0.34, +7.51] 7 首，不报 p | +1.42 [-7.80, +3.63] 7 首，不报 p |
| B GOAT（34 段 / 24 首） | -0.14 [-1.59, +2.18] p 0.82 | -0.30 [-0.67, +0.13] p 0.14 | +3.46 [+1.18, +6.08] p 0.0028 | -3.59 [-5.21, -1.96] p < 0.001 |
| B Tech99 5 折（99 首） | +1.50 [+0.64, +2.30] p 0.0012 | +0.45 [+0.26, +0.64] p < 0.001 | +1.53 [+0.86, +2.12] p < 0.001 | -0.03 [-0.63, +0.60] p 0.9 |
| B HuQin 5 折（57 段 / 29 首） | -0.71 [-1.82, +0.31] p 0.14 | -0.40 [-1.07, +0.33] p 0.24 | +2.08 [+0.15, +4.39] p 0.033 | -2.79 [-4.65, -1.36] p < 0.001 |

选中的参数（次数）：
- A Tech99（10 首）：逐帧延迟 40 ms × 4，80 ms × 1；规则解码器 d+/d− 80/0 × 5
- A HuQin（12 段 / 7 首）：逐帧延迟 40 ms × 3，80 ms × 2；规则解码器 d+/d− 0/0 × 3，0/60 × 2
- B Tech99（10 首）：逐帧延迟 80 ms × 5
- B HuQin（12 段 / 7 首）：逐帧延迟 40 ms × 1，80 ms × 4
- B GOAT（34 段 / 24 首）：逐帧延迟 80 ms × 5
- B Tech99 5 折（99 首）：逐帧延迟 40 ms × 9，80 ms × 16
- B HuQin 5 折（57 段 / 29 首）：逐帧延迟 40 ms × 1，80 ms × 24

per-class（调参后：逐帧 / 规则解码器 / 投票）：
- A Tech99（10 首）：vibrato 83.0 / 82.5 / 83.2，plucks 95.5 / 93.7 / 95.7，UP 89.7 / 89.7 / 89.9，DP 81.3 / 82.4 / 80.8，glissando 95.0 / 90.0 / 96.8，tremolo 40.6 / 48.2 / 40.9，PN 41.4 / 43.3 / 42.9；P/R 93.2/90.7 ，89.9/90.6 ，93.4/91.0
- A HuQin（12 段 / 7 首）：Normal 83.4 / 82.6 / 84.4，Vibrato 79.0 / 72.4 / 75.4，UPort 66.7 / 65.0 / 65.4，DPort 64.3 / 58.0 / 64.1，Trill 81.0 / 75.0 / 80.6，DTG 70.6 / 67.2 / 72.0，Tremolo 16.0 / 29.8 / 33.0，Pizz 0.0 / 13.3 / 15.0，DianG 0.0 / 0.0 / 0.0，PaoG 0.0 / 0.0 / 0.0；P/R 80.3/78.1 ，73.2/80.7 ，80.1/78.6
- B Tech99（10 首）：vibrato 84.8 / 85.5 / 87.5，plucks 97.1 / 95.6 / 97.6，UP 90.2 / 90.8 / 93.6，DP 85.4 / 86.8 / 83.0，glissando 90.1 / 89.6 / 90.9，tremolo 41.3 / 44.2 / 38.9，PN 57.1 / 63.3 / 69.5；P/R 93.0/93.0 ，90.8/93.5 ，94.2/94.1
- B HuQin（12 段 / 7 首）：Normal 83.5 / 81.8 / 83.6，Vibrato 75.6 / 71.8 / 73.6，UPort 65.2 / 60.7 / 62.5，DPort 65.3 / 60.9 / 64.5，Trill 77.6 / 73.3 / 72.4，DTG 47.4 / 42.6 / 48.6，Tremolo 31.6 / 65.1 / 58.7，Pizz 9.7 / 2.9 / 0.0，DianG 16.6 / 21.9 / 16.1，PaoG 0.0 / 0.0 / 0.0；P/R 77.9/77.9 ，72.0/78.8 ，79.1/75.5
- B GOAT（34 段 / 24 首）：normal 87.1 / 86.0 / 86.7，dead 28.5 / 29.3 / 30.0，palm_mute 83.9 / 79.9 / 82.8，slide 48.6 / 44.9 / 45.1，bend 60.5 / 54.3 / 61.3，pull 34.7 / 29.3 / 31.1，hammer 54.0 / 44.7 / 51.8，vibrato 20.1 / 20.2 / 27.4；P/R 79.7/83.0 ，75.4/83.5 ，78.7/83.5
- B Tech99 5 折（99 首）：vibrato 81.9 / 81.8 / 83.7，plucks 96.6 / 95.9 / 96.7，UP 89.9 / 89.5 / 90.5，DP 86.2 / 85.7 / 85.2，glissando 89.3 / 89.3 / 89.4，tremolo 45.9 / 47.9 / 47.7，PN 40.0 / 41.4 / 47.4；P/R 92.2/93.1 ，90.8/93.4 ，92.6/93.6
- B HuQin 5 折（57 段 / 29 首）：Normal 79.9 / 78.4 / 80.4，Vibrato 70.4 / 66.5 / 67.6，UPort 62.9 / 58.7 / 60.4，DPort 66.6 / 61.4 / 64.7，Trill 73.1 / 65.0 / 68.1，DTG 41.7 / 40.5 / 43.1，Tremolo 36.2 / 40.9 / 41.5，Pizz 51.2 / 72.0 / 71.6，DianG 17.5 / 14.6 / 12.0，PaoG 0.0 / 0.0 / 0.0；P/R 74.8/74.2 ，67.9/75.9 ，74.8/73.3

- **逐帧读出调好位置和阈值后，和投票的差距大部分消失。** 都调参时，子集 MA 只有 B 的 Tech99 5 折上投票显著更高（+1.50，MI +0.45）；A 的两个数据集、B 的 HuQin 和 GOAT 上都没有显著差别，B 的 HuQin 5 折和 GOAT 上点估计略低于逐帧。
- **所以不能再写“音符级读出优于逐帧读出”而不加限定。** 4.21 的差值（HuQin MI +3.40 等）是相对 MERTech 原样的逐帧规则（onset 那一帧，阈值 0.5）。原因至少有一部分是读取位置：帧激活常在 onset 之后才稳定。
- **仍成立的**：(1) 相对两个系统各自原来的 decoder，投票更好；(2) 投票不调任何参数（0.5）时，子集 MA 在 7 组里有 6 组高于调过参的逐帧读出（只是点估计，没有做检验），另一组 B HuQin 5 折为 61.1 对 61.5；(3) 调参后的投票优于规则解码器：B 的 HuQin 5 折、Tech99 5 折和 GOAT 上显著；A 上也为正，Tech99 不显著。
- **规则解码器不是更强的 decoder**：在 A 上不比调参后的逐帧好；在 B 的 HuQin 5 折和 GOAT 上显著低于调参后的逐帧。
- **MuQ-LC 原样逐帧（0 ms）特别低是对齐问题**：25 Hz 下约一半音符的 onset 帧早于激活标注的起点，不能用它来说明逐帧读出差。
- 4.18 / 4.21 中“逐帧读出不能利用正确的 onset”用的也是原样的逐帧规则，加延迟后是否成立还没有测。

### 4.33 GOAT 电吉他，MERT：投票 − 逐帧（12-28，3 seed：42 / 2026 / 2027，test 34 段 / 24 首）

**训练前写定的主要比较成立**（`plan_1226_goat.md` A：最后一个 epoch，seed 平均，按歌曲 24 配对 bootstrap 10000 次，双侧）。结果 `readout_goat_mert_{last,selected}_test.json`。“逐帧” = MERTech 原样的规则（onset 那一帧，0.5）。

Frame raw（最后一个 epoch）MI 83.6 / MA8 46.3，P/R 85.1 / 82.2。选中的 checkpoint：frame raw 83.7 / 47.9，frame PP 74.8 / 36.3。

| 读出，最后一个 epoch | MI | MA8 | P / R |
|---|---|---|---|
| 逐帧 | 76.4 | 39.8 | 81.8 / 71.7 |
| 投票 | **81.2** | **45.5** | 81.6 / 80.8 |

| 投票 − 逐帧 | MI | MA8 |
|---|---|---|
| **按歌曲 24（主要）** | **+4.76 [+3.35, +5.55] p < 0.001** | **+5.67 [+3.50, +7.64] p < 0.001** |
| 按录音 34 | +4.76 [+3.52, +6.08] p < 0.001 | +5.67 [+3.83, +8.00] p < 0.001 |
| 选中的 checkpoint，按歌曲（次要） | +12.76 [+9.84, +14.22] p < 0.001（68.0 → 80.7） | +11.51 [+8.68, +13.25] p < 0.001（34.9 → 46.4） |

per-class（逐帧 / 投票）：normal 81.5 / 86.6，dead 20.6 / 22.8，palm_mute 84.2 / 85.5，slide 39.7 / 43.4，bend 32.3 / 44.6，pull 29.9 / 35.1，hammer 25.6 / 35.8，vibrato 4.6 / 10.0。8 类都提高，3 个 seed 都为正。提升来自召回率。

- 正文用最后一个 epoch；选中 checkpoint 的差值大，是因为逐帧读出受 checkpoint 影响大（同 4.21）。
- **投票规则对比**（`plan_1226_vote_rules.md`，`vote_rules_mert_goat_last_test.json`，按歌曲）：我们的 − Li et al. 的规则 MI +0.12 [−0.07, +0.32] p 0.21，MA8 −0.23 [−0.86, +1.34] p 0.69，没有差别（81.1 / 45.7 对 81.2 / 45.5）；Li et al. 的规则 − 逐帧 MI +4.64、MA8 +5.90，p 均 < 0.001。收益不依赖具体的投票规则。Holm 校正见 4.34。
- 标注 onset 见 4.21 第 6 点（已换成 3 seed）。
- **没有回答的**：4.32 的对照（逐帧读出在 validation 上选位置和阈值）在 GOAT 的 MERT 上见 4.35。本节只说明投票优于 MERTech 原样的规则。
- 局限同 4.27。seed 2028 / 2029 是后加的补充分析，结论以本节的 3 seed 为准。

### 4.34 HuQin 5 折，MERT：投票 − 逐帧（12-29，57 段 / 29 首各测一次，seed 42）

**训练前写定的主要比较成立**（`plan_1225_huqin_mert_cv.md`：最后一个 epoch，五折合并，按曲目 29 配对 bootstrap 10000 次，双侧）。结果 `readout_cv_mert_huqin_{last,selected}_{test,validation}.json`。“逐帧” = MERTech 原样的规则。第 1、2 折用修好的类别权重从头训练（见方案的 Deviation），没有 NaN。

Frame raw（最后一个 epoch，五折合并）MI 85.3 / MA10 57.9 / MA7 73.7，P/R 86.6 / 83.9。

| 读出，最后一个 epoch | MI | MA10 | MA7 | P / R |
|---|---|---|---|---|
| 逐帧 | 71.3 | 41.6 | 56.1 | 73.6 / 69.2 |
| 投票 | **74.7** | **45.7** | **60.7** | 74.6 / 74.9 |
| 规则解码器（validation 上调参，描述性） | 71.9 | 43.9 | 57.5 | 67.4 / 76.9 |

| 投票 − 逐帧 | MI | MA10 | MA7 |
|---|---|---|---|
| **按曲目 29（主要）** | **+3.40 [+2.66, +4.01] p < 0.001** | +4.06 [+2.65, +4.82] p < 0.001 | **+4.53 [+2.72, +5.85] p < 0.001** |
| 按录音 57 | +3.40 [+2.88, +3.90] p < 0.001 | +4.06 [+2.58, +5.01] p < 0.001 | +4.53 [+2.81, +5.68] p < 0.001 |
| 去掉官方 test 的 7 首，按曲目 22 | +3.31 [+2.35, +4.06] p < 0.001 | +3.88 [+2.42, +4.56] p < 0.001 | +4.07 [+2.21, +5.28] p < 0.001 |
| 选中的 checkpoint，按曲目 | +20.49 [+10.32, +30.54] p < 0.001（54.0 → 74.5） | +12.93 [+8.55, +16.63] p < 0.001 | +17.11 [+11.44, +22.01] p < 0.001（43.1 → 60.2） |

各折（逐帧 → 投票，MI；MA7）：0 折 75.3 → 78.0；64.2 → 68.7。1 折 70.0 → 74.0；51.8 → 56.5。2 折 69.6 → 73.2；51.4 → 57.7。3 折 70.9 → 74.3；59.8 → 61.3。4 折 71.9 → 74.9；63.3 → 68.4。五折全部为正。

per-class（逐帧 / 投票 / 规则解码器）：Normal 78.7 / 81.3 / 79.1，Vibrato 64.1 / 67.5 / 64.5，UPort 55.7 / 61.4 / 60.5，DPort 55.7 / 62.4 / 58.5，Trill 68.3 / 73.4 / 66.9，DTG 35.4 / 36.7 / 35.0，Tremolo 34.9 / 42.0 / 37.7，Pizz 13.5 / 16.2 / 16.3，DianG 10.1 / 16.2 / 20.2，PaoG 0 / 0 / 0。

- 选中的 checkpoint 差值大，仍是逐帧读出受 checkpoint 影响大：第 1 折选中的是 epoch 130，逐帧 MI 只有 27.5，投票 73.6。正文用最后一个 epoch。
- PaoG 一共 24 个音符，都在第 2 折的 test 里，第 1、2 折的训练集里没有，所以 F1 是 0，拉低 MA10；MA7 不含 PaoG。
- 性质：方案在训练前写定，但其中 7 首的官方划分结果和 MuQ-LC 的 5 折结果已看过，是预先写定的扩展，不是独立重复。去掉这 7 首后结论不变。只有 1 个 seed，区间不含 seed 之间的波动。

**投票规则对比**（`plan_1226_vote_rules.md`，`vote_rules_mert_huqin_cv_last_test.json`，按曲目 29），MI / MA7（P / R）：Li et al. 的规则 74.6 / 60.0（73.8 / 75.3），整段 + 阈值 74.2 / 57.0（76.6 / 71.9），活跃帧 + argmax 74.7 / 60.2（74.5 / 74.9），我们的 74.7 / 60.7（74.6 / 74.9）。

- 我们的 − Li et al. 的规则：MI +0.18 [−0.05, +0.39] p 0.11；MA7 +0.62 [+0.03, +1.24] p 0.042。Li et al. 的规则 − 逐帧：MI +3.22 [+2.52, +3.77]，MA7 +3.91 [+2.25, +5.04]，p 均 < 0.001。
- **方案要求的 Holm 校正**，对全部 10 个主要比较（Tech99、HuQin 官方划分、EG-Solo 5 折、GOAT、HuQin 5 折，各 MI 和 sub-MA；取代 4.28 中 6 个比较的校正）：Tech99 MI < 0.001，HuQin 官方划分 MI 0.0036、MA7 0.021；**其余 7 个都不显著**，其中 HuQin 5 折 MA7 0.29、MI 0.67。
- 结论不变：两种规则实际效果基本相同，收益不依赖具体规则。

**4.32 的对照，补 HuQin 5 折**（事后，描述性；`cross_readout_Acv_huqin_test.json`）：逐帧读出在 validation 上选位置和阈值后为 74.5 / 45.7 / 60.4（MI / MA10 / MA7），与同样调参的投票 74.7 / 45.7 / 60.8 没有显著差别（MI +0.23 [−0.14, +0.55] p 0.21，MA7 +0.43 [−0.83, +1.40] p 0.51）。都调参时投票 − 规则解码器 MI +2.86、MA7 +3.35 [+2.12, +4.58]，p 均 < 0.001。与 4.32 一致：本节的差值是相对 MERTech 原样的规则，引用时要同样限定。

### 4.35 GOAT，MERT，5 seed（12-29，补充分析）；GOAT 上的 MERT + 规则解码器

seed 2028 / 2029 是看过 2 个 seed 的中期结果后，为了与其他数据集统一才加的，所以**只作补充，主要结论和 p 值以 4.33 的 3 seed 为准**。结果 `readout_goat_mert_5seed_{last,selected}_test.json`、`cross_readout_A_goat_test.json`。test 34 段 / 24 首，最后一个 epoch，5 seed（42 / 2026–2029）。

Frame raw MI 83.7 / MA8 46.0。选中的 checkpoint：frame raw 83.8 / 47.4，frame PP 75.9 / 36.1。

| 读出 | MI | MA8 | P / R |
|---|---|---|---|
| 逐帧，原样 | 76.3 ± 0.3 | 38.1 ± 2.4 | 81.8 / 71.5 |
| 规则解码器（validation 上调参） | 79.7 ± 0.4 | 43.5 ± 1.6 | 77.9 / 81.5 |
| 投票，0.5 | **81.1 ± 0.3** | **44.6 ± 1.4** | 81.5 / 80.7 |

| 投票 − 逐帧，5 seed 平均 | MI | MA8 |
|---|---|---|
| 按歌曲 24 | +4.79 [+3.53, +5.55] p < 0.001 | +6.49 [+4.37, +8.07] p < 0.001 |
| 按录音 34 | +4.79 [+3.65, +6.01] p < 0.001 | +6.49 [+4.77, +8.34] p < 0.001 |
| 选中的 checkpoint，按歌曲 | +11.02 [+8.38, +12.35] p < 0.001（69.8 → 80.8） | +11.19 [+8.38, +12.93] p < 0.001（34.6 → 45.8） |

per-class（逐帧 / 规则解码器 / 投票）：normal 81.5 / 85.9 / 86.6，dead 20.7 / 23.0 / 23.0，palm_mute 83.5 / 80.8 / 84.5，slide 37.0 / 42.4 / 41.9，bend 30.2 / 39.6 / 44.0，pull 24.4 / 34.4 / 32.7，hammer 23.1 / 34.2 / 34.3，vibrato 4.7 / 7.4 / 10.1。

- 与 3 seed 的结论一致（+4.76 / +5.67），5 个 seed 的 MI 和 MA8 差值都为正。新增两个 seed 的 MA8 偏低（逐帧 35.3、36.0，投票 43.1、43.6），所以 5 seed 的 MA8 均值比 3 seed 低约 1～2 点。
- **4.32 的对照，补 GOAT**（事后，描述性，按歌曲，都在 validation 上调参）：逐帧 81.0 / 44.9，规则解码器 79.7 / 43.5，投票 80.8 / 45.4。投票 − 逐帧 MI −0.14 [−0.50, +0.12] p 0.26，MA8 +0.42 [−0.81, +1.58] p 0.64，没有差别；投票 − 规则解码器 MI +1.15 [+0.45, +1.74] p < 0.001，MA8 +1.89 [+0.11, +3.71] p 0.039。与 4.32 一致，主张仍限定为优于 MERTech 原样的规则。
- `cross_rule_mert.py` 的核对容差由固定 2 改为音符数的万分之三：seed 42 重算的逐帧计数与存档差 1 个匹配、2 个检出（共 11214 个音符），F1 影响约 0.01 点；表中的逐帧和投票一律用存档计数。

### 4.36 MERT 上的修正头和 NoteHead：一次性测试，未达到事先标准（12-29，冻结特征，最后一个 epoch）

**训练前写定的主要比较不成立**（`plan_1227_vote_residual_mert.md`）：修正头 − 投票，三个数据集子集 MA 平均 −0.47 [−1.29, +0.21] p 0.20，0 / 3 个数据集为正。NoteHead 是描述性对照（`plan_1228_notehead_control_mert.md`）。test 只跑一次，按方案不再换变体、不再测第二次。结果 `note_residual_mert_test.json`。

event MI / MA / 子集 MA（P / R），阈值一律固定 0.5：

| 读出 | Tech99（5 seed） | HuQin 5 折（1 seed） | GOAT（5 seed） | HuQin 固定划分（5 seed，补充） |
|---|---|---|---|---|
| 逐帧 | 91.8 / 74.2 / 79.5（92.5 / 91.2） | 71.3 / 41.6 / 56.1（73.6 / 69.2） | 76.3 / 38.1 / 38.1（81.8 / 71.5） | 76.2 / 43.2 / 61.7（79.3 / 73.4） |
| 投票 | 92.3 / 76.5 / 82.5（92.7 / 92.0） | 74.7 / 45.7 / 60.7（74.6 / 74.9） | 81.1 / 44.6 / 44.6（81.5 / 80.7） | 79.6 / 48.2 / 68.9（80.2 / 79.0） |
| NoteHead | 92.2 / 76.3 / 82.3（92.3 / 92.0） | 74.6 / 45.6 / 60.9（73.7 / 75.4） | 80.7 / 43.5 / 43.5（80.4 / 81.1） | 79.4 / 48.5 / 69.2（79.5 / 79.3） |
| 修正头 | 92.3 / 76.7 / 82.3（92.6 / 91.9） | 74.6 / 44.7 / 60.0（74.4 / 74.9） | 80.9 / 44.1 / 44.1（80.9 / 80.8） | 79.7 / 47.7 / 68.1（80.2 / 79.2） |

| 数据集，子集 MA（单位） | 修正头 − 投票 | NoteHead − 投票 | 修正头 − NoteHead |
|---|---|---|---|
| Tech99，MA-T（10 首，5 seed） | −0.23 [−2.55, +0.78] p 0.67 | −0.24 [−2.67, +0.35] p 0.38 | +0.01 [−0.64, +0.94] p 0.83 |
| HuQin 5 折，MA7（29 首曲目，1 seed） | −0.65 [−1.28, +0.67] p 0.35 | +0.20 [−0.68, +2.36] p 0.63 | −0.85 [−1.93, −0.24] p 0.006 |
| GOAT，MA8（24 首歌，5 seed） | −0.53 [−1.76, +0.64] p 0.40 | −1.16 [−2.38, −0.03] p 0.044 | +0.62 [−0.02, +1.30] p 0.059 |
| **三个数据集平均** | **−0.47 [−1.29, +0.21] p 0.20（主要）** | −0.40 [−1.25, +0.40] p 0.30 | −0.07 [−0.54, +0.36] p 0.74 |
| 三个数据集平均，MI | −0.14 [−0.33, +0.04] p 0.13 | −0.24 [−0.41, −0.06] p 0.010 | +0.10 [−0.02, +0.22] p 0.10 |

修正头 − 逐帧（子集 MA）：Tech99 +2.85 p 0.057，HuQin 5 折 +3.88 p < 0.001，GOAT +5.96 p < 0.001，平均 +4.23 [+2.93, +5.02] p < 0.001；NoteHead − 逐帧平均 +4.30 [+2.85, +5.29] p < 0.001；投票 − 逐帧平均 +4.70 [+3.30, +5.65] p < 0.001。HuQin 固定划分（7 首，不报 p）：修正头 − 投票 MA7 −0.83 [−1.22, +0.79]，NoteHead − 投票 +0.33 [−2.15, +1.50]。

per-class（投票 / NoteHead / 修正头）：
- Tech99：vibrato 82.8 / 82.4 / 82.8，plucks 95.9 / 95.9 / 95.9，UP 89.5 / 89.8 / 90.0，DP 83.2 / 84.6 / 84.6，glissando 97.6 / 95.7 / 95.8，tremolo 40.5 / 40.3 / 42.7，PN 46.3 / 45.4 / 44.8
- HuQin 5 折：Normal 81.3 / 80.6 / 80.9，Vibrato 67.5 / 67.8 / 68.2，UPort 61.4 / 62.6 / 61.3，DPort 62.4 / 62.4 / 62.3，Trill 73.4 / 72.4 / 72.1，DTG 36.7 / 39.9 / 36.9，Tremolo 42.0 / 40.3 / 38.4，Pizz 16.2 / 11.7 / 12.5，DianG 16.2 / 17.9 / 14.7，PaoG 0 / 0 / 0
- GOAT：normal 86.6 / 86.6 / 86.6，dead 23.0 / 23.1 / 23.1，palm_mute 84.5 / 80.2 / 81.2，slide 41.9 / 41.9 / 43.2，bend 44.0 / 43.2 / 45.1，pull 32.7 / 31.1 / 31.4，hammer 34.3 / 33.1 / 33.1，vibrato 10.1 / 8.6 / 9.1

- **修正头的结论只限于 MuQ-LC（4.30）**，不能写“修正头对两个系统都有效”。在 MERT 上，学习的读出不比投票好；音符级读出（投票、NoteHead、修正头）都好于原来的逐帧规则。
- **可能的原因**（没有单独验证）：MERT 整个模型在训练集上微调过，投票在训练音符上已有 99.7–100% 完全正确，几乎没有错误可学；这一点在方案里事先写明。validation 上 Tech99 seed 42 的 +2.1 没有带到 test，那里的 epoch 就是用 validation 选的。
- 与 MuQ-LC 的另一处不同：这里固定 0.5，MuQ-LC 的每类阈值在 validation 上选。所以两边结果不同，不能全部归因于 backbone。
- 核对：测试脚本中的逐帧和投票与 4.21、4.34、4.35 一致。

### 4.37 MERT + 规则解码器，标注 onset（2027-01-01，不训练，不调参，事后补充）

补一格：4.21 第 6 点的逐帧和投票都有标注 onset 的结果，规则解码器在 MERT 上只有预测 onset（4.32、4.35）。方案 `plan_0101_rule_ref_onset.md`（算这一格之前提交，`7cdd37e`；其他格当时都已看过）。脚本 `scripts/ref_onset_rule_mert.py`，结果 `ref_onset_rule_mert_last_test.json`。最后一个 epoch，固定划分 test，5 seed（42 / 2026–2029）。唯一的改动是 onset 来源；每个 seed 的 η、d+、d− 沿用 validation 上用预测 onset 调好的值。

规则解码器，5 seed 平均（MA*：Tech99 去掉 tremolo，HuQin 为 MA7，GOAT 等于 MA）：

| 数据集 | onset | MI | MA | MA* | P | R |
|---|---|---|---|---|---|---|
| Tech99 | 预测 | 90.3 | 75.7 | 80.2 | 89.9 | 90.6 |
| Tech99 | 标注 | 90.9 | 81.6 | 80.4 | 90.8 | 91.1 |
| Tech99 | 标注 − 预测 | +0.7 | +5.9 | +0.2 | +0.9 | +0.5 |
| HuQin | 预测 | 76.7 | 46.3 | 64.3 | 73.2 | 80.7 |
| HuQin | 标注 | 83.9 | 56.0 | 70.9 | 77.8 | 91.1 |
| HuQin | 标注 − 预测 | +7.2 | +9.7 | +6.6 | +4.6 | +10.4 |
| GOAT | 预测 | 79.7 | 43.5 | 43.5 | 77.9 | 81.5 |
| GOAT | 标注 | 86.9 | 52.3 | 52.3 | 84.7 | 89.1 |
| GOAT | 标注 − 预测 | +7.2 | +8.8 | +8.8 | +6.9 | +7.6 |

每个 seed 的 event MI（预测 → 标注）：

| seed | Tech99 | HuQin | GOAT |
|---|---|---|---|
| 42 | 89.9 → 90.6（+0.68） | 76.9 → 84.1（+7.24） | 80.3 → 87.4（+7.07） |
| 2026 | 90.3 → 91.1（+0.77） | 77.0 → 84.0（+6.95） | 79.4 → 86.6（+7.20） |
| 2027 | 90.4 → 91.0（+0.63） | 76.4 → 83.7（+7.35） | 79.7 → 86.8（+7.07） |
| 2028 | 90.0 → 90.7（+0.67） | 77.0 → 84.2（+7.21） | 79.3 → 86.6（+7.29） |
| 2029 | 90.7 → 91.3（+0.66） | 76.3 → 83.5（+7.24） | 79.5 → 86.9（+7.45） |
| 上升 / 下降 | 5 / 0 | 5 / 0 | 5 / 0 |

三种读出并列，event MI（预测 → 标注）：

| MERT | 逐帧（MERTech 规则，0.5） | 规则解码器 | 投票（0.5） |
|---|---|---|---|
| Tech99 | 91.8 → 86.4 | 90.3 → 90.9 | 92.3 → 93.2 |
| HuQin | 76.2 → 64.6 | 76.7 → 83.9 | 79.6 → 90.9 |
| GOAT | 76.3 → 77.9 | 79.7 → 86.9 | 81.1 → 88.9 |

- **符合事先定好的第一条：HuQin 和 Tech99 都上升。在 MERT 上，逐帧规则的这种下降没有出现在规则解码器上。** HuQin +7.2，Tech99 +0.7，GOAT +7.2，每个数据集 5 个 seed 的 MI 都上升。
- **Tech99 的上升很小。** MA* 只 +0.2（4 个 seed 升，1 个略降）；MA +5.9 几乎全部来自 tremolo（48.2 → 88.8，只有 11 个音符）。
- 有标注 onset 时，投票的 MI 仍高于规则解码器（Tech99 93.2 对 90.9，HuQin 90.9 对 83.9，GOAT 88.9 对 86.9）。参数情况不同：规则解码器用 validation 上调过的阈值和窗口，投票固定 0.5。
- **措辞**：下降只能写成 MERTech 原样规则（onset 那一帧，0.5）的现象，不能写成“只读 onset 附近的规则都会下降”。规则解码器读的是 onset + d+ 之后 160 ms 内的最大值，还减去 onset 前的激活，阈值也调过；这一格不能分辨是哪一点避免了下降。
- 没有做显著性检验，与这一组其他格一致。
- 核对：五个已知格的 15 个 5 seed 平均 MI 全部复现；规则解码器 + 预测 onset 的每类计数与存档完全相同（15 个 run 差 0）；贪心匹配的 TP 与 mir_eval 最优匹配相同。

### 4.38 两套阈值条件，两个系统：逐帧、规则解码器、投票、NoteHead、修正头（2027-01-02，不训练，事后补充）

方案 `plan_0102_two_regimes.md`（算缺的格子之前提交，`4e67925`；其余格子当时都已看过，没有通过标准）。脚本 `scripts/two_regimes_mert.py`、`muqlc/two_regimes.py`、`scripts/two_regimes_stats.py`，结果 `two_regimes_{A,B}_{tech99,huqin,goat}_test.json`。固定划分 test，各 5 seed。A = MERT，最后一个 epoch；B = MuQ-LC。

- **原始**：每类都用 0.5。**调参**：每个 seed 在 validation 上为每类选一个阈值（0.05–0.95，步长 0.025）。规则解码器另外选 d+/d−，这是它本来的设计，所以没有原始版。
- **逐帧只读 onset 那一帧，调参时只调每类阈值**（用户的定义）。4.32 里的逐帧调参还可以往后读 40 / 80 ms，是另一种更强的对照，数字见下面最后一张表。
- 新算的格子：A 的逐帧、NoteHead、修正头（调参）；B 的逐帧（调参）、NoteHead、修正头（原始）。

**A：MERT**，event MI / MA / MA*（MA*：Tech99 去掉 tremolo，HuQin 为 MA7，GOAT 等于 MA）

| 数据集 | 读出 | 原始（0.5） | 调参（validation） | P / R，原始 | P / R，调参 |
|---|---|---|---|---|---|
| Tech99（10 首） | 逐帧（onset 帧） | 91.8 / 74.2 / 79.5 | 91.4 / 73.0 / 78.9 | 92.5 / 91.2 | 92.7 / 90.3 |
| Tech99（10 首） | 规则解码器 | 无 | 90.3 / 75.7 / 80.2 | 无 | 89.9 / 90.6 |
| Tech99（10 首） | 投票 | 92.3 / 76.5 / 82.5 | 92.2 / 75.7 / 81.5 | 92.7 / 92.0 | 93.4 / 91.0 |
| Tech99（10 首） | NoteHead | 92.2 / 76.3 / 82.3 | 92.1 / 76.1 / 81.8 | 92.3 / 92.0 | 92.5 / 91.7 |
| Tech99（10 首） | 修正头 | 92.3 / 76.7 / 82.3 | 92.2 / 76.2 / 82.3 | 92.6 / 91.9 | 92.8 / 91.7 |
| HuQin（12 段 / 7 首） | 逐帧（onset 帧） | 76.2 / 43.2 / 61.7 | 76.3 / 44.4 / 61.7 | 79.3 / 73.4 | 75.2 / 77.4 |
| HuQin（12 段 / 7 首） | 规则解码器 | 无 | 76.7 / 46.3 / 64.3 | 无 | 73.2 / 80.7 |
| HuQin（12 段 / 7 首） | 投票 | 79.6 / 48.2 / 68.9 | 79.3 / 49.0 / 67.8 | 80.2 / 79.0 | 80.1 / 78.6 |
| HuQin（12 段 / 7 首） | NoteHead | 79.4 / 48.5 / 69.2 | 79.2 / 48.9 / 69.1 | 79.5 / 79.3 | 79.0 / 79.3 |
| HuQin（12 段 / 7 首） | 修正头 | 79.7 / 47.7 / 68.1 | 79.7 / 47.6 / 68.0 | 80.2 / 79.2 | 80.2 / 79.2 |
| GOAT（34 段 / 24 首） | 逐帧（onset 帧） | 76.3 / 38.1 / 38.1 | 79.5 / 41.8 / 41.8 | 81.8 / 71.5 | 77.4 / 81.6 |
| GOAT（34 段 / 24 首） | 规则解码器 | 无 | 79.7 / 43.5 / 43.5 | 无 | 77.9 / 81.5 |
| GOAT（34 段 / 24 首） | 投票 | 81.1 / 44.6 / 44.6 | 80.8 / 45.4 / 45.4 | 81.5 / 80.7 | 80.4 / 81.2 |
| GOAT（34 段 / 24 首） | NoteHead | 80.7 / 43.5 / 43.5 | 80.6 / 43.9 / 43.9 | 80.4 / 81.1 | 80.3 / 80.9 |
| GOAT（34 段 / 24 首） | 修正头 | 80.9 / 44.1 / 44.1 | 80.8 / 44.5 / 44.5 | 80.9 / 80.8 | 80.8 / 80.8 |

**B：MuQ-LC**，event MI / MA / MA*

| 数据集 | 读出 | 原始（0.5） | 调参（validation） | P / R，原始 | P / R，调参 |
|---|---|---|---|---|---|
| Tech99（10 首） | 逐帧（onset 帧） | 77.6 / 54.1 / 57.4 | 78.1 / 54.4 / 58.3 | 77.1 / 78.1 | 73.7 / 83.1 |
| Tech99（10 首） | 规则解码器 | 无 | 92.1 / 79.4 / 85.3 | 无 | 90.8 / 93.5 |
| Tech99（10 首） | 投票 | 94.3 / 81.6 / 88.5 | 94.1 / 80.1 / 87.0 | 94.1 / 94.6 | 94.2 / 94.1 |
| Tech99（10 首） | NoteHead | 94.7 / 81.5 / 89.6 | 94.6 / 82.0 / 89.6 | 95.0 / 94.5 | 94.6 / 94.6 |
| Tech99（10 首） | 修正头 | 94.8 / 82.3 / 89.3 | 94.7 / 82.1 / 89.0 | 95.1 / 94.6 | 94.3 / 95.0 |
| HuQin（12 段 / 7 首） | 逐帧（onset 帧） | 52.9 / 30.9 / 42.6 | 65.0 / 37.7 / 47.4 | 63.3 / 45.5 | 59.7 / 71.3 |
| HuQin（12 段 / 7 首） | 规则解码器 | 无 | 75.2 / 48.1 / 65.2 | 无 | 72.0 / 78.8 |
| HuQin（12 段 / 7 首） | 投票 | 77.5 / 48.6 / 66.4 | 77.2 / 48.0 / 66.3 | 78.9 / 76.3 | 79.1 / 75.5 |
| HuQin（12 段 / 7 首） | NoteHead | 79.5 / 48.7 / 66.8 | 79.1 / 51.7 / 67.4 | 82.1 / 77.2 | 80.2 / 77.9 |
| HuQin（12 段 / 7 首） | 修正头 | 79.7 / 50.0 / 68.7 | 79.2 / 50.5 / 69.5 | 82.2 / 77.3 | 81.0 / 77.6 |
| GOAT（34 段 / 24 首） | 逐帧（onset 帧） | 76.2 / 42.9 / 42.9 | 77.2 / 43.4 / 43.4 | 75.5 / 76.9 | 72.5 / 82.4 |
| GOAT（34 段 / 24 首） | 规则解码器 | 无 | 79.2 / 48.6 / 48.6 | 无 | 75.4 / 83.5 |
| GOAT（34 段 / 24 首） | 投票 | 80.8 / 53.2 / 53.2 | 81.0 / 52.0 / 52.0 | 78.9 / 82.7 | 78.7 / 83.5 |
| GOAT（34 段 / 24 首） | NoteHead | 81.5 / 52.3 / 52.3 | 81.0 / 53.2 / 53.2 | 80.4 / 82.6 | 79.7 / 82.4 |
| GOAT（34 段 / 24 首） | 修正头 | 82.0 / 54.1 / 54.1 | 81.9 / 54.6 / 54.6 | 81.3 / 82.8 | 80.9 / 82.8 |

**差值，都调参**（配对 bootstrap 10000 次，双侧；Tech99 按录音，HuQin 按曲目，只有 7 首，不报 p，GOAT 按歌曲；描述性）

| 系统，数据集 | 投票 − 逐帧 | 投票 − 规则解码器 | NoteHead − 投票 | 修正头 − 投票 |
|---|---|---|---|---|
| A Tech99 | MI +0.74 [+0.30, +1.28] p < 0.001；MA* +2.59 [-1.98, +4.63] p 0.209 | MI +1.92 [-0.07, +4.49] p 0.127；MA* +1.29 [-2.31, +2.29] p 0.284 | MI -0.09 [-0.27, +0.09] p 0.307；MA* +0.29 [-1.72, +3.02] p 0.795 | MI +0.05 [-0.18, +0.33] p 0.687；MA* +0.73 [-0.76, +3.50] p 0.219 |
| A HuQin | MI +3.06 [+2.54, +3.42]；MA* +6.12 [+3.32, +7.08] | MI +2.63 [+0.91, +4.37]；MA* +3.56 [+2.04, +5.10] | MI -0.18 [-0.32, +0.07]；MA* +1.25 [-0.69, +2.66] | MI +0.36 [+0.23, +0.63]；MA* +0.15 [-0.18, +1.31] |
| A GOAT | MI +1.33 [+0.83, +2.06] p < 0.001；MA* +3.52 [+1.94, +5.09] p < 0.001 | MI +1.15 [+0.45, +1.74] p < 0.001；MA* +1.89 [+0.11, +3.71] p 0.039 | MI -0.22 [-0.53, +0.19] p 0.270；MA* -1.47 [-2.74, +0.02] p 0.054 | MI -0.03 [-0.40, +0.35] p 0.935；MA* -0.85 [-1.91, +0.39] p 0.219 |
| B Tech99 | MI +16.04 [+11.33, +20.19] p < 0.001；MA* +28.77 [+20.61, +31.94] p < 0.001 | MI +1.98 [+0.77, +3.40] p < 0.001；MA* +1.75 [-11.31, +4.07] p 0.247 | MI +0.54 [-0.15, +1.15] p 0.128；MA* +2.58 [-0.32, +13.54] p 0.071 | MI +0.55 [+0.04, +0.96] p 0.036；MA* +2.00 [-0.41, +14.22] p 0.074 |
| B HuQin | MI +12.24 [+11.20, +13.68]；MA* +18.88 [+11.16, +21.83] | MI +2.01 [+0.95, +3.09]；MA* +1.12 [+0.34, +7.51] | MI +1.84 [+0.44, +2.89]；MA* +1.14 [-1.72, +3.57] | MI +2.02 [+1.36, +3.21]；MA* +3.23 [+2.03, +4.27] |
| B GOAT | MI +3.85 [+2.42, +6.58] p < 0.001；MA* +8.63 [+4.43, +12.55] p < 0.001 | MI +1.81 [+1.05, +3.00] p < 0.001；MA* +3.46 [+1.18, +6.08] p 0.003 | MI -0.03 [-0.68, +1.17] p 0.968；MA* +1.13 [-1.42, +4.43] p 0.544 | MI +0.86 [+0.48, +1.28] p < 0.001；MA* +2.57 [+0.44, +4.37] p 0.008 |

**差值，都用 0.5**

| 系统，数据集 | 投票 − 逐帧 | NoteHead − 投票 | 修正头 − 投票 |
|---|---|---|---|
| A Tech99 | MI +0.51 [+0.12, +1.04] p 0.003；MA* +3.08 [+0.32, +5.09] p 0.023 | MI -0.19 [-0.38, -0.04] p 0.011；MA* -0.24 [-2.67, +0.35] p 0.379 | MI -0.09 [-0.32, +0.13] p 0.422；MA* -0.23 [-2.55, +0.78] p 0.668 |
| A HuQin | MI +3.40 [+2.86, +3.77]；MA* +7.22 [+3.39, +8.31] | MI -0.23 [-0.44, +0.22]；MA* +0.33 [-2.13, +1.51] | MI +0.14 [-0.04, +0.53]；MA* -0.83 [-1.22, +0.78] |
| A GOAT | MI +4.79 [+3.53, +5.55] p < 0.001；MA* +6.49 [+4.37, +8.07] p < 0.001 | MI -0.33 [-0.70, +0.07] p 0.092；MA* -1.16 [-2.39, -0.02] p 0.043 | MI -0.22 [-0.72, +0.17] p 0.318；MA* -0.53 [-1.71, +0.62] p 0.416 |
| B Tech99 | MI +16.76 [+11.43, +21.59] p < 0.001；MA* +31.10 [+22.77, +38.54] p < 0.001 | MI +0.38 [-0.23, +0.90] p 0.209；MA* +1.06 [-1.80, +2.93] p 0.345 | MI +0.49 [-0.02, +0.87] p 0.061；MA* +0.74 [-1.63, +2.50] p 0.384 |
| B HuQin | MI +24.58 [+21.68, +26.22]；MA* +23.87 [+17.02, +26.62] | MI +2.01 [+0.92, +2.93]；MA* +0.41 [-1.89, +5.56] | MI +2.13 [+1.56, +3.05]；MA* +2.29 [+1.06, +3.29] |
| B GOAT | MI +4.59 [+3.09, +7.92] p < 0.001；MA* +10.29 [+5.75, +14.44] p < 0.001 | MI +0.72 [-0.05, +2.19] p 0.079；MA* -0.86 [-3.14, +2.74] p 0.617 | MI +1.28 [+0.86, +1.97] p < 0.001；MA* +0.97 [-1.71, +3.79] p 0.364 |

**逐帧调参的两种定义对比**，MI / MA* ，都在 validation 上调参

| 系统，数据集 | 逐帧，只调阈值（本节） | 逐帧，阈值 + 时延 0/40/80 ms（4.32、4.35） | 投票，调参 |
|---|---|---|---|
| A Tech99 | 91.4 / 78.9 | 91.9 / 81.0 | 92.2 / 81.5 |
| A HuQin | 76.3 / 61.7 | 79.2 / 65.9 | 79.3 / 67.8 |
| A GOAT | 79.5 / 41.8 | 81.0 / 44.9 | 80.8 / 45.4 |
| B Tech99 | 78.1 / 58.3 | 93.0 / 84.1 | 94.1 / 87.0 |
| B HuQin | 65.0 / 47.4 | 77.9 / 63.7 | 77.2 / 66.3 |
| B GOAT | 77.2 / 43.4 | 81.3 / 52.2 | 81.0 / 52.0 |

per-class，新算的读出（逐帧原始 / 逐帧调参 / NoteHead 原始 / NoteHead 调参 / 修正头原始 / 修正头调参）：
- A Tech99：vibrato 81.8 / 81.8 / 82.4 / 82.8 / 82.8 / 83.0，plucks 95.7 / 95.4 / 95.9 / 95.8 / 95.9 / 95.9，UP 87.4 / 87.3 / 89.8 / 88.7 / 90.0 / 90.0，DP 74.1 / 74.6 / 84.6 / 84.6 / 84.6 / 84.6，glissando 96.3 / 94.5 / 95.7 / 94.8 / 95.8 / 95.4，tremolo 42.6 / 37.4 / 40.3 / 41.9 / 42.7 / 39.8，PN 41.4 / 40.1 / 45.4 / 44.2 / 44.8 / 44.8
- A HuQin：Normal 81.8 / 82.2 / 84.1 / 84.1 / 84.3 / 84.3，Vibrato 72.9 / 72.9 / 75.8 / 76.3 / 77.6 / 78.2，UPort 61.4 / 61.2 / 66.3 / 65.3 / 66.0 / 66.3，DPort 57.2 / 57.8 / 63.7 / 62.9 / 64.2 / 64.0，Trill 75.4 / 73.2 / 81.2 / 81.7 / 81.2 / 80.8，DTG 67.0 / 70.0 / 72.5 / 72.6 / 72.7 / 72.8，Tremolo 16.1 / 14.8 / 41.0 / 40.9 / 30.4 / 29.7，Pizz 0.0 / 12.0 / 0.0 / 5.0 / 0.0 / 0.0，DianG 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0，PaoG 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0
- A GOAT：normal 81.5 / 85.7 / 86.6 / 86.5 / 86.6 / 86.6，dead 20.7 / 22.1 / 23.1 / 23.0 / 23.1 / 23.0，palm_mute 83.5 / 80.8 / 80.2 / 79.4 / 81.2 / 80.9，slide 37.0 / 42.7 / 41.9 / 42.2 / 43.2 / 43.6，bend 30.2 / 33.1 / 43.2 / 42.9 / 45.1 / 45.5，pull 24.4 / 31.9 / 31.1 / 30.8 / 31.4 / 32.1，hammer 23.1 / 31.6 / 33.1 / 36.6 / 33.1 / 34.1，vibrato 4.7 / 6.6 / 8.6 / 9.6 / 9.1 / 10.2
- B Tech99：vibrato 54.1 / 57.3 / 89.3 / 89.6 / 89.2 / 88.8，plucks 86.2 / 86.7 / 97.8 / 97.8 / 97.9 / 97.8，UP 58.0 / 58.4 / 92.9 / 92.9 / 93.5 / 94.1，DP 26.4 / 26.8 / 92.7 / 93.3 / 90.7 / 89.6，glissando 84.6 / 84.9 / 89.8 / 89.0 / 90.0 / 89.2，tremolo 33.9 / 31.4 / 32.7 / 36.4 / 40.7 / 40.8，PN 35.3 / 35.5 / 75.1 / 74.9 / 74.5 / 74.6
- B HuQin：Normal 57.4 / 74.9 / 84.0 / 84.0 / 84.5 / 84.3，Vibrato 46.8 / 52.3 / 76.7 / 76.5 / 77.3 / 77.2，UPort 47.8 / 47.6 / 66.2 / 66.1 / 65.8 / 66.4，DPort 47.8 / 49.8 / 70.0 / 69.2 / 68.6 / 68.2，Trill 48.7 / 48.7 / 81.7 / 80.7 / 80.7 / 79.9，DTG 32.0 / 38.2 / 43.8 / 41.6 / 45.6 / 49.7，Tremolo 17.5 / 20.1 / 45.4 / 53.9 / 58.3 / 60.7，Pizz 0.0 / 33.9 / 5.7 / 31.6 / 0.0 / 3.1，DianG 11.1 / 11.6 / 13.3 / 13.3 / 18.9 / 15.7，PaoG 0.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.0
- B GOAT：normal 83.1 / 84.2 / 87.0 / 86.9 / 87.2 / 87.1，dead 32.8 / 28.7 / 30.8 / 30.5 / 31.3 / 31.1，palm_mute 80.6 / 79.1 / 82.1 / 78.4 / 83.3 / 81.3，slide 33.1 / 32.5 / 51.1 / 52.3 / 56.4 / 57.3，bend 43.6 / 44.0 / 65.1 / 64.6 / 67.4 / 66.3，pull 19.9 / 25.1 / 33.8 / 40.4 / 28.8 / 29.5，hammer 40.7 / 43.3 / 52.4 / 50.0 / 54.3 / 53.2，vibrato 9.3 / 10.3 / 16.2 / 22.1 / 24.3 / 31.0

- **固定读 onset 帧时，只调阈值补不回差距。** 两套条件下，投票的 MI 和 MA* 在两个系统、三个数据集上都高于逐帧（点估计 12 / 12）。都调参时，A 的 GOAT（MI、MA*）和 Tech99 的 MI 显著，A Tech99 的 MA* 不显著（p 0.21）；A HuQin 只有 7 首，区间在 0 以上。
- **这个结论只限于固定读 onset 帧的规则。** 允许往后读 40 / 80 ms 时差距大部分消失（上表；4.32、4.35）。引用本节的逐帧调参必须同时说明这一点，不能写“调过参的逐帧读出仍不如投票”而不加限定。
- **B 的逐帧差距主要是 25 Hz 的对齐问题**（4.32），不能当作逐帧读出本身的损失。
- **A 上只调阈值对逐帧作用不一**：GOAT MI +3.2，HuQin MI +0.1，Tech99 MI −0.4。
- **调参对音符级读出作用很小，也不总是变好**：投票、NoteHead、修正头在 MI 上的变化都在 0.6 点以内。
- **修正头 − 投票**：A 调参后是 Tech99 +0.73、HuQin +0.15、GOAT −0.85（MA*，区间都包含 0），仍看不出提升，4.36 的预定测试（0.5，未通过）不变。**B 的 GOAT 上，MA* 的优势依赖阈值条件**：调参 +2.57（p 0.008），0.5 时只有 +0.97（p 0.36）；MI 两种条件下都显著。
- 投票高于规则解码器（都调参）的结论不变，见 4.32、4.35。
- 引用主要数字时用各系统本来的条件：A 用原始，B 用调参，不按方法或数据集挑较好的一列。方案原定另一套放补充表；按用户决定，论文主表把两套并列给出。
- A 的学习头，epoch 已用 validation 选过，再在同一 validation 上选阈值，等于用了两次。
- 核对：30 个 run 全部通过。A 的 0.5 结果与 4.36 逐 seed 一致，调参的投票与 4.32 的存档计数完全相同（规则解码器直接取存档计数）；B 的规则解码器、投票、NoteHead、修正头（调参）与存档的 5 seed 结果一致，逐帧（0.5）和投票与 4.32 的计数完全相同。
