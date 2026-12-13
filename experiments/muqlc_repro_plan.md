# MuQ-LC 复现计划（s42）

论文：arXiv 2611.37483v1，"MuQ-LC: Long-Context Music Representation Adaptation for Guzheng Playing Technique Detection"。
目标：只跑 seed 42，复现 Tech99 官方 test 上的主结果（论文 Table 1 / 3 / 5），并和我们的 MERTech 系列放在同一评估口径下比较。

## 论文目标数字（Tech99 test，3 个 seed 均值；s42 单独值来自附录摘要，未逐字核对）

| 阶段 | frame MA | frame MI | event MA | event MI |
|---|---|---|---|---|
| B0：3 s 训练与推理 | 82.89（s42 约 82.35） | 91.80 | | |
| B1：18 s 训练，不重叠推理 | 85.80（s42 约 85.89） | 93.01 | | |
| B2：18 s 窗口、6 s 步长的重叠推理（= MuQ-LC） | 88.11（s42 约 87.88） | 93.46 | 81.06（解耦 onset 头） | 92.74 |

注意：论文的 frame 是 25 Hz 网格、阈值 0.5、没有后处理，属于"原始口径"。论文对 MERTech 的比较直接抄了 MERTech 原文的 PP 口径数字（80.4 / 90.0），两边口径不一致。我们复现时会同时报告两种口径。

## 已从论文和 MuQ 配置中确认的设定

- 编码器：`OpenMuQ/MuQ-large-msd-iter`（pip 包 `muq`）。24 kHz 输入，帧率 25 Hz，dim 1024。
- 论文说的"12 个 Conformer block"就是 MuQ 自己的编码器（Wav2Vec2-Conformer，12 层，卷积核 31，rotary 位置编码，max_source_positions 5000），不是另外加的头。因为位置编码是 rotary，18 s（450 帧）输入不需要改结构。
- 冻结声学前端和位置模块；12 个 block 和最后的 norm 全部微调，不用 LoRA。
- 帧活动头：LayerNorm → Conv1d(k3, 1024→128) → GELU+Dropout(0.15) → Conv1d(k3, 128→128) → LayerNorm → GELU+Dropout → Conv1d(k1, 128→7)。
- 长上下文：K 个连续、不重叠的 3 s 段拼成一个窗口（K=6，即 18 s）。窗口不跨录音；短尾组按实际段数，用 mask 处理。头按每 75 帧切片分别作用（Eq. 13）。
- 重叠推理（Eq. 14）：18 s 窗口、6 s 步长，加一个移位窗口覆盖录音末尾；对 logit 求平均后再过 sigmoid。
- 损失：
  - 帧加权 BCE + 0.25 × clip 级 BCE（Eq. 3–9）；
  - clip logit = 0.65·max + 0.35·mean；
  - 正样本权重 = clip(sqrt((N−N_c)/N_c), 1, 8)，在训练集上统计。
- 优化：AdamW，编码器 lr 3e-6、头 lr 1e-4，weight decay 0.005，梯度裁剪 1；每次更新约 8 个 3 s 段；最多 24 个 epoch，patience 8；按 validation frame MA（阈值 0.5）选 checkpoint。
- onset 头（解耦）：
  - 在冻结的 18 s 编码器上训练；1024→128，GroupNorm+GELU，4 个膨胀深度可分离残差块（膨胀率 1/2/4/8），128→1。
  - 目标是 σ=0.9 帧的高斯；损失见 Eq. 15–16（稀有度加权 BCE + 0.1×soft Dice）。
  - AdamW，lr 4e-4，weight decay 0.007；按 validation event MA 选。
- 事件解码（Eq. 17–20）：
  - onset 峰值超过阈值，再做 NMS；
  - 每类在 [τ+d+, τ+d++160 ms] 内取帧激活最大值 A+，在 [τ+d−−160 ms, τ+d−) 内取最大值 A−；
  - 满足 A+ ≥ η_c 且 A+ − 0.5·A− ≥ 0.08 时接受该类；
  - η_c、d+、d−、onset 阈值、NMS 窗口都在 validation 上选。
- 数据划分：Tech99 官方划分，训练 79 首、验证 10 首、测试 10 首（和我们现有的一致）。

## 论文没写清、需要我们自己假设的地方（结果里会标注）

1. **"共享的续训 checkpoint"**：论文说 B1 是从一个共同的、已经过任务适配的 12 层续训 checkpoint 开始，但没说它怎么来的。
   - 我们的做法：先训练 B0（3 s，全编码器微调），把它作为 B1 的初始化。
   - 依据：正文说全 12 层适配在 test 上 frame MA 为 82.67，和 B0 的数字一致。
2. **学习率调度和 warmup**：没写。我们用常数学习率，必要时再试 cosine。
3. **数据增强**：没写。我们不做增强。
4. **稀有度权重 ρ、NMS 窗口、各种搜索网格**：只在附录摘要里看到（ρ_c = clip(sqrt(555/n_c), 1, 8)；NMS 80 ms；η_c 网格 0.05–0.95，步长 0.025），没有逐字核对。
5. **音频预处理**：没写。我们用 librosa 读成 24 kHz 单声道。

## 步骤

1. 环境：建独立的 conda 环境 `muqlc`（py3.10，torch 2.3，`muq` 0.1.0），不动现有的 `guzheng` 环境。
2. 数据：把 Tech99 标注重采到 25 Hz 网格，切成 3 s 段并保留录音内的顺序，供 K 段拼接使用。
3. 冒烟测试：前向一个 18 s 窗口，检查显存和速度。
4. 依次跑 B0 → B1 → B2（B2 只是换推理方式），再训练 onset 头并做事件解码。
5. 评估：
   - 按论文口径：25 Hz、原始帧、阈值 0.5，事件容差 50 ms；
   - 另外把预测上采样到 75 Hz，用我们现有的评估流程，给出原始口径和 PP 口径两种 frame，便于和 MERTech 系列直接比较。
6. 结果写进 `experiments/RESULTS.md`。

## 资源

- 只有一张 3090（24 GB）。目前 U-Net+NoteHead 正在占用（约 9 GB，利用率约 90%），预计 12-14 晚上结束。
- 冒烟测试结果（12-13，与 U-Net+NoteHead 同时在 GPU 上，bf16 autocast）：
  - MuQ-large 共 333.4M 参数；18 s 输入的输出是 450×1024，确认是 25 Hz。
  - 前向加反向的峰值显存：3 s×8 段为 3.3 GB，18 s×1 为 3.3 GB，18 s×2 为 4.5 GB。
  - 加上 AdamW 的优化器状态（约 2.7 GB），估计总共约 8 GB，可以和正在跑的任务同时放进显存。
- 环境 `muqlc`：torch 2.3.1+cu118、torchvision 0.18.1+cu118、transformers 4.44.2、muq 0.1.0。torchvision 和 transformers 必须固定这两个版本，新版本需要 torch ≥ 2.6，无法和 torch 2.3.1 一起使用。

## 代码（`muqlc/`，环境 `muqlc`）

- **`common.py`**：数据、模型、损失、推理、指标。
  - 每个 3 s 段单独经过冻结的前端（mel 特征 + 卷积降采样）得到 H0，K 段的 H0 拼起来再送进 Conformer（Eq. 11）。
  - 分类头按每 75 帧切片分别作用（Eq. 13）。
- **`train_activity.py`**：训练 B0（K=1）和 B1（K=6，从 B0 best 初始化），按 validation frame MA 选 checkpoint。
- **`train_onset.py`**：在冻结的 B1 编码器上训练 onset 头。
  - 编码器特征按 18 s 窗口、6 s 步长缓存，同时得到 B2 的帧概率。
  - 训练时按 validation event MA 选 checkpoint，用的是默认解码参数。
  - 之后在 validation 上调解码参数，再解码 test。
- **`decode.py`**：Eq. 17–20 的事件解码，以及在 validation 上的调参。
- **`evaluate.py`**：
  - 按论文口径评估 B0/B1/B2 的 frame 指标；
  - 读取 onset 阶段的事件结果；
  - 用我们的 MERTech 评估流程重新打分：把 25 Hz 概率重复成 75 Hz、切成 5 s 片段，输出原始 frame、PP frame 和 extract_notes 事件三种指标。
- **`run_all.sh`**：等 tmux 会话 `lrfix_unetnote` 结束后，依次跑 B0 → B1 → onset → eval。
  - 已完成的阶段会跳过，训练中断后可以续训；
  - 输出在 `runs/guzheng/muqlc_repro/`，进度事件写在 `_events.log`。

## 写代码时新增的假设

6. **25 Hz 帧标签**：沿用 MERTech loader 的取整方式，起点 round(on·25)，终点 round(off·25)。
7. **短尾段**：不足 3 s 的部分在音频上补零，补出来的帧标为无效，并通过 attention mask 屏蔽。
8. **解码参数搜索**：对 (θ, NMS, d+, d−) 做全网格搜索，η_c 按类别单独选。论文附录摘要说的是先选 d+、再选 d− 的顺序搜索，这里没有照做。
9. **onset 头训练中的选择**：每个 epoch 用默认解码参数（θ=0.5、NMS 80 ms、d±=0、η=0.5）算 validation event MA 来选 checkpoint。
10. **NMS 规则**：只要与已保留峰值的间隔 ≤ 窗口就抑制。峰值定义为 r[t] ≥ r[t−1] 且 r[t] > r[t+1]。
11. **onset 头的事件集合**：所有标注事件的 onset，同类 1 ms 内的重复已合并。

冒烟测试（12-13）：用 2 首录音、几步迭代，把 B0 → B1 → onset → 解码调参 → 评估整条流程跑通了。
