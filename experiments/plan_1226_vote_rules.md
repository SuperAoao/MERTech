# 投票规则对比方案：我们的投票 vs Li et al.（ISMIR 2022）的融合规则（2026-12-26，计算前写定）

目的：论文的投票与 Li et al. 的音符级融合思路相近，要说明两者的差别有多大。只重新读出已保存的 MERT 输出，不训练，不调参。不论结果好坏都报告，**不因为这里的 test 结果更换主方法**。

**规则**（同一个模型、同一组预测 onset，音符 = 一个 onset 到下一个 onset；结果都写到 onset 后的前 4 帧，事件提取完全相同）：

| | argmax（每个音符只取一类） | 阈值 0.5（可多类，也可为空） |
|---|---|---|
| **整段所有帧求平均** | `all_argmax` = Li et al. 的融合规则（求和与求平均的 argmax 相同） | `all_th` |
| **只对活跃帧求平均**（任一类概率 ≥ 0.5 的帧） | `act_argmax`（没有活跃帧时不输出） | `act_th` = 我们的投票 |

另列 `frame`（逐帧读出）。`frame` 和 `act_th` 必须与已发布的结果完全一致，否则不出结果。

- **权重**：最后一个 epoch，不做选择。
- **现在计算**：Tech99 官方 test（5 seed，按录音 10）、HuQin 官方 test（5 seed，按曲目 7）、EG-Solo 5 折（seed 42，按录音 49）。
- **训练完再计算**：GOAT（3 seed，按歌曲 24）、HuQin 5 折（seed 42，按曲目 29）。没跑完之前不看它们的结果。
- **主要比较**：`act_th − all_argmax`，event MI 与 sub-MA（Tech99 MA-T，HuQin / EG-Solo MA7，GOAT MA8），seed 平均，配对 bootstrap 10000 次，双侧。另给所有主要比较的 Holm 校正 p。
- **次要**：四种规则各自 − `frame`；取帧方式的影响（act − all，两种判定下）；判定方式的影响（th − argmax，两种取帧下）；P / R；per-class。

已看过的信息：`all_th` 与 `act_th` 在"选中的 checkpoint"上比过（3～4 个 seed，HuQin MA7 上 `act_th` 高约 6，Tech99 持平）。argmax 从未计算过。官方 test 的其他结果都已看过。

论文写法：称"Li et al. 的融合规则"，不称"Li et al. 的方法"——没有复现他们的模型和训练。
