# CSCI 2952X Image Challenge 最终执行方案 v2

2026-11-21 · Coding 2 → Coding 3 · 分支 `feature/coding2-model-ssl`，实现起点 `36545fe`，官方子模块 `3928bcf`。CPU 交付验收已完成，正式 GPU 训练由 Coding 3 启动。

## 1. 目标与起跑顺序

**主线改为从随机初始化训练小型 Vision Transformer（ViT），用 LeJEPA 学习图像表示。** 团队旧提交的隐藏分 0.6850 是需要超越的成绩。首个作业从新模型开始，直接检验全局注意力能否学到更适合跨域识别的特征。四格比较的历史结果可用于论文背景，本轮 GPU 预算集中给新架构。

官方网页数据和官方仓库一致，榜单 revision 36，`updated_at = 2026-11-21T03:40:19.619Z`（纽约 11 月 20 日 22:40）。本次第三名为 **0.7873**，隐藏分超过它才能越过这次快照的第三名，**0.7900** 可作阶段目标。每次提交前重新读榜。本地 probe 的类别和图像不同，不能以 dev 达到 0.79 预测入围。[实时榜单](https://galilai-group.github.io/stable-challenge-image/) · [官方网页数据](https://galilai-group.github.io/stable-challenge-image/leaderboard.json) · [固定快照](https://github.com/galilai-group/stable-challenge-image/blob/d5bbdba164dca2d43b8c692da1d17a75bbacc3e5/docs/leaderboard.json#L10-L48)

| 名次 | 官方隐藏分 | 提交时间 UTC | submission_id |
|---|---:|---|---|
| 1 | 0.8037 | 11-12 09:03:49 | `31870c8a3ece4e3ae8ebec560f31e2efdb75da28907181f30d3da90d67f06b8a` |
| 2 | 0.7890 | 11-21 02:47:23 | `73e9decc2f473cdf8e66d1a3a2866b2f131ec5031637541d6a01dcbd27edec53` |
| 3 | 0.7873 | 11-19 01:56:50 | `27a293e524417447a5e3ba591a2318e67a15737fc3582d5212e150c5f62a97ed` |

**方法归属。** 逐条检索完整提交 ID、匿名参赛 ID，并核对官方仓库的公开 forks 与作者材料。前三条均只核实到官方名次和成绩，未找到能把其中任一提交对应到训练方法的作者报告。下面两份实现按其自身证据采用。[官方前三记录](https://github.com/galilai-group/stable-challenge-image/blob/d5bbdba164dca2d43b8c692da1d17a75bbacc3e5/docs/leaderboard.json#L10-L48) · [公开 forks](https://github.com/galilai-group/stable-challenge-image/forks)

- **Pascal（DarkPalad1n）** 的上传表记录同一参赛者在 11-16、11-19、11-20 依次提交长训、窄 ResNet、退化增强模型，隐藏分依次为 0.6233、0.6173、0.6397。三个日期和分数逐次匹配官方同一匿名 ID `47332cc77f55ea7c`。据此交叉对应，本次快照为 **第 24 名，0.6397**，提交 `75a688f44a20…`。作者清单存的是 ONNX 文件 SHA-256，其值与官方 submission_id 属于不同标识。[作者上传表](https://github.com/DarkPalad1n/stable-challenge-image/blob/c960d0ae2abc361857a1ab6d4866bf14f4d01548/uploads.json) · [11-17 官方历史](https://github.com/galilai-group/stable-challenge-image/blob/8d91e4ee1867d543f346092b63bb613c127d3913/docs/leaderboard.json) · [11-20 官方历史](https://github.com/galilai-group/stable-challenge-image/blob/94c28c88092e98944cb36987c83b43da027ed475/docs/leaderboard.json) · [本次官方记录](https://github.com/galilai-group/stable-challenge-image/blob/d5bbdba164dca2d43b8c692da1d17a75bbacc3e5/docs/leaderboard.json#L309-L321)
- **ethanslin1** 公开了可审阅的训练代码。其仓库说明、实现和提交历史未给出可与官方榜单核对的上传回执或成绩序列，名次与隐藏分未核实。只借鉴模型和训练目标。[可执行实现](https://github.com/ethanslin1/stable-challenge-image/blob/1bab0cd1ffa922fe8a5fc3d58297bc59e0b55a19/test_lejepa.py#L228-L470) · [仓库提交历史](https://github.com/ethanslin1/stable-challenge-image/commits/1bab0cd1ffa922fe8a5fc3d58297bc59e0b55a19/)

## 2. 规则与已有起点

仅使用官方 **7,500 张 96×96 RGB**，从随机初始化训练。标签仅用于划分与 probe 评测。导出单文件 ONNX，≤20 MiB，动态 batch，输入 `image` float32 [B,3,96,96]，输出 `embedding` float32 [B,1024]。官方在模型外完成 RGB/255 和 ImageNet 归一化，并在 CPU 上对标准化的冻结特征做 ridge probe。每天最多 5 次上传，当前成绩取最近一次成功评估。最终文件逐个通过第 5 节验收。[官方规则](https://github.com/galilai-group/stable-challenge-image/blob/d5bbdba164dca2d43b8c692da1d17a75bbacc3e5/CHALLENGE.md)

Coding 3 确认团队提交来自 `image-ssl-pipeline`，参赛 ID 为 `14a0d1db004396e4`，该快照为第 15 名、0.6850，距第三名 0.1023。原上传文件的具体配置尚未逐项核实。队友观察到近期调参收益趋小，这支持给新架构分配一次试验，但现有记录无法测定旧模型的性能上限。[官方提交记录](https://github.com/galilai-group/stable-challenge-image/blob/d5bbdba164dca2d43b8c692da1d17a75bbacc3e5/docs/leaderboard.json#L192-L204)

当前 Coding 2 分支有数据、增强、ResNet、SimCLR/VICReg 与 ONNX 工具。团队上游另有 ViT、LeJEPA 训练路径和 ViT 测试，已检查的训练表中未见 ViT 成绩。这使我们可以直接检验新的模型假设，同时沿用已跑通的数据和评测接口。本次交付已接入 ViT 和 LeJEPA，并保留 Coding 1 的预设和 split manifest。[上游 ViT](https://github.com/WesleyJunweiSu/visual-representation-learning/blob/ca07d607dd7d69abafbad7b26e2a9c3f149f3930/src/vit.py) · [训练记录](https://github.com/WesleyJunweiSu/visual-representation-learning/blob/ca07d607dd7d69abafbad7b26e2a9c3f149f3930/experiments/runs.csv)

## 3. 最终统一技术规格

### 3.1 训练与评测使用哪批图

固定使用仓库 manifest（seed 2026）。7,500 图中 6,750 张未标注，750 张有标注，只有 29 个观测类，类 8 无标注。各候选在开发阶段都只用 6,750 张未标注图做 SSL，以便评测图像也独立。取得完整数据后在仓库根目录运行 `uv run --no-sync python -m scripts.inspect_data`，核对 parquet 的 SHA-256 与版本库中的 manifest、两侧类 ID 和计数，再使用生成的文件。[固定划分与原始数据哈希](split_manifest.json) · [生成脚本](scripts/inspect_data.py)

| probe | 类数 / 图数 | 星系 / 自然图 / 卫星（类数；图数） | 用途 |
|---|---:|---|---|
| `data/probe_dev.parquet` | 19 / 513 | 7 / 8 / 4；201 / 207 / 105 | 所有调试、选模、seed 比较及退化诊断 |
| `data/probe_locked.parquet` | 10 / 237 | 2 / 2 / 6；47 / 52 / 138 | 全部配置与候选冻结后一次性确认 |

**开发评分已接通。** `train.py` 校验官方训练文件 SHA，从 manifest 直接生成每个 run 的 `holdout.parquet`（513 图/19 类）。初始化、周期、末轮、导出变体和逐类评分共用同一文件。阶段 checkpoint 重新导出时默认使用父运行的同一份 dev parquet。对 dev 子集独立拟合官方 Ridge、标准化并做 LOO；从旧的 29 类预测中筛行无法得到 19 类 probe。历史全标签汇总曾包含今天的封存类，作为局限披露。

主指标 **D** 为 dev 全部 513 图逐图 LOO 正确率。增强实验另报星系、自然图、卫星三个**域内类别宏平均**及相对同 seed 基线的百分点差，每域汇总同一个 19 类 probe 的逐类命中率，附类数和图数。封存时在 237 张图上独立拟合 10 类 probe，按同样方式报告。域名来自人工映射，分域差异解释为观测现象。[官方评测](challenge/evaluate.py) · [逐类工具](src/submit.py) · [域映射](experiments/domains.json)

### 3.2 新架构怎样产生图像表示

每张 96×96 图切成 144 个 8×8 小块，每块表示为 192 维向量，加上二维位置编码。用 **8 层、每层 3 个注意力头**让各块直接交换信息，最后对所有块取平均，得到 192 维图像特征。这样可以同时利用局部纹理和相隔较远的形状、布局信息。8 层是本轮为 20 MiB 和单卡预算选择的设置，上游默认是 12 层。按参数粗算，8 层编码器的 FP32 权重约 14 MiB，导出仍以实际字节为准。训练图像较少，全局注意力是否能提高迁移准确率，需要开发集验证。

### 3.3 从 Pascal 的分域结果选择一个迁移实验

| Pascal 的受控比较 | 观察（均为作者协议） | 对本组的含义 |
|---|---|---|
| SwAV 的 48 px 局部视图，面积 0.05–0.14 改为 0.14–0.40 | 总体约 −0.8 个百分点，Galaxy10 few-shot −3.9，EuroSAT 与 Imagenette few-shot 各约 −1 或更小 | 更大局部裁剪未普遍改善几何信息。我们的 crop35 改的是 96 px 视图，单独验证方向。 |
| 30 epochs 的强颜色扰动 | 总体约 −2.3 点，EuroSAT few-shot −4.8 点；Galaxy10 few-shot 从 0.291 到 0.266，Imagenette 从 0.394 到 0.354 | 保留卫星地物颜色可能有益，现成消融优先 jitter25，并检查另外两域。 |
| 800 epochs，每个训练 crop 以 0.3 概率随机退化，配对 5 seeds | 干净总体 +1.3 点；Galaxy10 域内/few-shot +2.7/+3.4，Imagenette +1.2/+1.1，EuroSAT +0.5/−0.9。七种退化评测平均 +9.3，训练未用的 JPEG +6.7 | 星系最可能获益，卫星 few-shot 有代价。固定强度做一次两臂比较即可。 |

**最值得从 SwAV 移植的是每视图退化概率 0.3。** Pascal 的退化模型与 1,600-epoch 干净模型，上传时本地 clean proxy 为 0.7646 和 0.7656，隐藏榜却为 0.6397 和 0.6233，顺序反转。作者 proxy 包含按域与 few-shot 聚合，与本组 D 的口径不同。在选定的开发基线上仅增加一个随机变换，独立作用于四个训练视图，在 RGB 归一化前等概率选高斯噪声（[0,1] 尺度 σ 0.02–0.10）、模糊（半径 0.5–2 px）或降采样（边长比 0.33–0.75 后恢复）。预先固定 dev 的 JPEG Q20 副本，同图独立运行相同 probe，记其总体分为 **J**，同时报干净三域；JPEG 仅作未训练扰动诊断。当前分支需新增此开关及固定 dev 副本，S 的默认行为保留。[作者实验记录 §4–5](https://github.com/DarkPalad1n/stable-challenge-image/blob/c960d0ae2abc361857a1ab6d4866bf14f4d01548/SWAV-SUMMARY.md) · [作者上传明细](https://github.com/DarkPalad1n/stable-challenge-image/blob/c960d0ae2abc361857a1ab6d4866bf14f4d01548/uploads.json)

### 3.4 训练目标和首轮配方

首轮每张原图生成四个 96×96 的 Standard 增强视图。让同图四个投影靠近其均值，用 SIGReg 约束不同图片的投影分布，减少模型对所有图片输出相同特征的风险。训练头为 3 层 MLP，隐藏宽度 2048、输出 16 维；损失使用团队实现的 0.98 × 一致性损失 + 0.02 × SIGReg。提交时舍弃训练头，将 encoder 的 192 维输出补零至 1024。ethanslin1 的实现提供了多视图与 SIGReg 的独立参考，本轮固定这套目标，把架构变化作为主线。[团队损失实现](https://github.com/WesleyJunweiSu/visual-representation-learning/blob/ca07d607dd7d69abafbad7b26e2a9c3f149f3930/src/losses.py) · [参考实现](https://github.com/ethanslin1/stable-challenge-image/blob/1bab0cd1ffa922fe8a5fc3d58297bc59e0b55a19/test_lejepa.py)

新模型统一随机初始化，seed 17、batch 64、AdamW、lr 0.0005、weight decay 0.05，10 epochs warmup 后 cosine，drop path 0.1。6,750 张未标注图，每 epoch 105 次更新。将总计划预设为 200 epochs，在第 50、100 轮留存独立快照，当场决定是否继续。阶段间保留同一次运行的优化器、步数和学习率日程。固定启动脚本已接入 dev 评分和分阶段保存。

## 4. 实验矩阵与决策

| 作业 | 假设及相对基线的改动 | 评测指标 | GPU 小时估计 | 晋级或停止条件 |
|---|---|---|---|---|
| A 新 ViT 接口与计时 | 8 层 ViT 能满足提交限制并在目标卡训练。先用随机初始化的同一架构建立 dev 参考分 D₀ | ONNX 字节、CPU 动态 batch、D₀、非零梯度、峰值显存、每轮秒数 | 导出 0；短跑 1 轮预热 + 2 轮计时 | 官方检查通过、梯度有限、预算能容纳首段才排 B。若显存不足，先在短跑阶段调整 batch 并重算步数。 |
| B 首轮新训练 | 相对随机模型，ViT + LeJEPA 能在跨类开发集学到有效表示 | 第 50/100 轮 D、三域、特征方差、损失分项 | 首 100 轮约 100t/3600 | 第 100 轮 D 高于 D₀，且比第 50 轮至少多判对 6/513 张、各域回落均不超过 2 个百分点，续跑至 200；坍塌、非有限值立即停。 |
| C 只给有信号的方向追加预算 | B 获益则继续原训练；若干净 D 已高于 D₀ 但增长停滞，且 JPEG 压缩下明显掉分，则试 §3.3 的退化增强 | 继续训练看 100→200 轮的 D 与三域；增强试验同 seed、同 100 轮快照比较干净 D 和 JPEG 分 | 续训约 100t/3600；独立增强短跑校准后约 100t′/3600 | 干净 D 继续改善则保留新快照。增强要求干净 D 持平或提高、JPEG 分提高至少 3 点、各域下降均不超过 2 点。两条路径都缺乏证据时停止追加。 |
| D 冻结并确认 | 选出的新 ViT 在其余类别上也有可用特征 | 冻结前登记权重、增强、读出和 seed；10 类 locked 一次确认，报告总体及三域 | CPU 确认 0；可选全量训练按实测另计 | 合规后以正式隐藏榜成绩判断是否超过 0.6850、是否进入前三。 |

t、t′ 是目标 Oscar 单卡稳态秒数/epoch。团队日志中 4 视图 ResNet-LeJEPA 为 14.7 秒/epoch，可作为成本量级参照，**ViT 尚无本组实测耗时**。例如实测 t=30 秒时，100 轮纯训练为 0.83 GPU 小时，200 轮为 1.67；排程还需计入启动、作业内评测和 20% 余量。上述门槛用于控制支出，本地 D 与隐藏榜分数无法直接换算。

## 5. Coding 2 → Coding 3 交付

Coding 2 交付新 ViT 的模型与 loss 接口、单批梯度和无坍塌检查、随机模型 CPU 导出测试，以及固定配置。Coding 3 从零启动 B，保留分阶段 checkpoint、dev 的逐类结果、配置、commit、用时和文件 SHA。首轮不需要任何旧比赛权重。

最终模型只提交一个 ONNX，大小 ≤20,971,520 字节。用官方 `challenge/test_submission.py` 验证输入输出名、float32、动态 batch 及 CPU 推理；对 B=1/3/4 都输出有限的 [B,1024]。配置冻结后可用全量 7,500 张图按同一配方从零训练，其本地分另标“训练见过图像”。记录最终文件 SHA、上传 ID 和官方分数。论文保留新架构的学习曲线、分域结果，以及实际执行的同预算增强对照。[官方检查器](challenge/test_submission.py)

### Coding 3 启动作业

从交付包根目录在 Oscar 执行。包内附固定版本的官方评测代码和 sample。需要 CUDA 版 PyTorch 与 README 的依赖，启动器可使用本项目的 uv 环境，也支持已有的官方项目环境。自定义环境用 `TRAIN_PYTHON` 指向解释器，`TRAIN_PARQUET` 指向官方完整训练数据。若省略，脚本优先使用本项目数据，并支持账户下已有的 `~/projects/stable-challenge-image` 环境和数据。

```bash
bash scripts/submit_vit.sh 3
```

该命令申请一张 L40S，运行独立的 3-epoch 校准。查看 `runs/vit8_calibration/log.jsonl` 中后两轮的 seconds 和 peak_cuda_bytes，再决定排多少 GPU 时间。正式首段使用 **`bash scripts/submit_vit.sh 100`**。它按 200 轮学习率日程训练，在 100 轮暂停。`runs/vit8_lejepa/epoch-50/` 与 `epoch-100/` 各有 checkpoint.pt 和 metrics.json，后者包含 dev 总分、逐类和分域成绩。达到表 B 的门槛后执行 `bash scripts/submit_vit.sh 200` 续跑。日志目录由启动器创建。

交付验收使用 CPU，随机 ViT 的 ONNX 为 **14,511,553 字节**，SHA-256 为 `935233fd3a433a4b81156b399120e7337d0dd987b94ad5db4dd6d51f438bda34`，官方六项检查通过。该随机权重在真实开发集上的 D₀ 为 **0.337232**（19 类、513 图），训练作业会独立保存其初始得分。四视图单批检查中 encoder 梯度范数为 0.64147，投影标准差为 0.25284，AdamW 一步的最大参数变化为 0.000502。阶段保存与恢复用缩小的 CPU 测例验收，实际 L40S 用时和正式准确率待测。验收样例位于交付压缩包的 `acceptance/`。
