# Stage B3：最终正式训练配置报告

| 项 | 值 |
|---|---|
| 日期 | 2026-12-06 |
| 代码 | `main` @ `0474092`（工作区无源码改动） |
| 配置 | `configs/train.formal.yaml`（新增） |
| 状态 | 仅制定与校验，**未启动正式训练** |
| 结论 | 配置已确定并通过静态校验；列出 2 项需要用户确认的决策 |

## 1. 决策输入（全部复用，无新增 GPU 实验）

| 来源 | 提供的信息 |
|---|---|
| B1（2026-12-06） | 真实 CUDA AMP Trainer 正常；峰值显存 324.7/408 MiB（64 张）；梯度范数 78.03；计数恒等式成立 |
| B2（2026-12-06） | 环境/数据完好；490,623 图 / 10,572 类；映射 SHA `9ea13cab…`；候选配置 `dataset_root` 需修正 |
| Stage 3 | LR 0.01/0.05/0.1 短周期筛选，0.05 最优（55.11%），3 seeds 55.45% ± 0.51% |
| Stage 4 | Warmup none / 500 steps / 1 epoch 对照：500 steps 与 none 差距在噪声内；1 epoch warmup 在短周期明显落后 |
| Stage 5 | 3 Epoch 实测吞吐 2,781–2,994 samples/s，峰值 0.463/0.512 GB；Cosine LR 精确；Resume 正常 |
| Stage 6 | 同配置两种子六集平均 80.22% vs 80.63%（差 0.41 pt） |

## 2. 正式参数与依据

| 参数 | 取值 | 依据 |
|---|---|---|
| `dataset_root` | `E:/E盘桌面/机器学习/大作业/faces_webface_112x112/faces_webface_112x112`（绝对路径） | B2 实测存在；修复候选 YAML 的相对路径问题 |
| `dataset_type` | recordio | 既有数据形态（B2） |
| `batch_size` | **64** | Stage 5 实测 0.51 GB reserved、~2,900 samples/s；Stage 6 性能；8 GB 显存余量充足 |
| `num_workers` / `persistent_workers` | **4 / true** | Stage 1 两个完整 Epoch 验证稳定；数据加载占比下降 |
| `epochs` | **10** | 课程规模与历史 GPU profile 一致；总步数 76,650、约 28 分钟，可在一次会话内完成 |
| `optimizer` | SGD | 论文与项目约定 |
| `learning_rate` | **0.05** | Stage 3 短周期筛选最优；0.1 在同期比较中更差 |
| `momentum` / `weight_decay` | 0.9 / 5e-4 | 论文设置，项目冻结 |
| `scheduler` | CosineAnnealingLR | Stage 5 验证 |
| `t_max` | **10**（= epochs） | 必须与总轮数一致，否则 LR 曲线改变 |
| `eta_min` | 0.0 | 项目默认 |
| `warmup` | **steps / 500 / start_factor 0.01** | Stage 4：500 步恰好覆盖此前观察到的早期不稳定窗口（约前 500 批 loss 冲高）；与 none 精度差异在噪声内，保留安全边际 |
| `use_amp` | true | 项目已验证；B1 监控正常 |
| `gradient_clip_norm` | **null（不启用）** | 无证据表明需要；B1 梯度范数稳定有限；启用会改变优化路径 |
| `checkpoint_interval` | 1 | 每轮保存，支持中断恢复 |
| `log_interval` | 200 | 每轮约 38 条日志，便于观察 |
| `seed` | 42 | 与历史实验一致 |
| `head_type / embedding_dim / scale / margin` | arcface / 512 / 64 / 0.5 | 冻结模型方案 |
| `output_dir` | `D:/ArcFace_formal-run` | 输出、Checkpoint、日志、评估结果统一存放；与旧实验目录隔离（2026-12-06 按用户要求调整） |

## 3. 与旧候选配置的差异

| 字段 | `train.candidate.yaml` | `train.formal.yaml` | 理由 |
|---|---|---|---|
| `dataset_root` | 相对 `../data/raw/...`（不存在） | **绝对路径**（已验证） | B2 阻塞项 |
| `epochs` | 3 | **10** | 3 轮仅用于配置验证；正式训练需要更长 Cosine 周期 |
| `t_max` | 3 | **10** | 与 epochs 同步 |
| `output_dir` | 无（候选未固定） | `D:/ArcFace_formal-run` | 独立正式目录（D 盘，约 69.8 GB 可用） |

其余参数（lr、warmup、batch、AMP、workers、优化器）保持不变。

## 4. 规模与资源估算

| 项 | 值 |
|---|---|
| 每轮步数 | 7,665（490,623 / 64，drop_last） |
| 总步数 | **76,650** |
| 总样本 | **4,905,600** |
| Warmup 占比 | 500 / 76,650 = **0.65%** |
| 预计时长 | **约 28 分钟**（按 Stage 5 的 2,914–2,994 samples/s） |
| Checkpoint 体积 | 每份约 135 MB；10 份 periodic + 1 份 last ≈ **1.5 GB** |
| 输出盘 | D: 剩余 **69.83 GB**（足够；目录 `D:\ArcFace_formal-run` 已存在且为空） |

## 5. 配置校验（已执行，只读）

```text
dataset_root      : ...\faces_webface_112x112\faces_webface_112x112
exists            : True
batch_size        : 64 | workers: 4 | persistent: True | drop_last: True
epochs            : 10 | t_max: 10 | eta_min: 0.0
lr/momentum/wd    : 0.05 0.9 0.0005
warmup            : steps 500 start_factor 0.01
amp / clip        : True None
output_dir        : D:\ArcFace_formal-run | exists: True (empty)
dataset           : 490623 images / 10572 classes
steps_per_epoch   : 7665
total_steps       : 76650 | samples: 4905600
warmup fraction   : 0.652 %
eta (2914-3000/s) : 1635-1684 s
```

- `t_max == epochs` ✅
- 输出目录不存在，不会覆盖旧结果 ✅
- 数据路径真实存在 ✅

## 6. 配置审查要点核对

| 审查点 | 结果 |
|---|---|
| Warmup 步数与总步数匹配 | 500 步（0.65%），覆盖早期不稳定窗口，合理 |
| Warmup 推进时机 | 按每个 step attempt 推进（与 `global_step` 同步），**不区分 AMP skip**；skip 比例低时影响可忽略 |
| Cosine T_max 与 Epoch 数 | 一致（10） |
| Resume 后 Warmup/Scheduler 连续性 | Stage 4/5 已验证（含中途 Resume） |
| epochs 变化时重算 Scheduler | 本配置一次性确定；若后续改 epochs，必须同步改 t_max |
| Batch 与显存 | 既有实测 0.51 GB reserved，远低于 8 GB |

> 关于 Warmup 推进：当前实现以 step attempt 计数。若要求"仅成功 optimizer update 才推进"，需要修改 Trainer（本阶段未改，属可选改进）。以本配置预计的 skip 率（早期少量）计算，影响 < 0.1%。

## 7. B1/B2 报告与 Git 状态核对

| 检查 | 结果 |
|---|---|
| `docs/reports/stage-b1-cuda-monitoring-validation-report.md` | ✅ 存在（5,370 B） |
| `docs/reports/stage-b2-training-environment-report.md` | ✅ 存在（5,167 B） |
| 当前 HEAD | `0474092`（与远端一致） |
| 当前 `git status` | `?? stage-b1...md`、`?? stage-b2...md`（本轮新增报告） |

**关于"B2 报告称工作区干净、但当前 git status 有未跟踪文件"**：
- B2 报告记录的是**采集当时**的状态（当时确实干净）；
- 之后按任务要求生成了 B1、B2 两份报告，因此当前多了两个未跟踪文件；
- **没有任何源码/配置被修改**，HEAD 未变；
- 按本轮约束，未执行任何 Git 操作（未 add/commit/push）。

## 8. 风险与需要确认的事项

| # | 事项 | 说明 |
|---|---|---|
| 1 | **LR=0.05 vs 0.1** | 0.05 来自 1,000 步短周期筛选；历史 GPU profile 用过 0.1。正式 10 轮是首次长周期验证，0.05 是保守选择。是否接受？ |
| 2 | **10 Epochs** | 课程规模（~28 分钟）；论文规模为数十轮。是否按 10 轮执行？ |
| 3 | `dataset_root` 绝对路径写入仓库配置 | 含个人路径，提交前需按仓库策略处理（本轮不提交） |
| 4 | Warmup 按 attempt 推进 | 已知行为，影响可忽略；如需严格按成功更新推进，需后续小幅改码 |
| 5 | 未启用梯度裁剪 | 无证据支持；若正式训练出现梯度尖峰可再评估 |

## 9. 结论

正式配置已生成并通过静态校验，可直接用于 B4 Smoke Test 与正式训练；未发现阻塞项。

**B3：配置就绪，等待确认 LR=0.05 与 10 Epochs 后进入 B4。**
