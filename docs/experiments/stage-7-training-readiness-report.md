# Stage 7：正式训练就绪检查报告

> 任务书 Stage 7。只做就绪核查与命令草案；**未启动任何正式长时间训练**。

## 1. 代码版本与工作区

| 项 | 值 |
|---|---|
| 分支 | `main` |
| 最近提交 | `362806a`（docs: 新增成员 B GPU 验收报告） |
| 已合入的 AMP 修复 | ✅ `models/face_recognition.py`（`autocast(enabled=False)` + `features.float()`） |
| 未提交修改 | `training/checkpoint.py`、`training/config.py`、`training/optim.py`、`training/trainer.py` |
| 新增未提交文件 | `configs/train.candidate.yaml`、`docs/experiments/`、`evaluation/`、`scripts/evaluate_verification.py`、`tests/test_evaluation.py`、`tests/test_training_warmup.py` |
| 测试状态 | 全量 **378 passed / 1 skipped**（新增 15 评估 + 12 warmup 测试） |

> ⚠️ **Warmup 功能目前只在成员 B 本地工作区**，尚未提交。正式训练若使用 `warmup` 字段，必须先由成员 A 评审并合入这些改动；否则 main 上的配置校验会报未知字段。

## 2. 最终配置

| 项 | 值 |
|---|---|
| 文件 | `configs/train.candidate.yaml` |
| SHA-256 | `6d1027f56f0271b23a83de320ec26ad8878c65c222d4e3179a2835f1d58d629a` |
| 数据路径 | `../data/raw/faces_webface_112x112`（**相对路径，不含个人绝对路径**） |

> 该相对路径解析为 `<repo>/data/raw/faces_webface_112x112`，本机尚不存在。正式训练前需二选一：
> 1. 将数据放到该位置（目录联接/复制）；或
> 2. 复制候选 YAML 到仓库外，把 `dataset_root` 改为实际绝对路径后使用（本轮所有实验均用此法）。

## 3. 环境

| 项 | 值 |
|---|---|
| 解释器 | `D:\ANACONDA\envs\mygame\python.exe` |
| Python / pip | 3.13.18 / 26.2.2 |
| PyTorch / TorchVision | 2.9.1+cu130 / 0.24.1+cu130 |
| CUDA 运行时 / cuDNN | 13.0 / 91200 |
| GPU | RTX 5070 Laptop，8151 MiB，sm_120，driver 582.05 |
| 当前 GPU 状态 | 54°C，0 MiB 占用，0% 利用率，无其他计算进程 |

## 4. 数据与映射

| 文件 | 字节 | SHA-256 |
|---|---:|---|
| `train.rec` | 2,726,043,620 | `55006b18…e143d` |
| `train.idx` | 8,707,814 | `ff504de0…4f9` |
| `train.lst` | 73,167,925 | `1993f079…b6a` |
| 图片 / 类别 | 490,623 / 10,572 | — |
| `class_to_idx` SHA-256 | `9ea13cab9e6935de773d6e74ce83d9a87fec7bb820e7d1aed801644e2657a9f5` | 由 `train.lst` 的排序身份生成，checkpoint 内已固化 |

> `data/manifests/class_to_idx.json` 本机不存在（RecordIO 路径直接从 `.lst` 构建映射）；映射哈希在 checkpoint 中可追溯。

## 5. 模型与训练超参

| 项 | 值 |
|---|---|
| Backbone | ResNet18 + GAP + BN1d + Dropout(0.4) + Linear(512) + BN1d |
| Embedding / 类别 | 512 / 10,572 |
| ArcFace | scale=64，margin=0.5（冻结） |
| Optimizer | SGD，lr=0.05，momentum=0.9，wd=5e-4 |
| Scheduler | CosineAnnealingLR，T_max=3（**必须等于 epochs**），eta_min=0 |
| Warmup | 500 steps，start_factor=0.01 |
| AMP | 开启（GradScaler） |
| Batch / workers | 64 / 4（persistent_workers） |
| 建议 Epoch | ≥3（本阶段验证值）；正式轮数由 A 决定，并同步修改 `t_max` |

## 6. Checkpoint 与日志

| 项 | 值 |
|---|---|
| 保存频率 | 每 Epoch（`checkpoint_interval: 1`） |
| 文件 | `last.pt` + `checkpoint_epoch_XXXX.pt` |
| 单文件大小 | 约 135 MB（模型 67 MB + 优化器动量 67 MB） |
| 保留策略 | **无自动清理**，需人工按需删除或归档 |
| CSV | `<output_dir>/train_log.csv`（6 列，原格式不变） |
| 评估结果 | 独立 JSON（`scripts/evaluate_verification.py --json`） |
| 实验产物 | `%TEMP%\opencode\taskbook2\`（不入 Git） |

## 7. 命令草案（已按真实 CLI 核实）

### 7.1 评估

```powershell
python scripts/evaluate_verification.py `
  --checkpoint <run>\checkpoints\last.pt `
  --bins-dir <faces_webface_112x112> `
  --device cuda --batch-size 256 `
  --json <run>\eval.json
```

### 7.2 正式训练（草案，未执行）

```powershell
# 1) 准备运行配置（仓库外，替换 dataset_root 为绝对路径）
copy configs\train.candidate.yaml <work>\train.run.yaml
# 2) 启动
python scripts/train.py --config <work>\train.run.yaml --device cuda
```

- CLI 参数经 `--help` 与多次实测确认：仅有 `--config / --resume / --device`。
- 输出目录由 YAML 的 `training.output_dir` 决定。

### 7.3 Resume

```powershell
python scripts/train.py --config <work>\train.run.yaml `
  --resume <run>\checkpoints\last.pt --device cuda
```

- 恢复要求：`class_to_idx`、模型结构、优化器/Scheduler/Warmup/AMP 配置、数据映射哈希一致；`epochs` 只能增大。
- 恢复后从 `checkpoint_epoch + 1` 继续；CSV 自动对账（删除未来行、补齐缺失行、冲突报错）。
- **DataLoader generator 不随 checkpoint 保存**，恢复后 shuffle 顺序不保证逐条一致。

## 8. 磁盘与权限

| 项 | 值 |
|---|---|
| C: 可用 | 54.3 GB |
| D: 可用 | 69.8 GB |
| 环境目录 | `D:\ANACONDA\envs\mygame`（当前用户可写） |
| 数据集 | E:（只读使用） |

## 9. 异常中断处理

1. Ctrl+C / 崩溃后，最后一个**已完成 Epoch** 的 `last.pt` 仍有效；
2. 用 `--resume` 继续；若 CSV 与 checkpoint 不一致，`reconcile` 会删除多余行或补齐缺失行，冲突则报错而不静默覆盖；
3. 若报 OOM：降低 `batch_size`（64 的峰值仅 0.5 GB，正常不会 OOM）或关闭其他 GPU 进程；
4. 若 AMP 出现持续溢出：检查 `grad_scaler_state.scale`，必要时提高 `warmup_steps` 或降低 LR（需 A 决策）。

## 10. 风险与未决事项

| # | 风险 | 影响 | 建议 |
|---|---|---|---|
| 1 | Warmup 代码未提交 | main 上使用候选配置会因未知字段失败 | A 评审并合入 4 个 training 文件与测试 |
| 2 | 候选配置的 `dataset_root` 指向不存在的 `data/raw` | 直接运行会报 `dataset root not found` | 统一数据目录约定，或每次使用绝对路径副本 |
| 3 | Stage 3 的 LR 筛选仅 1,000 steps | 0.05 的最优性属探索性 | 正式训练前若资源允许可复核，但任务书不要求 |
| 4 | Stage 4 的 1-Epoch 对照噪声约 1.8 pt | warmup 的收益未被强证据支持 | 已选 steps500 作为稳定性优先项，`none` 为备选 |
| 5 | `T_max` 必须等于 `epochs` | 不一致会改变 LR 曲线，Resume 会被拒绝 | 修改 epochs 时同步修改 t_max |
| 6 | DataLoader generator 未保存 | Resume 后样本顺序不同 | 已在报告中说明；若需严格复现，需扩展 checkpoint |
| 7 | 未做正式长时间训练 | 收敛性能未知 | 交由 A 授权后执行 |

## 11. 就绪结论

- 代码、配置、数据、环境、评估与恢复流程均已核实；
- 唯一阻塞项是 **Warmup 代码尚未合入**（需要 A 评审）；
- 在合并并通过评审后，可按 §7.2 的命令启动正式训练。

**Stage 7 完成，停止，等待成员 A 整体审查。**
