# Stage 1：GPU Profile 补充验证报告

> 任务书《成员 B 训练前实验验证与准备任务书》Stage 1。
> 本阶段只补充此前未验证的项：`num_workers=4 + persistent_workers`、`bs=64 / AMP / CosineAnnealingLR` 的完整 Epoch、以及独立目录的 Epoch 1→2 Resume。旧的 bs16/32/64/128 性能矩阵未重跑。

## 1. 本次环境与数据标识（2026-12-05 实测）

| 项 | 值 |
|---|---|
| 解释器 | `D:\ANACONDA\envs\mygame\python.exe` |
| Python / torch | 3.13.18 / 2.9.1+cu130 |
| GPU | RTX 5070 Laptop GPU，8151 MiB，sm_120 |
| 驱动 / CUDA | 582.05 / 13.0 |
| 数据根 | `E:\E盘桌面\机器学习\大作业\faces_webface_112x112\faces_webface_112x112` |

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| `train.rec` | 2,726,043,620 | `55006b18e9ed4b28e11ecbe23dc8bdf6b463b47cf07abf22d2f2e291742e143d` |
| `train.idx` | 8,707,814 | `ff504de074012d93ee0a08f660dba209aacf5f8c379b7c097f85917dc2e524f9` |
| `train.lst` | 73,167,925 | `1993f07950ab1118d7f0b1ce80445659edcff28d2be4875fa4e5bf38a85bcb6a` |

## 2. 配置

| 字段 | 值 |
|---|---|
| head / classes | arcface / 10,572 |
| batch_size | **64** |
| num_workers | **4** |
| persistent_workers | **true** |
| AMP | **true** |
| optimizer | SGD（lr=0.1, momentum=0.9, wd=5e-4） |
| scheduler | **CosineAnnealingLR**（T_max=2, eta_min=0） |
| epochs | 1（profile）/ 2（resume 对照） |
| 输出 | `%TEMP%\opencode\taskbook2\stage1\{epoch1,resume}` |

> 命令（官方入口）：
> ```powershell
> python scripts/train.py --config <stage1_epoch1.yaml> --device cuda
> python scripts/train.py --config <stage1_resume.yaml> --resume <epoch1>\checkpoints\last.pt --device cuda
> ```

## 3. DataLoader 多进程稳定性

- `num_workers=4` + `persistent_workers=true` 在 Windows spawn 下完整跑完 **2 × 7,665 个 Batch**，无 worker 崩溃、无死锁、无超时。
- `pin_memory` 由工厂按 CUDA 可用性解析为 `true`。
- 每个 worker 独立打开 `.rec` 句柄（`RecordIOReader.__getstate__` 丢弃句柄），无共享冲突。

## 4. Epoch 1（真实数据完整 Epoch）

| 指标 | 实测 |
|---|---|
| Batch 数 | **7,665** |
| 样本数 | **490,560**（drop_last=True） |
| Epoch 时长 | **178.64 s** |
| 平均 step 时间 | **21.45 ms**（median 21.26，p95 23.27） |
| 吞吐 | **2,746 samples/s** |
| Loss（首/末） | 43.37 → **22.96**（平均 30.31） |
| Loss 非有限 | **0** |
| Peak VRAM allocated / reserved | **0.463 / 0.512 GB** |
| GradScaler | 65536 → 32768 |
| autocast | 7,665 次，`float16` |
| 分类头输入 / logits | `float32` / `float32` |

## 5. Epoch 2（独立输出目录 Resume）

| 指标 | 实测 |
|---|---|
| 恢复起点 | `epoch=1 step=7665` → `next epoch=2` |
| Batch 数 / 样本数 | 7,665 / 490,560 |
| Epoch 时长 | **177.22 s** |
| 平均 step 时间 | 21.33 ms（median 20.98，p95 24.21） |
| 吞吐 | 2,767 samples/s |
| Loss（首/末） | 20.11 → **9.16**（平均 9.99） |
| 实际 LR | **0.05**（Cosine 第 2/2 段，符合 T_max=2） |
| Peak VRAM | 0.462 / 0.549 GB |
| Loss 非有限 | 0 |

## 6. 状态与日志一致性

| 检查项 | Epoch 1 | Epoch 2 | 一致性 |
|---|---|---|---|
| epoch | 1 | 2 | ✅ |
| global_step | 7,665 | **15,330** | ✅ +7,665 |
| samples_seen | 490,560 | **981,120** | ✅ +490,560 |
| scheduler `last_epoch` | 1 | **2** | ✅ |
| GradScaler scale | 32,768 | **262,144** | ✅ 继续增长 |
| optimizer state | 67 项 | 67 项 | ✅ |
| CSV 行 | `1,7665,30.314,0.1,490560,178.64` | `2,15330,9.994,0.05,981120,177.22` | ✅ 与 checkpoint `epoch_stats` 逐字段一致 |

CSV 采用 `reconcile` 对账：resume 输出目录的 CSV 自动补出 epoch 1 行（数值与 epoch1 目录完全一致），再追加 epoch 2；无重复、无遗漏。

- Epoch 1 的 checkpoint 未被覆盖（仍是 `epoch=1 step=7665`）。
- 优化器状态加载后位于 `cuda:0`（与参数同设备）。

## 7. 差异与限制

| 项 | 说明 |
|---|---|
| Global step 计数 | 每 epoch 7,665 步（490,623 / 64 = 7,665.98，drop_last 丢弃 63 张） |
| Cosine 语义 | `scheduler.step()` 在 epoch 末调用，故 epoch 内 LR 恒定（0.1 / 0.05） |
| DataLoader generator | checkpoint 保存 Python/NumPy/Torch/CUDA RNG，但**不保存 DataLoader 的 generator 状态**；resume 后 epoch 2 的 shuffle 顺序不保证与未中断训练完全一致（任务书允许，需说明） |
| Step time | 由 loss 调用时间戳推算，含数据加载（`num_workers=4` 下已与计算重叠） |

## 8. 结论

`nw=4 + persistent_workers + bs=64 + AMP + Cosine` 的完整 Epoch 与 Epoch 1→2 Resume 均通过；吞吐约 **2,750 samples/s**，峰值显存 **≤0.55 GB**，CSV/step/samples/RNG 一致。

**未发现阻断问题。**
