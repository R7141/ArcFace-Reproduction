# ArcFace 复现 — 正式交付包（成员 B）

| 项 | 值 |
|---|---|
| 生成日期 | 2026-12-06 |
| 仓库 | `E:\E盘桌面\机器学习\大作业\ArcFace-Reproduction`，`main` @ `0474092` |
| 训练配置 | `configs/train.formal.yaml`（LR 0.05，10 Epoch，Cosine T_max=10，Warmup 500，AMP） |
| 正式权重 | `checkpoints/last.pt`（epoch 10 / step 76,650 / 4,905,600 样本） |
| 评估协议 | 六验证集，10 折，阈值仅用其余 9 折选择 |
| 报告 | `<repo>/docs/reports/final-reproduction-report.md` |

## 1. 关键结果

| 指标 | 值 |
|---|---|
| Epoch / 步数 / 样本 | 10 / 76,650 / 4,905,600 |
| 训练时长 | 35.40 min（平均 2,309.9 img/s） |
| 最终训练损失 | 8.8379（Epoch 1：26.7584） |
| AMP 更新 / 跳过 | 76,621 / 29（0.0378%） |
| 峰值显存 | 474.3 MiB allocated / 628.0 MiB reserved |
| LFW | 95.02% ± 1.05% |
| AgeDB-30 | 79.13% ± 2.64% |
| CFP-FF | 94.89% ± 1.28% |
| CFP-FP | 86.53% ± 1.71% |
| CALFW | 78.37% ± 1.37% |
| CPLFW | 76.78% ± 2.04% |
| 六集平均 | 85.12%（3 Epoch 基线 80.22%，+4.90） |

## 2. 目录结构

```text
D:\ArcFace_formal-run\
├─ README.md                       本文件
├─ MANIFEST.sha256                 全部交付文件的 SHA-256 清单
├─ environment.json                环境与数据集信息
├─ config_snapshot.json            正式训练生效配置
├─ train_log.csv                   逐 Epoch 训练日志（10 行）
├─ runtime_metrics.json            Monitor 指标（10 轮）
├─ train_console.log               完整控制台日志
├─ checkpoints\
│  ├─ checkpoint_epoch_0001.pt … _0010.pt   每轮周期检查点
│  └─ last.pt                      最终检查点（权威权重）
├─ weights\
│  └─ arcface_resnet18_112px_epoch10_step76650.pt   last.pt 的同哈希副本
├─ figures\
│  ├─ training_curves.png / .pdf   损失、学习率、吞吐
│  ├─ monitor_metrics.png / .pdf   梯度、AMP、显存
│  ├─ six_set_comparison.png / .pdf 六集 3 vs 10 Epoch 对比
│  └─ fold_accuracy.png / .pdf     每集 10 折分布
└─ evaluation\
   ├─ lfw.json / agedb_30.json / cfp_ff.json / cfp_fp.json /
   │  calfw.json / cplfw.json      每集独立评估结果（含逐折阈值）
   ├─ lfw.log … cplfw.log          每集运行日志
   ├─ summary.json                 六集汇总与重算校验
   ├─ audit_no_leakage.json        独立复算与无泄漏审计
   └─ run_status.txt               六次运行退出码与耗时
```

## 3. 关键文件说明

| 文件 | 说明 |
|---|---|
| `checkpoints/last.pt` | 权威权重，SHA-256 `1fa3aa18754f009c6be042839225b010ff4161d10ecb8d26803f9884e1b8166d`；含模型、优化器、调度器、GradScaler、RNG、warmup、monitor、class_to_idx 与映射哈希 |
| `weights/…step76650.pt` | 与 `last.pt` 字节相同的副本，便于按语义命名分发；校验时两者 SHA-256 必须一致 |
| `config_snapshot.json` | 训练时实际解析的配置（含 dataset_root、output_dir、AMP、T_max） |
| `runtime_metrics.json` | 每轮累计 updates/skips/attempts、梯度范数、峰值显存、AMP scale（单位：L2 unscaled / MiB） |
| `evaluation/*.json` | 每集 600/700 对 × 10 折，含每折阈值、训练/测试准确率、分数分布 |
| `evaluation/summary.json` | 六集均值/标准差、逐折数据、一致性检查标记 |
| `evaluation/audit_no_leakage.json` | 独立重算（阈值/准确率差值为 0）、折覆盖/不重叠检查、泄漏上界对照 |

## 4. 复现命令

```powershell
# 训练（约 35 分钟，RTX 5070 Laptop）
python scripts/train.py --config configs/train.formal.yaml --device cuda

# 六集评估（逐集独立输出）
python scripts/evaluate_verification.py `
  --checkpoint D:\ArcFace_formal-run\checkpoints\last.pt `
  --bins-dir <dataset_root> --device cuda --batch-size 256 --folds 10 `
  --only lfw.bin --json D:\ArcFace_formal-run\evaluation\lfw.json
```

`<dataset_root>` 为包含 `train.rec / train.idx / train.lst / *.bin` 的目录；本机为
`E:\E盘桌面\机器学习\大作业\faces_webface_112x112\faces_webface_112x112`。

## 5. 完整性校验

`MANIFEST.sha256` 每行格式：`<sha256>  <size>  <relative-path>`（不含本清单自身）。

```powershell
# 逐文件核对
Get-Content D:\ArcFace_formal-run\MANIFEST.sha256 | ForEach-Object {
  $h,$s,$p = $_ -split '  ',3
  $f = Join-Path 'D:\ArcFace_formal-run' $p
  if ((Get-FileHash $f -Algorithm SHA256).Hash.ToLower() -ne $h) { "MISMATCH $p" }
}
```

## 6. 注意事项

- 配置中的 `dataset_root` 与 `output_dir` 为机器本地绝对路径，迁移到其他机器时需修改。
- `weights/` 中的副本仅用于命名分发，权威权重始终是 `checkpoints/last.pt`。
- 评估阈值为数据集内 9 折选择，跨域部署需重新校准。
- 训练数据（CASIA-WebFace RecordIO、六验证集 `.bin`）不在本交付包内，需按 `docs/dataset-sources.md` 准备。
- 本包未执行任何 Git 操作；仓库中的报告与配置仍为未跟踪文件。
