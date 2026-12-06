# Stage B2：正式训练环境与数据预检报告

| 项 | 值 |
|---|---|
| 日期 | 2026-12-06 |
| 仓库 | `E:\E盘桌面\机器学习\大作业\ArcFace-Reproduction` |
| 分支 / HEAD | `main` / **`0474092`**（与远端一致） |
| 工作区 | **干净**（无未提交/未跟踪文件） |
| 结论 | **通过（1 项配置阻塞需在 B3 处理）** |

## 1. 仓库与工作区

```text
git branch --show-current : main
git rev-parse HEAD         : 0474092ed8a83803f00d94b553dd23f3972f498b
git log -1 --oneline       : feat(training): 完成监控、配置快照与 Warmup/Resume 校验
git status --short         : （空）
```

功能核对：

| 项 | 结果 |
|---|---|
| AMP 分类头 FP32 修复 | ✅ `models/face_recognition.py`：`autocast(enabled=False)` + `features.float()` |
| Warmup 实现 | ✅ `training/optim.py`（`WarmupController` / `build_warmup`）+ 配置字段 |
| Scheduler | ✅ `CosineAnnealingLR`（`t_max` / `eta_min`） |
| Checkpoint / Resume | ✅ `training/checkpoint.py`（含 `warmup_state`、`monitor_state`） |
| A2 Monitor 接入 Trainer | ✅ `training/trainer.py:172/196-249/284/419-437` |
| 训练入口兼容 | ✅ `scripts/train.py --config/--resume/--device` 与配置字段一致 |

> 版本对应：`docs/experiments/*` 与 `docs/reports/*` 记录于 `362806a`–`b01a0ea`；当前 HEAD `0474092` 只新增 A2 监控与配置快照，未改动模型/数据/评估路径。本次已定向验证监控相关测试（70 passed / 1 skipped）。

## 2. 环境快照（本次实测）

| 项 | 值 |
|---|---|
| 解释器 | `D:\ANACONDA\envs\mygame\python.exe` |
| Python | **3.13.18** |
| PyTorch | **2.9.1+cu130** |
| TorchVision | **0.24.1+cu130** |
| CUDA runtime（torch） | **13.0** |
| cuDNN | **91200** |
| 驱动 | **582.05** |
| GPU | NVIDIA RTX 5070 Laptop，7.96 GB，sm_120 |
| `torch.cuda.is_available()` | **True** |
| AMP（fp16 autocast + GradScaler） | 可用（B1 已实测） |
| 测试时 GPU 占用 | 0 MiB / 0%，无其他计算进程 |

## 3. 数据核对（只读）

### 3.1 训练文件

| 文件 | 存在 | 字节 |
|---|---|---|
| `train.rec` | ✅ | 2,726,043,620 |
| `train.idx` | ✅ | 8,707,814 |
| `train.lst` | ✅ | 73,167,925 |
| `property` | ✅ | 14 |

### 3.2 六个验证集

| 文件 | 图片 | 配对 | 可读 |
|---|---:|---:|---|
| `lfw.bin` | 12,000 | 6,000 | ✅ |
| `agedb_30.bin` | 12,000 | 6,000 | ✅ |
| `cfp_ff.bin` | 14,000 | 7,000 | ✅ |
| `cfp_fp.bin` | 14,000 | 7,000 | ✅ |
| `calfw.bin` | 12,000 | 6,000 | ✅ |
| `cplfw.bin` | 12,000 | 6,000 | ✅ |

### 3.3 数据集与映射

| 项 | 值 |
|---|---|
| dataset_type | recordio |
| num_samples | **490,623** |
| num_classes | **10,572** |
| mapping_sha256 | `9ea13cab9e6935de773d6e74ce83d9a87fec7bb820e7d1aed801644e2657a9f5` |
| 与历史记录一致 | ✅ 完全一致 |

> `data/manifests/class_to_idx.json` 不存在；映射由 `train.lst` 的身份排序构建，哈希已与 checkpoints 中的记录一致（历史 3-epoch 模型同为该哈希），因此不构成阻塞。

### 3.4 少量 Batch 抽检

| Batch | 形状 | dtype | 标签 dtype | 标签范围 | 合法 |
|---|---|---|---|---|---|
| 1 | `[8,3,112,112]` | float32 | int64 | 0 | ✅ |
| 2 | `[8,3,112,112]` | float32 | int64 | 0–1 | ✅ |
| 3 | `[8,3,112,112]` | float32 | int64 | 1 | ✅ |

## 4. 配置解析

当前候选配置 `configs/train.candidate.yaml`：

| 字段 | 值 |
|---|---|
| batch_size / num_workers | 64 / 4（persistent） |
| use_amp | true |
| scheduler / t_max | cosine / 3 |
| warmup | steps / 500 |
| epochs | 3 |
| `dataset_root` | `../data/raw/faces_webface_112x112` |

**解析结果**：`<repo>\data\raw\faces_webface_112x112` —— **不存在**。

> 这是**当前唯一阻塞项**：候选 YAML 使用仓库内相对路径模板，而实际数据在仓库外。B3 需确定正式运行配置（复制候选 YAML 到仓库外并把 `dataset_root` 改为绝对路径，或将数据放到该相对位置）。不得修改数据本身。

## 5. 磁盘与输出路径

| 项 | 值 |
|---|---|
| C: 可用 | **54.1 GB** |
| D: 可用 | **69.8 GB** |
| `outputs/` | 不存在（可安全创建） |
| `outputs/arcface-formal-run/` | 不存在（未被占用） |
| 旧实验目录 | `%TEMP%\opencode\taskbook2\`、`%TEMP%\opencode\taskbook3\`，与正式输出互不影响 |

## 6. 发现的问题

| # | 问题 | 级别 | 处理建议 |
|---|---|---|---|
| 1 | 候选 YAML 的 `dataset_root` 解析不存在 | **阻塞正式启动** | B3 生成运行配置时改为实际绝对路径（仓库外），或建立 `data/raw` 映射 |
| 2 | `data/manifests/class_to_idx.json` 不存在 | 提示 | 不影响训练：映射从 `train.lst` 构建，哈希与 checkpoint 一致 |
| 3 | `outputs/` 尚未创建 | 提示 | B4 启动前创建 `outputs/arcface-formal-run/` |
| 4 | 1 项测试跳过 | 提示 | 是"仅无 CUDA 时才有意义"的 CPU 回退用例，属预期 |

## 7. 结论

除 `dataset_root` 配置需在 B3 落实外，仓库、代码、环境、数据、映射、Batch 读取与磁盘均满足正式训练前置条件。

**B2：通过（带 1 项已知配置阻塞，B3 处理）。**
