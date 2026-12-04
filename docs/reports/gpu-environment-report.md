# GPU 环境验收报告（成员 B / RTX 5070）

> 对应阶段 0–2；所有数值均为本机实测，未做估算。

## 1. 硬件与驱动

| 项 | 实测值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU |
| 显存 | 8,151 MiB（nvidia-smi）/ 7.96 GB（torch `total_memory`） |
| 计算能力 | **sm_120（12, 0）** |
| SM 数量 | 36 |
| 驱动版本 | **582.05**（支持 CUDA 13.0 运行时） |
| 当前占用（测试开始前） | 0 MiB，利用率 0%，无计算进程 |

## 2. 软件环境

| 项 | 实测值 |
|---|---|
| 解释器 | `D:\ANACONDA\envs\mygame\python.exe` |
| Python | 3.13.18 |
| pip | 26.2.2 |
| PyTorch | **2.9.1+cu130** |
| TorchVision | 0.24.1+cu130 |
| NumPy | 2.2.6 |
| CUDA 运行时（torch 编译） | **13.0** |
| cuDNN | 91200 |
| 关键依赖 | opencv 4.12.0.88 / pillow 11.3.0 / pandas 2.3.3 / matplotlib 3.10.9 / scipy 1.18.1 / scikit-learn 1.9.1 / PyYAML 6.0.4 / tqdm 4.67.1 / pytest 9.2.0 |

> 注意：任务书原始指定的 `C:\Users\23868\.conda\envs\mygame` 在本机**不存在**，实际环境为
> `D:\ANACONDA\envs\mygame`（阶段 0 已记录）。后续所有命令均使用后者。

## 3. CUDA 基础运算（实测）

| 步骤 | 结果 |
|---|---|
| 创建 CUDA Tensor | `cuda:0`，float32，`(2048, 2048)` |
| 矩阵乘法 | `(2048, 2048)`，`c[0,0]=61.6903`，109.6 ms（含首次调用开销） |
| 求和 + 反向 | `y=1,044,918.125`，`x.grad ≈ 2x`（`allclose=True`） |
| 梯度有限性 | nan=0，inf=0 |
| NaN/Inf 扫描 | logits / loss / grad 全部有限 |
| `torch.cuda.synchronize()` | 正常返回 |
| 峰值显存（该测试） | allocated 0.098 GB / reserved 0.123 GB |
| 编译架构列表 | `sm_75/80/86/90/100/120`（含 sm_120） |

## 4. 项目模块导入与入口

| 项 | 结果 |
|---|---|
| `import models` | ✅ |
| `import data_pipeline` | ✅ |
| `import training` | ✅ |
| `import scripts.train` | ✅ |
| `python scripts/train.py --help` | ✅ 输出 `--config / --resume / --device` |

## 5. 数据集环境

| 文件 | 大小 | 可读 | 校验 |
|---|---:|---|---|
| `train.rec` | 2,726,043,620 B | ✅ | 头 `0a 23 d7 ce`（magic `0xCED7230A`） |
| `train.idx` | 8,707,814 B | ✅ | 文本索引 |
| `train.lst` | 73,167,925 B | ✅ | 文本清单 |
| `property` | 14 B | ✅ | `10572,112,112` |
| 六个验证集 `.bin` | 12,000–14,000 图 / 6,000–7,000 对 | ✅ | 见数据适配报告 |

数据根目录：`E:\E盘桌面\机器学习\大作业\faces_webface_112x112\faces_webface_112x112`。

## 6. 数据加载能力（阶段 2 实测）

| 配置 | 首批 | 稳态 | 吞吐 |
|---|---:|---:|---:|
| `num_workers=0`，bs=16 | 100.56 ms | 6.40 ms/batch | 2,499 samples/s |
| `num_workers=2`，bs=16 | 1,509 ms（启动 6.34 s） | 1.96 ms/batch | 8,148 samples/s |

- 20 张抽样：全部 `[3,112,112]` float32、无 NaN/Inf、取值范围 `[-1,1]`、标签合法。
- 50 张完整性抽样：112×112 全对、0 空图、0 NaN/Inf。

## 7. 已知问题

| 问题 | 影响 | 状态 |
|---|---|---|
| 任务书指定的 conda 路径不存在 | 仅影响文档一致性 | 使用 `D:\ANACONDA\envs\mygame` |
| 默认 `configs/train.yaml` 的 `dataset_root` 指向不存在的 `data/raw/...` | 直接训练会报 `dataset root not found` | 用临时配置绝对路径绕过；正式训练前需团队确定数据目录约定 |
| Windows 多进程 DataLoader 启动成本高（约 6.3 s） | 影响短任务 | 训练时建议 `persistent_workers=true` |

## 8. 结论

**GPU 环境可用**：驱动、CUDA 运行时、PyTorch、RTX 5070（sm_120）全部正常，CUDA 前向/反向/梯度/同步均实测通过，项目四个模块与训练入口可导入。
