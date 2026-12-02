# 数据集来源与许可记录

> 本文件记录训练/验证数据的**真实来源**，用于课程报告的可追溯性与合规说明。
>
> **当前状态：本机尚未获取 CASIA-WebFace 与 LFW 数据。** 因此下表中的来源、
> 版本、日期、许可与校验值均为**待回填**，不得在报告中写成已核实。

---

## 1. 记录规则

1. 只从有明确来源与授权条件的渠道获取数据，不从来历不明的网盘或脚本自动下载；
2. 不绕过访问限制、不二次分发受限数据；
3. 数据集本体、压缩包、处理后的图片**一律不入 Git**（`.gitignore` 已排除
   `data/raw/`、`data/processed/` 与图片后缀）；
4. 每条数据集记录必须包含：来源、获取日期、版本/发布批次、许可或使用限制、
   压缩包/目录校验值（SHA-256）、预处理流程；
5. 许可条款以**实际获取渠道**的说明为准；本文件不臆测许可内容。

## 2. CASIA-WebFace（训练集）

| 字段 | 值 |
|---|---|
| 数据集名称 | CASIA-WebFace |
| 获取渠道（URL / 课程分发方式） | **待回填** |
| 获取日期 | **待回填** |
| 版本 / 发布批次 | **待回填** |
| 许可 / 使用限制 | **待回填**（以获取渠道条款为准） |
| 压缩包 SHA-256 | **待回填** |
| 身份数 / 图片数（实测） | **待回填**（由 `inventory.json` 给出） |
| 本地路径（不入库） | `data/raw/casia-webface/` |
| 预处理（当前代码） | `RGB → Resize(112×112) → /255 → mean=std=0.5`；**未实现五点对齐** |
| 五点对齐状态 | **未核实**：论文使用 5 点对齐裁剪，本项目代码只做缩放；数据本身是否已对齐，需 B 按实际来源确认并回填依据 |

回填方式：

```bash
python scripts/build_casia_manifest.py \
    --raw data/raw/casia-webface \
    --out-dir data/manifests \
    --val-image-ratio 0.05
```

生成的 `data/manifests/inventory.json` 包含身份数、图片数、每类分布、损坏文件数
与 `class_to_idx` 的 SHA-256，可直接用于本表。

校验压缩包：

```bash
certutil -hashfile casia-webface.tar.gz SHA256   # Windows
sha256sum casia-webface.tar.gz                   # Linux / Git Bash
```

## 3. LFW（验证集）

| 字段 | 值 |
|---|---|
| 数据集名称 | Labeled Faces in the Wild (LFW) |
| 获取渠道 | **待回填**（官方页面：<https://vis-www.cs.umass.edu/lfw/>） |
| 获取日期 | **待回填** |
| 版本 / pairs 文件 | **待回填**（必须记录官方 pairs 版本） |
| 许可 / 使用限制 | **待回填**（以官方说明为准） |
| 压缩包 SHA-256 | **待回填** |
| 本地路径（不入库） | `data/raw/lfw/` |
| 用途 | 仅用于 3.4 的官方 10-fold 验证协议；**不参与训练** |

注意：LFW 的身份只用于验证 pairs，**不得**合并进 CASIA 分类头的 `class_to_idx`。

## 4. 数据不入库声明

以下内容不在 Git 中，也不会随提交上传：

- `data/raw/**`、`data/processed/**`；
- 任何 `.jpg/.jpeg/.png/.bmp` 数据集图片；
- 压缩包、模型权重、训练日志。

仓库只保留 `data/manifests/` 下**不含人脸图像**的小型清单文件。
