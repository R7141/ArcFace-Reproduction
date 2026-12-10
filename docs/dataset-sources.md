# 数据集来源与许可记录

> 本文件记录训练/验证数据的**真实来源**，用于课程报告的可追溯性与合规说明。
>
> **当前状态**：项目实际使用的 `faces_webface_112x112` 已位于本机（见 §2）；
> 但**下载渠道、获取日期与许可条款仍待确认**。目录版 CASIA-WebFace 未单独获取
> （§3 保留为备用管线说明）。

---

## 1. 记录规则

1. 只从有明确来源与授权条件的渠道获取数据，不从来历不明的网盘或脚本自动下载；
2. 不绕过访问限制、不二次分发受限数据；
3. 数据集本体、压缩包、处理后的图片**一律不入 Git**（`.gitignore` 已排除
   `data/raw/`、`data/processed/` 与图片后缀）；
4. 每条数据集记录必须包含：来源、获取日期、版本/发布批次、许可或使用限制、
   压缩包/目录校验值（SHA-256）、预处理流程；
5. 许可条款以**实际获取渠道**的说明为准；本文件不臆测许可内容。

---

## 2. 当前使用：`faces_webface_112x112`

> 本地副本由成员 B 提供；A 机没有下载记录，因此渠道、日期与许可**不作推断**。

| 字段 | 值 |
|---|---|
| 数据集名称 | InsightFace `faces_webface_112x112` |
| 本地路径（不入库） | `<USER_HOME>\Desktop\机器学习\faces_webface_112x112` |
| 获取渠道 | **待确认**（成员 B 提供的本地副本） |
| 获取日期 | **待确认** |
| 版本 / 发布批次 | **待确认**；`property` 内容为 `10572,112,112`；文件 mtime 为 2017-12-14（train 与多数 bin）和 2018-05-22（calfw/cplfw），仅作参考，不是权威版本号 |
| 许可 / 使用限制 | **待确认**（以实际获取渠道条款为准） |
| 身份数 / 可用图像数 | 10,572 / 490,623（501,196 条记录含 10,573 条占位；`train.lst` 494,149 行含 3,526 行 3 列） |
| 预处理 | 112×112 已对齐（成员 B 声明；A 机未独立验证对齐质量）；RGB；`/255`；mean=std=0.5 |

文件 SHA-256（成员 A 实测，2026-12-03）：

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| `train.rec` | 2,726,043,620 | `55006b18e9ed4b28e11ecbe23dc8bdf6b463b47cf07abf22d2f2e291742e143d` |
| `train.idx` | 8,707,814 | `ff504de074012d93ee0a08f660dba209aacf5f8c379b7c097f85917dc2e524f9` |
| `train.lst` | 73,167,925 | `1993f07950ab1118d7f0b1ce80445659edcff28d2be4875fa4e5bf38a85bcb6a` |
| `property` | 14 | `835cd9603d65bf38aa2631ab50a212df3049908a1918aa56d028b55a06b3bd7a` |
| `lfw.bin` | 64,738,112 | `9b711dca71a47fc9f295a28514abe8cc4e457632a8d634264691398c99569593` |
| `agedb_30.bin` | 76,525,089 | `1af672c0ea829b95951b12628687956fe54263614b60b0ec5af9cdfdc4480b30` |
| `cfp_ff.bin` | 87,456,541 | `18de15b0e7782fcef938a1ea70e430288d08b9e475138057f62694b33656a7c3` |
| `cfp_fp.bin` | 76,267,779 | `76306c783c2ef59c8569ebdcdd2f529f450bcc3fad57c94a5fc2b91df0f10370` |
| `calfw.bin` | 74,157,257 | `f643466e875865670a91d6d836dcd0af7ac41730f279ba13de1ed5ae6546c4db` |
| `cplfw.bin` | 62,610,952 | `2d18b80537ef3dce1ba163d8829c5994d1408d4c2a84eee499bba5563d8da2fc` |

`train.rec / .idx / .lst` 的哈希与成员 B 报告一致，确认为同一份数据；六个 `.bin`
没有外部参考哈希，未做版本比对。

---

## 3. CASIA-WebFace 目录版（当前未使用）

> 项目当前使用 §2 的 `faces_webface_112x112`；以下目录版管线保留但未用于本分支。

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

## 4. LFW（随 `faces_webface_112x112` 提供）

| 字段 | 值 |
|---|---|
| 数据集名称 | Labeled Faces in the Wild (LFW) |
| 获取渠道 | **待确认**（随数据集包提供；官方页面：<https://vis-www.cs.umass.edu/lfw/>） |
| 获取日期 | **待确认** |
| 版本 / pairs 文件 | **待确认**；包内 `lfw.bin` 实测 12,000 图 / 6,000 对 |
| 许可 / 使用限制 | **待确认**（以官方/渠道说明为准） |
| 压缩包 SHA-256 | 不适用；`lfw.bin` 文件哈希见 §2 |
| 本地路径（不入库） | `<USER_HOME>\Desktop\机器学习\faces_webface_112x112\lfw.bin` |
| 用途 | 计划用于 3.4 的官方 10-fold 验证协议；**本分支尚未实现**，**不参与训练** |

注意：LFW 的身份只用于验证 pairs，**不得**合并进 CASIA 分类头的 `class_to_idx`。

## 5. 数据不入库声明

以下内容不在 Git 中，也不会随提交上传：

- `data/raw/**`、`data/processed/**`；
- 任何 `.jpg/.jpeg/.png/.bmp` 数据集图片；
- 压缩包、模型权重、训练日志。

仓库只保留 `data/manifests/` 下**不含人脸图像**的小型清单文件。
