# ArcFace-Reproduction

ArcFace 论文复现课程项目：ResNet18 + ArcFace 训练复现、六验证集评估，以及在本机 CPU 上运行的
人脸检测、五点对齐、512 维特征提取、SQLite 特征库、1:1 验证、1:N 搜索和 Web 演示系统。

> 本仓库是课程项目复现结果，不是生产级人脸识别服务。模型仍存在误判，演示结果不能替代
> 大规模实际场景验证。

## 1. 正式结果摘要

| 项目 | 结果 |
|---|---|
| 主干 / 损失 | ResNet18（从零训练）+ ArcFace（s=64, m=0.5） |
| 训练数据 | CASIA-WebFace，490,623 图 / 10,572 类 |
| 训练规模 | 10 Epoch / 76,650 步 / 4,905,600 样本 |
| 正式 Checkpoint | `last.pt`，epoch 10，512 维，SHA-256 `1fa3aa18…b8166d` |
| LFW | 95.02% |
| AgeDB-30 | 79.13% |
| CFP-FF | 94.89% |
| CFP-FP | 86.53% |
| CALFW | 78.37% |
| CPLFW | 76.78% |
| 六集平均 | 85.12% |

正式训练与评估详情见：

- `docs/reports/final-reproduction-report.md`
- `docs/reports/stage-b4-formal-training-report.md`
- `docs/reports/stage-b5-verification-evaluation-report.md`

## 2. 系统能力

- SCRFD 人脸检测与五点关键点。
- 112×112 RGB 对齐。
- ArcFace 512 维 L2 归一化特征。
- SQLite 特征存储与身份管理。
- 1:1 余弦验证。
- 1:N Top-K 搜索与 unknown 状态。
- FastAPI + Vue 3 Web 页面（C7 后主导航四项）：
  - `/` 首页
  - `/verify` 1:1 人脸验证（阈值由设置页统一配置）
  - `/search` 1:N 身份搜索（展示相似度 ≥ 0.5、按分数降序的最多前 20 个候选）
  - `/settings` 识别参数 + 身份管理（注册/删除）+ 系统信息

人脸检测已整合进设置页内的身份注册流程；`/detect`、`/identities`、`/demo` 不再作为
主导航入口，旧地址仅重定向，不再提供独立页面。

系统实现与启动说明见：

- `docs/web-app.md`
- `docs/face-detection-alignment.md`
- `docs/inference-and-feature-store.md`
- `docs/face-verification-and-search.md`

## 3. 环境

- Windows 11
- Python 3.13（推荐使用现有 `arcface-a` Conda 环境）
- CPU 推理；不要求 CUDA
- 主要依赖：
  - `requirements.txt`：PyTorch/torchvision、NumPy、Pillow 等
  - `requirements-face.txt`：ONNX Runtime、OpenCV
  - `requirements-web.txt`：FastAPI、Uvicorn、Pydantic、python-multipart、httpx
- 前端依赖：`web/package.json`

不安装/升级依赖前请先确认现有环境；本项目的正式演示已验证 CPU、`torch 2.15.0+cpu`、
`onnxruntime 1.32.0`。

## 4. 模型文件

模型文件不进入 Git，需在本机准备：

- ArcFace Checkpoint：`<ARCFACE_CHECKPOINT>`（例如正式运行的 `checkpoints/last.pt`）
- SCRFD：`<ARCFACE_SCRFD_MODEL>`（例如 `local_models/det_500m.onnx`）

当前检查机的参考路径：

```text
ArcFace: <ARCFACE_FORMAL_RUN>/checkpoints/last.pt
SCRFD:   <repo>/local_models/det_500m.onnx
```

这些是当前机器路径，不是所有使用者通用的固定路径。

## 5. 本地启动

先构建前端（如果 `web/dist/index.html` 不存在）：

```powershell
.\scripts\build_web.ps1
```

启动本机服务：

```powershell
$env:ARCFACE_CHECKPOINT = "<path-to-last.pt>"
$env:ARCFACE_SCRFD_MODEL = "<path-to-det_500m.onnx>"
$env:ARCFACE_DATABASE = "$env:LOCALAPPDATA\ArcFace-Reproduction\c6-c-demo.sqlite3"
$env:ARCFACE_DEVICE = "cpu"
.\scripts\start_web.ps1
```

默认访问：

```text
http://127.0.0.1:8000
```

- 脚本使用 `ARCFACE_WEB_MODE=local`，仅绑定 `127.0.0.1`。
- 本机模式不要求 Token；LAN 模式需设置 `ARCFACE_WEB_TOKEN`，本项目最终演示未使用 LAN。
- 数据库通过 `ARCFACE_DATABASE` 指定，必须使用独立演示数据库，不要指向正式数据库。
- 当前检查机的 C6-C 演示数据库为：
  `%LOCALAPPDATA%/ArcFace-Reproduction/c6-c-demo.sqlite3`。
- 关闭服务：终端 `Ctrl+C`；不要直接删除数据库。

## 6. 演示数据

- `demo_data/manifest.json` 为本地匿名演示清单，默认不提交 Git。
- 当前清单：5 个 `Demo Person 001..005`，每个 3 张图；2 个未知身份组，共 6 张图；合计 21 张。
- 演示图片来自第三方 LFW GitHub 镜像子集，**不是官方 figshare/UMass 直接下载**；来源授权声明不充分，详见
  `docs/reports/stage-c6-a-lfw-demo-dataset-report.md`。
- 演示图片、数据库和特征均为本地敏感数据，不应提交到 Git/网盘/公共仓库。
- 原始 LFW 姓名已从 manifest 展示名移除；不要把 C6-A 本地映射与演示图片一起公开发布。

## 7. 本地演示结果与限制

C6-C2 已在隔离数据库中完成：

- 5 个身份 / 10 条注册特征。
- 1:1 正样本 5/5 通过；1:1 负样本 4/5 正确拒绝，1 次跨身份误接受。
- 1:N 已知身份 5/5 排名第 1；6/6 未知身份返回 `unknown`。
- 重启后 5 身份 / 10 特征保留，搜索分数一致。

已知限制：

1. C6-A 演示数据来自第三方 GitHub 镜像，来源授权声明不充分，不是官方渠道获取。
2. C6-B/C6-C 存在跨身份误接受（例如 `0.983289 > 0.966501`）。
3. C6-B 诊断发现同身份误拒绝风险（`0.965514 < 0.966501`）。
4. unknown 最高分 `0.965585` 距阈值较近，拒识边界窄。
5. 当前阈值 `0.966501` 是正式 LFW 十折逐折阈值的算术平均（精确 `0.9665014982223511`），
   不是独立校准的生产部署阈值；正式评估使用预对齐 `.bin`，C6-C 使用 SCRFD 重新对齐。
6. 小规模演示结果不能替代大规模实际场景验证。

完整诊断与回归见：

- `docs/reports/stage-c6-b-e2e-test-report.md`
- `docs/reports/stage-c6-b-r1-misclassification-diagnosis-report.md`
- `docs/reports/stage-c6-b-r2-validation-report.md`
- `docs/reports/stage-c6-c2-local-demo-report.md`
- `docs/reports/stage-c6-c3-project-closure-report.md`

## 8. 交付与隐私

- 正式 Checkpoint、SCRFD、训练数据、验证集、演示图片和 SQLite 数据库均不进入 Git。
- `demo_data/manifest.json` 已被 `.gitignore` 忽略；`demo_data/manifest.example.json` 保留为示例。
- 本机演示数据库保留在用户目录，不要删除或覆盖。
- 提交/分享前请移除个人绝对路径、Token、数据库和演示图片。

## 9. 项目状态

- 算法复现：完成（正式训练 + 六集评估）。
- 系统功能：完成（C2–C5 Web 系统）。
- 本地演示：完成（C6-C2，使用隔离数据库）。
- 识别准确率：仍为课程复现水平，**不是生产部署验收**。
