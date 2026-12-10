# Stage C6-C3 报告：项目收尾与最终交付检查

> 分支：`main`
> HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`（未 commit）
> 日期：2026-12-10
> 性质：只读盘点、交付材料整理、最终检查
> 最终结论：**CLOSURE_COMPLETE**

---

## 1. 项目目标与完成情况

本项目完成了 ArcFace 论文的课程级复现，并构建了可在 Windows 11 本机 CPU 上运行的人脸识别
Web 演示系统。

| 目标 | 完成情况 |
|---|---|
| ArcFace 核心算法与模型结构 | 完成 |
| ArcFace Loss / 分类头 / 训练配置 | 完成 |
| 正式训练与 Checkpoint | 完成（课程级 10 Epoch） |
| 六个正式验证集评估 | 完成（只读引用既有结果，未重跑） |
| C2 人脸检测与五点对齐 | 完成 |
| C3 特征提取与 SQLite 存储 | 完成 |
| C4 1:1 / 1:N / unknown | 完成 |
| C5 Web 前后端系统 | 完成 |
| C6-A 演示数据 | 完成 |
| C6-B 真实模型端到端测试 | 完成（结论 PARTIAL，存在误接受） |
| C6-B-R1 误判诊断 | 完成 |
| C6-B-R2 匿名化与回归 | 完成 |
| C6-C0/C1/C2 本机演示 | 完成（C6-C2 PASS） |
| C6-C3 项目收尾 | 完成（本报告） |

本阶段没有重新训练、没有重跑六个验证集、没有修改模型/数据/业务代码。

---

## 2. ArcFace 算法复现成果

### 2.1 核心实现

| 组件 | 位置 |
|---|---|
| ArcFace 原理与公式 | `docs/algorithm/arcface-principle.md`、`docs/algorithm/arcface-formula-derivation.md` |
| 实现规范 | `docs/algorithm/implementation-specification.md` |
| 主干网络 | `models/backbone.py`（ResNet18，输入 3×112×112，输出 512 维） |
| 分类头 / ArcFace Loss | `models/heads.py`、`models/factory.py` |
| 统一模型 | `models/face_recognition.py` |
| 训练器 | `training/trainer.py`、`training/checkpoint.py`、`training/config.py` |
| 正式配置 | `configs/train.formal.yaml` |
| 数据管线 | `data_pipeline/`（RGB，112×112，mean/std=0.5） |

模型结构：

- 主干：torchvision `resnet18(weights=None)`，从零训练，无预训练权重。
- 分类头：ArcFace，`embedding_dim=512`、`scale=64`、`margin=0.5`。
- 训练类别：10,572（CASIA-WebFace）。
- 验证/检索特征：`extract_features(normalize=True)` 输出的 512 维 L2 归一化向量。

### 2.2 正式训练

| 项目 | 结果 |
|---|---|
| 训练数据 | CASIA-WebFace，490,623 图 / 10,572 类 |
| Epoch / step / samples | 10 / 76,650 / 4,905,600 |
| 最终训练损失 | 8.8379 |
| 训练耗时 | 35.40 分钟 |
| 正式 Checkpoint | `last.pt`，epoch 10，step 76,650 |
| Checkpoint SHA-256 | `1fa3aa18754f009c6be042839225b010ff4161d10ecb8d26803f9884e1b8166d` |
| 训练报告 | `docs/reports/stage-b4-formal-training-report.md`、`docs/reports/final-reproduction-report.md` |

> 这是课程级 10 Epoch 复现，不是论文级数十 Epoch / 千万级样本训练，不能直接与论文数值对比。

### 2.3 六个正式验证集

只读引用既有正式评估结果，未重跑：

| 数据集 | 配对数 | 平均准确率 | 标准差 |
|---|---:|---:|---:|
| LFW | 6,000 | **95.02%** | 1.05% |
| AgeDB-30 | 6,000 | **79.13%** | 2.64% |
| CFP-FF | 7,000 | **94.89%** | 1.28% |
| CFP-FP | 7,000 | **86.53%** | 1.71% |
| CALFW | 6,000 | **78.37%** | 1.37% |
| CPLFW | 6,000 | **76.78%** | 2.04% |
| **六集平均** | — | **85.12%** | — |

评估协议：每集 10 折，每折用其余 9 折选择阈值，再应用到留出折；未使用测试折标签选阈值。
正式评估使用 InsightFace 预对齐 112×112 `.bin`，评估设备为 CUDA；这些结果不能直接等同于
C6-C 的 CPU + SCRFD 重新对齐管线。

结果文件：

- `<ARCFACE_FORMAL_RUN>/evaluation/summary.json`
- `<ARCFACE_FORMAL_RUN>/evaluation/lfw.json` 等六集 JSON
- `docs/reports/stage-b5-verification-evaluation-report.md`
- `docs/reports/final-reproduction-report.md`

---

## 3. 系统实现成果

系统链路：

```text
上传图片
  -> FastAPI C5 API
  -> SCRFD 检测
  -> 五点关键点 + 112×112 RGB 对齐
  -> ArcFace 512 维特征（L2）
  -> SQLite 特征存储
  -> 1:1 余弦验证 / 1:N Top-K 搜索 / unknown 判定
  -> Vue 3 Web 页面展示
```

| 功能 | 实现位置 |
|---|---|
| SCRFD 检测 / 五点对齐 | `face_pipeline/` |
| 特征提取 | `inference/recognizer.py` |
| SQLite 特征库 | `feature_store/sqlite_store.py` |
| 1:1 验证 | `recognition/verifier.py`、`recognition/similarity.py` |
| 1:N 搜索 / unknown | `recognition/searcher.py` |
| 业务编排 | `app/controller.py` |
| FastAPI / 单线程服务 | `app/api/`、`app/services/face_service.py` |
| Web 前端 | `web/`（Vue 3 + TypeScript + Element Plus） |
| 启动脚本 | `scripts/start_web.ps1`、`scripts/start_web_lan.ps1` |

页面：

- `/` 首页
- `/detect` 检测与对齐
- `/identities` 身份管理
- `/verify` 1:1 验证
- `/search` 1:N 搜索
- `/demo` 演示数据
- `/settings` 设置与状态

系统实现报告：

- C2：`docs/reports/stage-c2-face-detection-alignment-report.md`
- C3：`docs/reports/stage-c3-inference-feature-store-report.md`
- C4：`docs/reports/stage-c4-verification-search-report.md`
- C5：`docs/reports/stage-c5-implementation-report.md` 及 R2–R7 报告

---

## 4. C6 本地演示结果

使用 C6-C 隔离数据库
`%LOCALAPPDATA%/ArcFace-Reproduction/c6-c-demo.sqlite3`：

| 项目 | 结果 |
|---|---|
| 注册身份 | 5（Demo Person 001–005） |
| 注册特征 | 10 |
| 1:1 正样本 | 5/5 通过 |
| 1:1 负样本 | 4/5 正确拒绝，1 次误接受 |
| 1:N 已知身份 | 5/5 正确身份排名第 1 |
| 未知身份 | 6/6 返回 unknown |
| Demo 页面 | 5 个匿名身份 + 1 个未知组，共 21 张图 |
| 重启持久化 | 5 身份 / 10 特征保留，搜索分数一致 |
| SQLite 完整性 | `integrity_check=ok`，外键无违规 |

关键复现的已知误接受：

```text
Demo Person 002 query vs Demo Person 003 register_01
similarity = 0.983289
threshold  = 0.966501
is_match   = true   # 误接受
```

这不是 C6-C 新引入的问题；C6-B/R1/R2 已记录并诊断。

C6 报告：

- `docs/reports/stage-c6-a-lfw-demo-dataset-report.md`
- `docs/reports/stage-c6-b-e2e-test-report.md`
- `docs/reports/stage-c6-b-r1-misclassification-diagnosis-report.md`
- `docs/reports/stage-c6-b-r2-validation-report.md`
- `docs/reports/stage-c6-c2-local-demo-report.md`
- 本报告

> C6-C0（只读预检）和 C6-C1（隔离数据库/启动）以会话报告形式提交，关键结果已汇总在本报告；
> 未单独新建 C6-C0/C1 docs 文件。

---

## 5. 已知问题与技术局限

以下限制必须保留，不得删除或弱化：

1. **演示数据来源限制**：C6-A 的 LFW 图片来自第三方 GitHub 镜像子集，不是官方
   figshare/UMass 直接下载；来源授权声明不充分，不应描述为官方渠道获取。
2. **跨身份误接受**：C6-B 与 C6-C 均在 `0.966501` 阈值下出现跨身份误接受；C6-C 的必测
   1:1 负样本为 4/5，误接受为 `0.983289 > 0.966501`。
3. **同身份误拒绝风险**：C6-B 诊断发现 `Demo Person 004 query vs register_02 = 0.965514`，
   低于 `0.966501`；扩展 10 对正样本为 9/10。
4. **unknown 边界较窄**：未知身份最高分 `0.965585`，距阈值仅 `0.000916`，拒识边界较窄。
5. **阈值不是生产校准值**：`0.966501` 是正式 LFW 十折评估逐折阈值的算术平均
   （精确 `0.9665014982223511`），不是独立校准的生产部署阈值；正式评估使用预对齐 `.bin`，
   C6-C 使用 SCRFD 重新检测/对齐，且未对 1:N/unknown 独立校准。
6. **小规模演示限制**：5 个同质化演示身份、21 张图片不能替代大规模实际场景验证；演示结果
   不能等同于生产准确率或论文级结论。

其他限制：

- 正式模型为课程级 10 Epoch / 4.9M 样本，不是论文级训练规模。
- C5 上传层 `source_label` 使用临时文件名，降低按原始文件名追溯的便利性。
- 1:N 为本地 SQLite 线性扫描，适合小规模演示，不是大规模检索系统。
- CPU 推理性能数据仅为本机演示记录。

---

## 6. 交付材料检查

| 材料 | 位置 | 状态 |
|---|---|---|
| 项目 README | `README.md` | 本阶段补充（此前缺失）；含环境、启动、数据、模型、限制 |
| Python 依赖 | `requirements.txt`、`requirements-face.txt`、`requirements-web.txt` | 存在 |
| ArcFace 算法文档 | `docs/algorithm/` | 存在 |
| 训练/评估报告 | `docs/reports/final-reproduction-report.md`、B4/B5 | 存在 |
| 数据集说明 | `docs/dataset-sources.md`、`docs/data-pipeline.md`、`docs/insightface-recordio.md` | 存在 |
| 系统说明 | `docs/web-app.md`、`docs/face-detection-alignment.md`、`docs/inference-and-feature-store.md`、`docs/face-verification-and-search.md` | 存在 |
| C2–C5 阶段报告 | `docs/reports/stage-c2…stage-c5…` | 存在 |
| C6-A/B/R1/R2/C2/C3 报告 | `docs/reports/stage-c6…` | 存在 |
| C6-C0/C1 | 会话预检/启动报告 | 关键结果已汇总在本报告 |
| 本地启动脚本 | `scripts/start_web.ps1`、`scripts/build_web.ps1` | 存在 |
| 前端构建 | `web/dist/index.html` + assets | 存在 |
| C6-C 演示数据库 | `%LOCALAPPDATA%/ArcFace-Reproduction/c6-c-demo.sqlite3` | 存在，5 身份/10 特征 |
| 正式 Checkpoint | `<ARCFACE_FORMAL_RUN>/checkpoints/last.pt` | 存在，哈希已验证 |
| SCRFD | `local_models/det_500m.onnx` | 存在，哈希已验证 |

本阶段仅补充根 `README.md`（文档）和本报告；未修改业务代码、配置或模型。

---

## 7. 环境与本地运行说明

### 7.1 环境

- Windows 11，Build 26300。
- Python 3.13.18（`arcface-a`）。
- PyTorch 2.15.0+cpu，torchvision 0.29.2+cpu。
- ONNX Runtime 1.32.0，OpenCV 5.1.0，NumPy 2.5.4。
- FastAPI 0.165.2，Uvicorn 0.56.0，Pydantic 2.14.4。
- CPU 推理，无 CUDA。

### 7.2 本地启动

```powershell
$env:ARCFACE_CHECKPOINT = "<path-to-last.pt>"
$env:ARCFACE_SCRFD_MODEL = "<path-to-det_500m.onnx>"
$env:ARCFACE_DATABASE = "$env:LOCALAPPDATA\ArcFace-Reproduction\c6-c-demo.sqlite3"
$env:ARCFACE_DEVICE = "cpu"
.\scripts\start_web.ps1
```

访问：

```text
http://127.0.0.1:8000
```

- 本机模式，仅绑定 `127.0.0.1`。
- 前端由 FastAPI 托管 `web/dist`；如需 Vite 开发模式，使用 `127.0.0.1:5173` 代理到 8000。
- 当前检查机的 C6-C 演示数据库为
  `%LOCALAPPDATA%/ArcFace-Reproduction/c6-c-demo.sqlite3`；其他机器应通过
  `%LOCALAPPDATA%/ArcFace-Reproduction/...` 或自定义路径指定，不应把个人绝对路径当成通用路径。
- 本机模式不要求 Token；LAN 模式才需要 `ARCFACE_WEB_TOKEN`，本项目最终演示未使用 LAN。

---

## 8. 数据、模型与数据库交付清单

| 对象 | 路径 | 说明 |
|---|---|---|
| 正式 Checkpoint | `<ARCFACE_FORMAL_RUN>/checkpoints/last.pt` | 135,175,819 B；SHA-256 `1fa3aa18…b8166d`；不入 Git |
| SCRFD | `local_models/det_500m.onnx` | 2,524,817 B；SHA-256 `5e4447f5…b8ea3a`；被 `.gitignore` 忽略 |
| C6-A 演示图片 | `demo_data/known/…`、`demo_data/unknown/…` | 21 张；不入 Git；21/21 哈希未变 |
| 匿名 manifest | `demo_data/manifest.json` | 5 个 Demo Person + 1 个 unknown 组；SHA-256 `4ef64a3b…77b38c` |
| manifest 示例 | `demo_data/manifest.example.json` | 未修改；SHA-256 `4472a9a0…61dff` |
| C6-C 演示数据库 | `%LOCALAPPDATA%/ArcFace-Reproduction/c6-c-demo.sqlite3` | 5 身份/10 特征；65,536 B；SHA-256 `15587fea…f59c` |
| C6-B 原始测试库 | `<TEMP>/opencode/c6-b/c6-b-demo.sqlite3` | 未修改；SHA-256 `c924d8dd…b74c7` |
| 正式数据库 | 未发现/未配置/未打开 | 不使用、不覆盖 |
| 训练数据 / 六验证集 | 仓库外/本地 | 未修改、未复制进 Git |

C6-C 数据库保留用于后续重新演示；未删除、未重建、未重新初始化。

---

## 9. Git 分支、HEAD 与工作区

```text
branch: main
HEAD:   7aa27301fb3cb637787d3b5698d3cdf7c6d99a27
```

- 工作区仍包含 C5/C6 的未提交变更；本阶段未清理、未恢复、未覆盖。
- 未执行 `git add / commit / push / merge / reset / clean`。
- `git diff --check` 退出码 `0`（仅有 LF/CRLF 提示）。
- `git diff --stat` 只显示既有 C5 tracked 变更；本阶段新增文档均为未跟踪文件。
- 本阶段新增：
  - `README.md`（补齐项目入口说明）
  - `docs/reports/stage-c6-c3-project-closure-report.md`（本报告）

未修改业务代码、配置、前端、测试、模型或数据库实现。

---

## 10. 保护文件核查

| 对象 | 结果 |
|---|---|
| 正式 Checkpoint | SHA-256 `1fa3aa18…b8166d`，未变 |
| SCRFD ONNX | SHA-256 `5e4447f5…b8ea3a`，未变 |
| `demo_data/manifest.json` | SHA-256 `4ef64a3b…77b38c`，未变 |
| `manifest.example.json` | SHA-256 `4472a9a0…61dff`，未变 |
| C6-A 21 张图片 | 21/21 SHA-256 未变 |
| `.vscode/settings.json` | SHA-256 `b48be4a0…89850cb`，未变 |
| C6-B 原始数据库 | SHA-256 `c924d8dd…b74c7`，未变 |
| C6-C 演示数据库 | 5 身份/10 特征；`integrity_check=ok`；外键无违规 |
| 正式数据库 | 未发现/未打开/未修改 |
| 训练数据 / 六验证集 | 未修改、未重跑 |
| `deploy/local/` | 目录不存在/未创建 |
| `docker-compose.override.yml` | 不存在/未创建 |
| 业务代码 / 配置 | 未修改 |

C6-C 服务已在检查完成后正常关闭：

```text
监听关闭：127.0.0.1:8000 不再监听
关闭耗时：0.561 s
退出码：0
数据库保留：C6-C 演示库 5 身份/10 特征
```

---

## 11. 最终项目结论

**CLOSURE_COMPLETE。**

### 算法复现

- ArcFace 核心算法、ResNet18 主干、ArcFace 分类头、训练配置和正式 Checkpoint 已完成。
- 正式 10 Epoch 训练完成，六集正式评估平均 **85.12%**，LFW **95.02%**。
- 这是课程级复现，不是论文级训练规模，不能宣称达到论文数值或生产准确率。

### 系统功能

- C2 检测/对齐、C3 特征/存储、C4 验证/搜索/unknown、C5 Web 系统均已完成。
- C6-C2 本地演示完成：5 身份/10 特征、1:1 正样本 5/5、1:1 负样本 4/5、1:N 已知 5/5、
  unknown 6/6、重启持久化正常。

### 本地演示

- 本地服务可启动、可关闭、仅监听 `127.0.0.1`，使用独立 C6-C SQLite。
- 服务已关闭，数据库保留，可重新启动演示。
- C6-C2 结论为 PASS；C6-B 的识别误接受和阈值局限仍然存在，不能被演示通过掩盖。

### 尚未解决 / 不应宣称的事项

- 跨身份误接受和同身份误拒绝风险仍未通过模型/数据层面解决。
- `0.966501` 不是独立校准的生产部署阈值；1:N/unknown 未独立校准。
- 演示数据来源为第三方镜像，授权声明不充分。
- 小规模演示不能替代大规模实际场景验证。
- 本阶段不创建 Git 提交；是否提交由成员 A 后续决定。

**项目收尾完成，等待成员 A 验收。**
