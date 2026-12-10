# 阶段 C6-B 报告：真实模型端到端业务测试

> 分支：`main`
> HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`（未 commit）
> 测试日期：2026-12-09
> 测试方式：正式 Checkpoint + SCRFD + 正式 C5 Web 服务 + 独立 C6-B SQLite
> 总体结论：**PARTIAL**（完整链路可运行，但 1:1 负样本出现 1 次误接受，扩展交叉测试存在 9/40 误接受；未修改阈值或模型）
> 未执行 `git add / commit / push / merge / reset / clean`；未进入 C6-C。

---

## A. 环境信息

| 项目 | 值 |
|---|---|
| 操作系统 | Windows 11，Build `10.0.26300` |
| CPU | Intel Core Ultra 7 155H |
| CPU 核心 / 线程 | 16 核 / 22 逻辑线程 |
| RAM | 31.5 GB（测试时约 14.4 GB 可用） |
| Python | `3.13.18`（`arcface-a` 环境） |
| PyTorch | `2.15.0+cpu` |
| torchvision | `0.29.2+cpu` |
| ONNX Runtime | `1.32.0` |
| OpenCV | `5.1.0` |
| NumPy | `2.5.4` |
| FastAPI | `0.165.2` |
| SQLite | `3.54.1` |
| CUDA | 不可用；`torch.cuda.is_available() == False` |
| 推理设备 | CPU |
| ORT providers | `CPUExecutionProvider`、`AzureExecutionProvider` |

CPU 推理已实际验证：ArcFace forward、SCRFD 检测、五点对齐、512 维特征提取均成功。未安装新依赖，未使用 CUDA。

---

## B. 模型信息

### B.1 ArcFace Checkpoint

| 项目 | 值 |
|---|---|
| 路径 | `<ARCFACE_FORMAL_RUN>/checkpoints/last.pt` |
| 大小 | `135,175,819` bytes |
| SHA-256 | `1fa3aa18754f009c6be042839225b010ff4161d10ecb8d26803f9884e1b8166d` |
| 与 `weights/arcface_resnet18_112px_epoch10_step76650.pt` | SHA-256 完全一致 |
| 与正式交付文档 | 一致 |
| 格式 | v2 |
| epoch / global_step | `10` / `76,650` |
| samples_seen | `4,905,600` |
| head_type | `arcface` |
| num_classes | `10,572` |
| embedding_dim | `512` |
| scale / margin | `64.0` / `0.5` |
| 参数数量 | 约 `16,865,750` |
| 严格加载 | `load_state_dict(..., strict=True)` 成功 |
| 加载后修改 | 无；未保存、未覆盖 |

### B.2 SCRFD

| 项目 | 值 |
|---|---|
| 路径 | `local_models/det_500m.onnx` |
| 大小 | `2,524,817` bytes |
| SHA-256 | `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a` |
| 与 C2 文档 | 一致 |
| ONNX Runtime | 加载成功，CPU provider |
| 输入 / 输出 | `[1,3,?,?]`；9 个 SCRFD score/bbox/kps 输出 |

模型 smoke：

```text
dummy forward -> (1, 512), float32, finite=True, norm≈1.0
真实图片 -> 512 维特征，det_score=0.8169，112×112 RGB，5 点关键点
```

---

## C. 演示数据集

使用 C6-A 的 LFW 演示集，未修改 manifest 或图片。

| 检查项 | 结果 |
|---|---|
| `demo_data/manifest.json` | 存在，未修改 |
| manifest SHA-256 | `4571700ebc33668fdc563592efd94dffd1e4caaff5ea6f9da2e31b62fd87fe6e` |
| 已知身份 | 5 个，15 张注册/查询图 |
| 未知身份 | 2 个目录，6 张查询图 |
| 总图片 | 21 张 |
| 21 个路径存在 | 是 |
| 21 个 SHA-256 与 C6-A 记录一致 | 是 |
| 路径安全 | 无 `../`、无绝对路径、无重复引用 |
| C5 Demo manifest API | 200，`source=manifest.json`，5 个已知组 + 6 张 unknown |

> C6-A 的数据来源仍是原始 250×250 LFW JPEG 镜像子集；C6-A 因官方 figshare/UMass 不可达而标记 PARTIAL。C6-B 不重新获取数据，直接使用已验收的 C6-A 数据。

---

## D. 数据库信息

### D.1 独立数据库

| 项目 | 值 |
|---|---|
| 路径 | `<TEMP>/opencode/c6-b/c6-b-demo.sqlite3` |
| 是否正式数据库 | 否；仓库外独立测试库 |
| 创建方式 | 正式 `SQLiteFeatureStore` 初始化流程 |
| 初始文件大小 | `24,576` bytes |
| Schema version | `1` |
| 表 | `identities`、`face_features` |
| 索引 | `idx_face_features_identity_id` |
| 初始身份数 | `0` |
| 初始特征数 | `0` |
| 是否导入正式用户数据 | 否 |
| 是否复制正式数据库 | 否 |
| 是否覆盖已有文件 | 否（启动前确认不存在） |

说明：仓库内未发现正式数据库文件；`deploy/local/` 不存在且属于保护范围，因此测试库放在仓库外临时目录，通过 `ARCFACE_DATABASE` 固定指定。服务启动日志和 `system/info` 的 `database_ready=true` 均确认数据库已加载；路径由启动环境变量固定。

### D.2 注册后与重启后

| 时间点 | 身份数 | 特征数 | 文件大小 |
|---|---:|---:|---:|
| 初始化 | 0 | 0 | 24,576 B |
| 10 张注册完成后 | 5 | 10 | 65,536 B |
| 服务重启后 | 5 | 10 | 65,536 B |

重启前后身份 ID、特征 ID、身份名称完全一致；SQLite `PRAGMA integrity_check` 为 `ok`，`PRAGMA foreign_key_check` 无违规。

---

## E. 业务测试结果

### E.1 启动检查

服务通过正式脚本 `scripts/start_web.ps1` 启动，本机模式绑定 `127.0.0.1:8000`。

| 检查项 | 结果 |
|---|---|
| `/api/health` | 200，`status=ok`，模型/数据库 loaded |
| `/api/system/info` | 200，`device=cpu`，`embedding_dim=512`，Checkpoint SHA 正确 |
| `/api/feature-store/stats` | 200，初始 `0` 身份 / `0` 特征 |
| `/api/demo/manifest` | 200，`manifest.json`，5 个已知组 + 6 张未知图 |
| 空数据库搜索 | 200，`status=no_compatible_features`，`best_match=null` |

### E.2 身份创建与注册

创建 5 个身份，名称统一为 `Demo Person 001` ～ `Demo Person 005`，不使用 LFW 原始身份名。

| 身份 | 注册图片 | 样本数 | 结果 |
|---|---|---:|---|
| Demo Person 001 | `register_01.jpg`、`register_02.jpg` | 2 | 成功 |
| Demo Person 002 | `register_01.jpg`、`register_02.jpg` | 2 | 成功 |
| Demo Person 003 | `register_01.jpg`、`register_02.jpg` | 2 | 成功 |
| Demo Person 004 | `register_01.jpg`、`register_02.jpg` | 2 | 成功 |
| Demo Person 005 | `register_01.jpg`、`register_02.jpg` | 2 | 成功 |

- 注册请求：`10/10` HTTP 200。
- 每次返回 `embedding_dim=512`，`embedding_norm` 约 `1.0`。
- 检测分数范围：`0.7751` ～ `0.8392`。
- SQLite 中：10 个特征 BLOB 均为 `2048` bytes，解码为 `512` 个 float32，全部有限，L2 norm `1.0`，`checkpoint_format_version=2`，Checkpoint SHA 字段正确。
- 身份-特征外键全部有效；无孤儿特征。
- 注册样本数量与 API `sample_count=2`、`/api/feature-store/stats` 的 `5/10` 一致。
- 对 10 个 SQLite BLOB 与对应源图重新提取的特征做余弦比对，10/10 均为 `1.000000`，确认注册特征与源图一一对应，未发生上传错配。

> 观察：C5 上传层把文件保存为临时名，因此 SQLite `source_label` 记录为 `arcface_web_*.jpg`，不是原始 `register_01.jpg`。身份关联通过 `identity_id` 仍然正确；这会降低按原始文件名追溯的便利性，但不影响匹配。

### E.3 1:1 正样本（query vs 对应 register_01）

> 阈值说明：`0.966501` 是正式 LFW 十折评估中逐折阈值的算术平均值，精确均值为 `0.9665014982223511`。正式评估没有发布单一全局部署阈值。该值在 C6-B 中用于诊断性测试，但没有针对 SCRFD 重新检测和对齐的演示图片管线，以及 1:N/unknown 场景进行独立校准。
>
> 正式评估使用预对齐 `.bin`；C6-B 使用 SCRFD 重新检测和对齐的图片；两者输入管线不同，不应将该阈值视为已校准的部署阈值。
>
> 下表使用该诊断性阈值。

| 查询 | 注册图 | similarity | is_match |
|---|---|---:|---|
| Demo Person 001 query | Demo Person 001 register_01 | 0.972106 | True |
| Demo Person 002 query | Demo Person 002 register_01 | 0.973639 | True |
| Demo Person 003 query | Demo Person 003 register_01 | 0.991368 | True |
| Demo Person 004 query | Demo Person 004 register_01 | 0.987006 | True |
| Demo Person 005 query | Demo Person 005 register_01 | 0.981916 | True |

**结果：5/5 正确匹配。**

额外检查 `query vs register_02`（不属于 5 次必测）：

```text
10 对中 9 对通过；Demo Person 004 query vs register_02 = 0.965514，
低于 0.966501，判定不匹配。
```

### E.4 1:1 负样本（不同身份）

| 查询 | 注册图 | similarity | is_match | 结果 |
|---|---|---:|---|---|
| Demo Person 001 query | Demo Person 002 register_01 | 0.942005 | False | 正确拒绝 |
| Demo Person 002 query | Demo Person 003 register_01 | **0.983289** | **True** | **误接受** |
| Demo Person 003 query | Demo Person 004 register_01 | 0.960031 | False | 正确拒绝 |
| Demo Person 004 query | Demo Person 005 register_01 | 0.962109 | False | 正确拒绝 |
| Demo Person 005 query | Demo Person 001 register_01 | 0.965637 | False | 正确拒绝 |

**必测结果：4/5 正确拒绝，1/5 误接受。**

扩展全交叉检查（5 个 query × 4 个其他身份 × 2 张注册图 = 40 对）：

```text
正确拒绝：31/40
误接受：9/40
误接受分数范围：0.966577 ～ 0.983289
```

误接受主要集中在 Demo Person 002/003/004/005 之间；这说明当前演示身份集合在该诊断性阈值下区分度不足，不能把本次 1:1 结果当作 PASS。

### E.5 1:N 已知身份搜索

Top-K=5，阈值 `0.966501`，未跳过不兼容特征。

| 查询 | status | 正确身份排名 | 排名 1 结果 | Top-5 分数 |
|---|---|---:|---|---|
| Demo Person 001 query | matched | 1 | Demo Person 001 | 0.986717, 0.956106, 0.954050, 0.948451, 0.946192 |
| Demo Person 002 query | matched | 1 | Demo Person 002 | 0.994632, 0.983289, 0.970742, 0.960906, 0.957150 |
| Demo Person 003 query | matched | 1 | Demo Person 003 | 0.994283, 0.980527, 0.966275, 0.962222, 0.957435 |
| Demo Person 004 query | matched | 1 | Demo Person 004 | 0.987006, 0.972218, 0.968154, 0.963156, 0.956001 |
| Demo Person 005 query | matched | 1 | Demo Person 005 | 0.991454, 0.969162, 0.965637, 0.962416, 0.955189 |

- 5/5 正确身份排名第 1。
- 所有返回按分数降序。
- 每个结果身份唯一，无重复身份。
- 每次 `total_features=10`，`compatible_features=10`，`skipped_incompatible=0`。

### E.6 未知身份搜索

6 张未知图片均未注册；Top-K=5，阈值 `0.966501`。

| 未知图片 | status | 最高分 | best_match |
|---|---|---:|---|
| Demo Unknown A / query_01 | unknown | 0.959225 | null |
| Demo Unknown A / query_02 | unknown | 0.962392 | null |
| Demo Unknown A / query_03 | unknown | 0.947189 | null |
| Demo Unknown B / query_01 | unknown | 0.962323 | null |
| Demo Unknown B / query_02 | unknown | 0.963079 | null |
| Demo Unknown B / query_03 | unknown | **0.965585** | null |

**结果：6/6 正确返回 unknown，无未知身份被强行匹配为已知身份。**

但最高分 `0.965585` 距阈值 `0.966501` 仅 `0.000916`，拒识边界较窄；若更换图片或阈值，存在误接受风险。

### E.7 异常输入与边界

| 用例 | HTTP | 错误码 | 结果 |
|---|---:|---|---|
| 空白图片（无人脸） | 422 | `FACE_NOT_FOUND` | 正确拒绝 |
| 伪造 JPG 字节 | 400 | `INVALID_IMAGE` | 正确拒绝 |
| `top_k=0` | 422 | `INVALID_SEARCH_PARAMETERS` | 正确拒绝 |
| `threshold=2.0` | 422 | `INVALID_THRESHOLD` | 正确拒绝 |
| 注册不存在身份 | 404 | `IDENTITY_NOT_FOUND` | 正确拒绝 |

### E.8 Web 页面复核

在真实服务运行时打开页面：

- `/identities`：显示 5 个 `Demo Person 001..005`，每个样本数 `2`。
- `/search`：上传 `person_001/query.jpg`，阈值 `0.966501`，Top-K=5，执行搜索返回：
  - `status=matched`
  - 最佳候选 `Demo Person 001`，`score=0.986717`
  - 页面显示 `兼容特征 10/10`、`耗时 430.4 ms`
  - Top-5 排名、身份 ID、相似度、样本数正常显示
  - 浏览器控制台无错误

> 批量注册和 1:1 测试通过 Web API 执行（与页面使用同一 FastAPI 业务层）；页面用于身份列表、1:N 搜索和结果展示复核。

---

## F. 性能记录

> 以下为本机 CPU 演示记录，不是 GPU 性能或论文性能结论。

### F.1 启动与模型加载

| 项目 | 结果 |
|---|---:|
| 第一次服务启动（脚本启动到 `/api/health=ok`） | `6.220 s` |
| 第二次服务启动（重启） | `6.873 s` |
| Checkpoint `torch.load` 元数据加载 | `0.081 s` |
| `FaceRecognizer` 构造（Checkpoint + SCRFD） | `0.851 s` |
| SCRFD `FaceAlignmentPipeline` 构造 | `0.219 s` |
| 第一次正常关闭 | `0.535 s` |
| 第二次正常关闭 | `0.492 s` |

### F.2 单图处理（5 张已知 register_01，CPU）

| 阶段 | 最小 | 平均 | 最大 |
|---|---:|---:|---:|
| 检测 + 五点对齐 | `0.0769 s` | `0.1034 s` | `0.1291 s` |
| 512 维特征提取 | `0.3709 s` | `0.6841 s` | `0.9177 s` |
| 检测+对齐+特征总计 | `0.4031 s` | `0.5692 s` | `0.7473 s` |

### F.3 API 响应时间（客户端计时）

| 接口 | 次数 | 最小 | 平均 | 最大 |
|---|---:|---:|---:|---:|
| 1:1 正样本 | 5 | `0.9052 s` | `0.9382 s` | `0.9655 s` |
| 1:1 负样本 | 5 | `0.8700 s` | `0.9125 s` | `0.9282 s` |
| 1:N 已知搜索 | 5 | `0.4536 s` | `0.4690 s` | `0.4980 s` |
| 1:N 未知搜索 | 6 | `0.4524 s` | `0.4759 s` | `0.4955 s` |
| `/api/images/analyze` | 1 | — | `0.4714 s` | — |

### F.4 内存

| 时间点 | Python 服务进程 RSS |
|---|---:|
| 启动完成后 | `511.5 MB` |
| 10 张注册完成后 | `524.7 MB` |
| 全部业务测试后 | `527.1 MB` |
| 重启完成后 | `511.3 MB` |

未进行长时间压力测试。

---

## G. 异常记录

### G.1 识别误接受（关键）

- 必测负样本：`Demo Person 002 query` vs `Demo Person 003 register_01`
  - similarity `0.983289`
  - threshold `0.966501`
  - `is_match=true`：**误接受**
- 扩展 40 对交叉检查：9 对误接受，分数 `0.966577` ～ `0.983289`。
- 原因判断：当前 5 个演示身份均为 LFW 中相似度较高的人脸，诊断性 LFW 平均阈值 `0.966501` 对该小集合的跨身份区分不足；本次未调整阈值、未改模型、未改业务代码。
- 影响：1:1 负样本验收为 **4/5**，不能判定 PASS。

### G.2 正样本边界

- 额外 `Demo Person 004 query` vs `register_02`：`0.965514`，低于阈值 `0.966501`，扩展 10 对正样本为 `9/10`。
- 必测 5 对 `query vs register_01` 为 `5/5`。

### G.3 Unknown 边界

- 6/6 正确 unknown。
- 最高分 `0.965585`，距阈值仅 `0.000916`，拒识边界较窄。
- 未发现未知身份被匹配为已知身份。

### G.4 无异常项

- 检测失败：无（21 张演示图均可用；异常空白图按预期 422）。
- 特征提取失败：无。
- NaN/Inf：无。
- 数据库写入失败：无。
- 数据库损坏：无；重启后 `integrity_check=ok`。
- C5 页面错误：无；浏览器控制台无错误。

### G.5 其他限制

- SQLite `source_label` 为上传临时文件名 `arcface_web_*.jpg`，不是 `register_01.jpg`；这是 C5 上传层既有行为，不影响身份关联。
- `/demo` 页面仍会显示 C6-A manifest 中的原始 LFW 身份名；C6-B 禁止修改 C6-A manifest，本次未改动。注册身份本身已使用 `Demo Person 001..005`。建议 C6-C 前把 manifest 展示名匿名化。

---

## H. Git 与保护检查

- 分支：`main`
- HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`（与测试前一致）
- 未执行任何 Git 写操作。
- 工作区仍保留 C5-R2～R7 与 C6-A 的未提交变更；测试未清理工作区。
- C2/C3/C4/C5 业务代码：未修改。
- `models/`、训练配置/数据、六个验证集：未修改。
- 正式 Checkpoint：未修改；SHA-256 仍为 `1fa3aa18…b8166d`。
- SCRFD：未修改；SHA-256 仍为 `5e4447f5…b8ea3a`。
- C6-A manifest：未修改；SHA-256 仍为 `4571700e…87fe6e`。
- `.vscode/settings.json`：未修改；SHA-256 `b48be4a0…89850cb`。
- 正式数据库：仓库内未发现正式数据库；测试库位于仓库外，未覆盖任何已有数据库。
- 仓库内新增数据库文件：无。
- 测试脚本、日志、结果 JSON、测试数据库均在仓库外临时目录。

C6-B 新增交付物：

```text
docs/reports/stage-c6-b-e2e-test-report.md
```

---

## I. 最终结论

**PARTIAL。**

### 已完成并通过的部分

- 正式 ArcFace Checkpoint 严格加载成功，512 维特征正常。
- SCRFD 加载成功，检测/五点对齐正常。
- 独立 C6-B SQLite 创建成功，初始 `0/0`。
- 5 个身份创建成功，10 张注册图片全部写入，`5/10` 数量一致。
- 1:1 正样本必测 `5/5` 通过。
- 1:N 已知身份 `5/5` 正确排名第 1。
- 未知身份 `6/6` 正确返回 unknown。
- 服务重启后 `5/10` 数据保留，查询结果与重启前一致。
- Web 页面身份列表和 1:N 搜索复核通过。
- 正式数据库、Checkpoint、C2–C5 代码、`.vscode` 均未修改。

### 未通过 / 需关注的部分

- 1:1 负样本必测 `4/5`，出现 1 次误接受（`0.983289 > 0.966501`）。
- 扩展 40 对交叉检查出现 9 次误接受，说明当前 5 身份集合在该诊断性阈值下区分度不足。
- 扩展正样本 `query vs register_02` 为 `9/10`，1 次低于阈值。
- Unknown 最高分距阈值仅 `0.000916`，拒识边界较窄。
- `/demo` 页面仍展示 C6-A 原始 LFW 身份名；注册身份已匿名，但 manifest 受保护未改。

因此，**核心业务链路可运行，但存在明确的识别误接受问题**，按任务定义判定为 **PARTIAL**，不能判定 PASS，也不是 FAIL（链路本身完整可执行）。

建议在 C6-C 前由成员 A 决定：

1. 接受当前演示集和阈值，在报告中明确 1:1 负样本存在误接受；或
2. 在 C6-C 使用区分度更高的演示身份，或在正式评估基础上重新确定演示阈值（本阶段未改阈值）；或
3. 给 `/demo` manifest 增加匿名展示名，避免原始 LFW 名称出现在演示页面。

**C6-B 已完成并停止；未进入 C6-C；未执行任何 Git 提交、推送或合并。**
