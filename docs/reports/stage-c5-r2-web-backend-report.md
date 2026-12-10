# 阶段 C5-R2 报告：Web 后端 API 与服务层

> 分支：`main`
> 基线 HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`（C5-R1）
> 状态：C5-R2 后端 API、服务层、测试与报告完成；**未 commit / push / merge；未进入 R3；未删除 Tkinter**。
> 本机 Checkpoint 绝对路径不写入报告；统一写作 `<LOCAL_CHECKPOINT_PATH>`。

---

## 1. 本阶段目标

将现有 C2～C4 算法、C3 SQLite 特征库和 C5 Controller/服务层封装为本地 Web 后端
HTTP API，供后续 Vue 前端使用。要求：

- 不复制核心算法；
- 不修改 C2～C4、模型、训练、数据管线、特征库 schema；
- 保证 SQLite 线程亲和性；
- 支持 CPU 推理；
- 保持 Tkinter GUI 不变，不提前删除；
- 不实现前端。

---

## 2. 审查过的现有模块

| 模块 | 现有接口 | 是否可复用 | 适配说明 |
|---|---|---|---|
| `app/controller.py` | `RecognitionController.configure / analyze_image / verify / search / list_identities / create_identity / register_face / close` | 是 | 由 `WebFaceService` 在单一服务线程中调用；未修改 Controller |
| C2 Detector | `SCRFDDetector.detect`，经 `FaceAlignmentPipeline` 调用 | 是 | 无修改 |
| C2 Aligner | `align_face` / `ARCFACE_112_TEMPLATE`，经 `FaceAlignmentPipeline` 调用 | 是 | 无修改 |
| C3 Feature Extractor | `FaceRecognizer.extract_from_image` | 是 | 无修改 |
| C3 Feature Store | `SQLiteFeatureStore` 身份/特征 CRUD | 是 | 无 schema 修改；默认 `check_same_thread=True` |
| C4 Recognition | `FaceVerifier` / `FaceSearcher` | 是 | 无修改 |
| C5 Worker | `app/worker.BackgroundWorker` | 部分 | GUI 事件轮询模型不适合 HTTP 请求/响应；改为 `ThreadPoolExecutor(max_workers=1)`，保持相同串行化与线程亲和性 |
| C5 Config/Errors | `AppConfig`、`ConfigError`、`NotConfiguredError` 等 | 是 | 复用 |
| Tkinter GUI | `app/gui.py` | 保留 | 未修改、未删除 |

---

## 3. 复用的模块与接口

```text
HTTP route
  -> app.services.WebFaceService
      -> ThreadPoolExecutor(max_workers=1)
          -> app.controller.RecognitionController
              -> C2 FaceAlignmentPipeline
              -> C3 FaceRecognizer
              -> C3 SQLiteFeatureStore
              -> C4 FaceVerifier / FaceSearcher
```

- 人脸检测、五点对齐、112×112 预处理、512 维特征、相似度、Top-K、unknown
  判定全部沿用现有实现。
- 未重新实现任何算法。
- 未修改正式 Checkpoint、模型结构、训练配置或数据库 schema。

---

## 4. 新增文件

```text
requirements-web.txt

app/api/__init__.py
app/api/__main__.py
app/api/config.py
app/api/dependencies.py
app/api/errors.py
app/api/main.py
app/api/schemas.py
app/api/uploads.py
app/api/routes/__init__.py
app/api/routes/health.py
app/api/routes/system.py
app/api/routes/images.py
app/api/routes/identities.py
app/api/routes/recognition.py
app/api/routes/feature_store.py

app/services/__init__.py
app/services/face_service.py

tests/test_web_service.py
tests/test_web_api.py
tests/test_web_api_real.py

docs/reports/stage-c5-r2-web-backend-report.md
```

## 5. 修改文件

**无。** 未修改 C2/C3/C4、`app/controller.py`、`app/gui.py`、`app/worker.py`、
`models/`、`training/`、`data_pipeline/`、`evaluation/`、`feature_store/`、
`recognition/`、`inference/`、`face_pipeline/`、`configs/`。

`requirements-web.txt` 为新增依赖文件，未修改 `requirements.txt` /
`requirements-face.txt` / `requirements-dev.txt`。

---

## 6. API 清单

所有成功响应：

```json
{"success": true, "data": {...}}
```

所有错误响应：

```json
{"success": false, "error": {"code": "ERROR_CODE", "message": "..."}}
```

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 服务/模型/数据库状态（公开） |
| GET | `/api/system/info` | 项目、版本、模式、设备、模型/数据库状态、访问地址、上传上限 |
| POST | `/api/images/analyze` | multipart `file`；检测、关键点、bbox、对齐图（base64 PNG） |
| GET | `/api/identities` | 身份列表与样本数 |
| POST | `/api/identities` | JSON `{"name": "..."}`；创建身份 |
| POST | `/api/identities/{identity_id}/register` | multipart `file`；注册人脸特征 |
| POST | `/api/recognition/verify` | multipart `image_a`、`image_b`，form `threshold`；1:1 验证 |
| POST | `/api/recognition/search` | multipart `image`，form `top_k`、`threshold`、`skip_incompatible`；1:N 检索 |
| GET | `/api/feature-store/stats` | 身份数、特征数、embedding 维度、归一化方式 |
| GET | `/docs` | FastAPI OpenAPI 文档（开发/内网使用） |

关键返回字段：

- analyze：`face_count`、`det_score`、`bbox`、`landmarks`、
  `aligned_image_base64`、`embedding_dim`、`embedding_norm`、Checkpoint 摘要。
- verify：`similarity`、`threshold`、`is_match`、Checkpoint/format/extractor。
- search：`status`、`matches`、`best_match`、`total_features`、
  `compatible_features`、`skipped_incompatible`、`skip_reasons`、`elapsed_ms`。
- register：`identity_id`、`feature_id`、`det_score`、`embedding_dim`、
  `embedding_norm`。

---

## 7. 线程安全实现

```text
FastAPI sync route (Starlette threadpool)
  -> WebFaceService.call()
      -> ThreadPoolExecutor(max_workers=1).submit(controller method)
          -> one persistent service thread
```

- Controller 的创建/`configure`、所有推理、SQLite 读取/写入、`close` 全部在同一
  service thread 执行。
- 不在每个 HTTP 请求中新建 SQLite 连接。
- 不设置 `check_same_thread=False`。
- 多请求并发到达时，HTTP 层可并发接收，但核心调用在单线程 executor 中串行。
- `WebFaceService.status()` / `start()` / `close()` 使用锁保护状态和任务提交。
- 专项测试 `tests/test_web_service.py`：
  - 多个任务线程 ID 相同；
  - 并发请求串行（最大并发 1）；
  - 真实 `SQLiteFeatureStore` 的 create/add/list/close 均在同一线程；
  - close 等待正在运行的任务；
  - 初始化失败返回 degraded 状态并拒绝业务调用。

---

## 8. 生命周期管理

`FastAPI` lifespan：

1. 创建 `WebFaceService`。
2. `start()`：创建单线程 executor，在线程内 `controller.configure()`；
   加载模型、创建 SQLite 连接。
3. 初始化失败：服务进入 degraded 状态，HTTP 服务仍可启动，`/api/health` 与
   `/api/system/info` 返回未就绪状态；业务 API 返回 503。详细异常写服务器日志，
   不返回浏览器。
4. 关闭：`service.close()` 在 service thread 调用 `controller.close()`，
   等待 executor 完成任务并 `shutdown(wait=True)`。
5. 未遗留非守护后台线程。

运行入口：

```bash
python -m app.api                 # 127.0.0.1:8000
python -m app.api --host 0.0.0.0  # LAN 模式（需 ARCFACE_WEB_TOKEN）
```

---

## 9. 上传安全

- 默认最大上传：**10 MiB**（`ARCFACE_WEB_MAX_UPLOAD_MB` 可配置，1～100 MiB）。
- 校验 `Content-Type`：仅 `image/jpeg`、`image/jpg`、`image/png`、
  `image/bmp`、`image/webp`。
- 使用 Pillow 实际解码/`verify()`，拒绝损坏图片。
- 像素上限 `40,000,000`，防止超大幅图片。
- 不信任用户文件名；临时文件使用随机名称，后缀由实际图片格式决定。
- 处理结束 `finally` 清理临时文件；写入失败也清理。
- 错误响应不包含本地绝对路径或 Python 堆栈。
- 不记录完整图片内容；不保存原图到数据库。

---

## 10. 测试结果

### 10.1 C5-R2 新增测试

```bash
python -m unittest tests.test_web_service tests.test_web_api tests.test_web_api_real
```

| 运行方式 | 运行 | 通过 | 跳过 | 失败 |
|---|---|---|---|---|
| 默认（无真实模型环境变量） | 27 | 26 | 1 | 0 |
| 设置真实模型环境变量 | 27 | 27 | 0 | 0 |

覆盖：健康/系统信息、图片分析、无效图片、超大上传、不支持 MIME、身份列表/创建/
注册、1:1、1:N、matched/unknown/no_compatible、错误映射、LAN 认证、CORS、
临时文件清理、服务初始化/关闭、并发排队、真实 SQLite 线程一致性、真实模型
HTTP 端到端。

### 10.2 现有回归

| 范围 | 运行 | 通过 | 跳过 | 失败 |
|---|---|---|---|---|
| C5（默认） | 49 | 48 | 1 | 0 |
| C4（默认） | 46 | 45 | 1 | 0 |
| C3（真实模型环境变量） | 56 | 56 | 0 | 0 |
| C2（真实模型环境变量） | 33 | 33 | 0 | 0 |
| 全量（默认） | 641 | 620 | 21 | 0 |
| 全量（C2/C3/C4 真实模型环境变量） | 641 | 627 | 14 | 0 |

无新增失败。

### 10.3 真实模型 E2E

`RealWebApiTest` 已执行并通过：

```text
health -> analyze -> create identity -> register -> list
-> stats -> search (matched) -> verify (is_match)
```

使用正式 Checkpoint、`local_models/det_500m.onnx` 和 NASA 公共领域样例；
临时 SQLite 数据库；aligned image 112×112；embedding 512 维；上传临时文件清理。
未重新训练，未重跑六个验证集。

### 10.4 依赖安装

新增 `requirements-web.txt`：

```text
fastapi>=0.115,<1
uvicorn>=0.30,<1
pydantic>=2.7,<3
python-multipart>=0.0.9
httpx>=0.27,<1
```

实测版本：FastAPI `0.165.2`、Uvicorn `0.56.0`、Pydantic `2.14.4`、
python-multipart `0.0.34`、httpx `0.29.0`、Starlette `1.10.0`。

安装说明：本机默认清华镜像对 FastAPI wheel 返回 403，改用官方 PyPI
`--index-url https://pypi.org/simple` 安装成功。未修改训练依赖。

---

## 11. 失败与未完成事项

- **未实现重复注册检查**：C3 store 未暴露按身份读取 embedding 的接口；R2
  未修改 C3 schema/核心代码。建议 R3 前明确策略（新增只读服务接口或使用
  近重复阈值），不得把候选相似度直接当身份确认。
- **未实现前端**：按要求留给 R3。
- **未删除 Tkinter**：按要求留给 R4。
- **局域网第二设备真实访问**：未执行；需 R4/C6 用第二台电脑验证。
- **删除身份/样本**：未提供 API；R2 范围未要求。
- **逐身份特征详情 API**：仅提供身份列表与统计，未暴露 embedding。
- TestClient 出现 Starlette `httpx` 弃用警告（建议 httpx2）；当前功能正常，
  不影响测试结果。
- 真实模型 E2E 使用单张公共领域样例，不代表完整数据集准确率。

---

## 12. Git 状态

```text
分支: main
HEAD: 7aa27301fb3cb637787d3b5698d3cdf7c6d99a27
git diff --stat: 空（全部为新增文件）

git status --short:
?? .vscode/                                  # 用户本地配置，未修改、未提交
?? app/api/
?? app/services/
?? requirements-web.txt
?? tests/test_web_api.py
?? tests/test_web_api_real.py
?? tests/test_web_service.py
?? docs/reports/stage-c5-r2-web-backend-report.md
```

未提交、未 push、未 merge。`.vscode/` 保持原样。

---

## 13. 是否可以进入 R3

**可以进入 R3，但需成员 A 验收本报告并明确授权。**

R2 已提供稳定 API、统一错误、线程安全服务层、上传安全、生命周期管理和真实
模型 HTTP 端到端验证。R3 前端可直接对接：

- `GET /api/system/info`
- `GET /api/health`
- `POST /api/images/analyze`
- `GET/POST /api/identities`
- `POST /api/identities/{id}/register`
- `POST /api/recognition/verify`
- `POST /api/recognition/search`
- `GET /api/feature-store/stats`

R3 开始前建议成员 A 确认：

1. 重复注册检查策略；
2. 前端开发时的 CORS 来源；
3. LAN 模式下是否启用 `/docs`；
4. 是否需要在 R3 增加“按身份查看特征摘要”的只读 API。

**C5-R2 完成。停止，等待验收；不进入 R3，不 commit / push / merge。**
