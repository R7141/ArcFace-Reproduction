# Stage C7 只读审查报告：Web 交互与页面结构整改

> 分支：`main`
> HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`
> 审查性质：只读；本报告生成前未修改业务代码
> 审查日期：2026-12-10

---

## 1. 当前前端页面与路由

当前路由定义在 `web/src/router.ts`：

| 路由 | 页面组件 | 当前用途 |
|---|---|---|
| `/` | `HomeView.vue` | 首页/状态/常用功能 |
| `/detect` | `DetectView.vue` | 独立人脸检测/对齐 |
| `/identities` | `IdentitiesView.vue` | 独立身份管理/单图注册 |
| `/verify` | `VerifyView.vue` | 1:1 验证（含手输阈值） |
| `/search` | `SearchView.vue` | 1:N 搜索（含 Top-K/阈值） |
| `/demo` | `DemoView.vue` | 演示数据页面 |
| `/settings` | `SettingsView.vue` | 运行状态 + LAN Token |

主导航 `web/src/App.vue` 当前有 7 个入口：首页、人脸检测、身份管理、1:1 验证、1:N 搜索、演示数据、设置。

现有公共组件与状态：

- `web/src/components/ImagePicker.vue`：单图选择、预览、移除，使用 Element Plus `el-upload`。
- 各页面直接使用 `ElMessage` 提示成功/失败。
- `web/src/api.ts`：统一 `fetch` 封装、Token、错误转换为 `ApiError`。
- `web/src/types.ts`：API 数据类型。
- 首页“常用功能”按钮仍含 `/detect`、`/identities`、`/demo` 入口。

---

## 2. 当前后端 API 及职责

`app/api/main.py` 注册路由；除 `/api/health` 外均经过 `require_auth`（LAN 才校验 Token）。

| API | 职责 | 备注 |
|---|---|---|
| `GET /api/health` | 服务/模型/数据库状态 | 公开 |
| `GET /api/system/info` | 模型、设备、维度、访问地址 | |
| `GET /api/feature-store/stats` | 身份数/特征数/归一化 | |
| `POST /api/images/analyze` | 检测 + 五点对齐 + 512 维特征 | 单图；多脸报错 |
| `GET /api/identities` | 身份列表 + 样本数 | |
| `POST /api/identities` | 创建身份（仅名称） | |
| `POST /api/identities/{id}/register` | 单图注册：检测/对齐/特征/写库 | 单请求，逐条写入 |
| `POST /api/recognition/verify` | 1:1 验证 | `threshold` 为必需 Form 字段 |
| `POST /api/recognition/search` | 1:N 搜索 | `top_k` 默认 5，`threshold` 必需 |
| `GET /api/demo/manifest` | 演示清单 | 不再作为用户导航 |
| `/demo-data/*` | 演示图片静态资源 | 不删除 |

当前没有：

- 批量注册/原子注册接口。
- 身份删除 API。
- 识别设置读取/保存 API。
- “全部候选（>=0.5）”搜索 API。

---

## 3. 当前注册流程

现状：

```text
POST /api/identities  (仅创建身份)
  -> 单独选择一张图片
  -> POST /api/identities/{id}/register
     -> RecognitionController._extract
     -> FaceRecognizer.extract_from_image(face_selection="single")
     -> SCRFD 检测 + 五点对齐 + 512 维 L2 特征
     -> SQLiteFeatureStore.add_feature (单条写入)
```

问题：

- 身份创建与特征写入不是同一事务；如果注册失败，会留下 0 特征身份。
- 只能逐张注册；多张照片任意一张失败可能留下部分特征。
- 没有“预检/预览/用户确认”阶段；上传即写库。
- 没有批量注册和身份删除 API。

---

## 4. 当前人脸检测调用方式

- 独立页面 `/detect` 调用 `POST /api/images/analyze`，展示 bbox、5 点、对齐图、特征维度/范数。
- 注册接口不在前端调用 `/images/analyze`；它在后端 `RecognitionController._extract` 内部执行同样的检测/对齐/特征提取。
- `face_selection="single"`：
  - 无人脸 -> `NoFaceDetectedError` -> HTTP 422 `FACE_NOT_FOUND`。
  - 多脸 -> `MultipleFacesDetectedError` -> HTTP 422 `MULTIPLE_FACES`。
  - 对齐失败 -> 422 `INVALID_LANDMARKS`。
  - 特征异常 -> 相应错误映射。

因此，注册流程已经具备“单图单人脸”规则；需要把预检结果展示到注册界面，并在确认后原子写库。

---

## 5. 当前 1:1 与 1:N 处理流程

### 1:1

```text
POST /api/recognition/verify
  -> image_a / image_b 临时落盘
  -> FaceVerifier.verify_images
  -> 两张图分别检测/对齐/512 维特征
  -> 兼容性检查
  -> cosine_similarity
  -> is_match = similarity >= threshold
```

阈值由 Form 字段传入，前端 `/verify` 有文本框；无持久化配置。

### 1:N

```text
POST /api/recognition/search
  -> image 临时落盘
  -> FaceSearcher.search_image
  -> 查询图检测/对齐/特征
  -> 遍历 SQLite 特征，按身份取 max 分数
  -> 按分数降序
  -> 截取 top_k
  -> status = matched / unknown / no_compatible_features
```

`top_k` 由前端输入（默认 5），后端 Form 默认 5；`threshold` 必需。当前没有“全部候选 >= 0.5”接口。

---

## 6. 当前阈值配置方式

- 1:1 与 1:N 都由调用者显式传入 `threshold`。
- 前端示例 `0.42` 只是占位值；C6-C 使用 `0.966501`。
- 无设置读取/保存 API。
- 当前 SettingsView 只有运行状态和 LAN Token，不包含识别参数。
- 现有 `WebFaceService.verify` 将 threshold 直接传给 controller；没有持久化阈值覆盖逻辑。

---

## 7. 当前 Top-K 实现方式

- 前端 `SearchView.vue`：`el-input-number v-model="topK"`，默认 5。
- 后端 `recognition.py`：`top_k: int = Form(5)`。
- `FaceSearcher.search_image`：`matches = candidates[:top_k]`。
- 结果仅返回前 K 个身份；不支持“全部候选 >= 0.5”。

---

## 8. 当前设置持久化方式

- LAN Token：前端 `localStorage`（`arcface_api_token`），仅用于 Authorization。
- 模型/数据库/设备：环境变量或启动 JSON 配置，不是 Web 可编辑设置。
- 识别阈值：无持久化；每次请求由前端输入。
- 没有 `app_settings` 表；SQLite Schema 只有 `identities`、`face_features`。

---

## 9. 数据库结构（只读）

`feature_store/sqlite_store.py`，schema version 1：

```text
identities(
  identity_id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
)

face_features(
  feature_id TEXT PRIMARY KEY,
  identity_id TEXT NOT NULL REFERENCES identities(identity_id) ON DELETE CASCADE,
  embedding BLOB NOT NULL CHECK (length(embedding)=2048),
  embedding_dim INTEGER NOT NULL CHECK (embedding_dim=512),
  normalization TEXT NOT NULL CHECK (normalization='l2'),
  checkpoint_sha256 TEXT NOT NULL,
  checkpoint_format_version INTEGER NOT NULL CHECK (checkpoint_format_version=2),
  extractor_version TEXT NOT NULL,
  created_at TEXT NOT NULL,
  source_label TEXT
)
```

已有 `delete_identity` 会通过外键级联删除特征；但 controller/API 尚未暴露删除；批量写入没有单事务方法。

---

## 10. 拟修改文件清单

### 后端

- `app/services/recognition_settings.py`（新增）：阈值 JSON 持久化。
- `app/services/__init__.py`：导出设置存储。
- `app/services/face_service.py`：可选设置存储；持久化阈值覆盖；批量注册/删除/候选搜索方法。
- `app/controller.py`：批量注册（先全部提取，再原子写库）、删除身份。
- `feature_store/sqlite_store.py`：新增“创建身份 + 多条特征”单事务方法；Schema 不变。
- `app/errors.py` / `app/api/errors.py`：重复身份名称错误映射。
- `app/api/routes/identities.py`：批量注册、删除身份。
- `app/api/routes/recognition.py`：全部候选搜索（服务端 >=0.5 过滤）。
- `app/api/routes/settings.py`（新增）：读取/保存 1:1 阈值。
- `app/api/dependencies.py`、`app/api/main.py`：注入设置存储/路由。

### 前端

- `web/src/router.ts`：只保留四个路由；旧路由重定向。
- `web/src/App.vue`：主导航四项。
- `web/src/views/HomeView.vue`：移除旧入口按钮。
- `web/src/views/VerifyView.vue`：移除阈值输入，读取设置。
- `web/src/views/SearchView.vue`：移除 Top-K/阈值，使用候选接口。
- `web/src/views/SettingsView.vue`：识别参数 + 身份管理 + 系统信息。
- `web/src/components/IdentityManager.vue`（新增）：多图注册、预检、确认、删除。
- `web/src/api.ts`、`web/src/types.ts`：新 API 类型/调用。
- `web/src/style.css`：注册/上传状态样式（最小增量）。

### 保留不动

- `web/src/views/DetectView.vue`、`IdentitiesView.vue`、`DemoView.vue` 不再注册路由；保留文件以免误删业务实现和演示页面源码。旧路由重定向，不进入导航。
- `demo_data/`、manifest、演示图片、后端 demo API 保留。
- C2–C5 核心算法、模型、训练/评估、数据库 Schema、正式数据库全部不动。

---

## 11. 兼容性问题与处理

| 风险 | 处理 |
|---|---|
| 现有 `/api/recognition/verify` 要求 threshold | 保留必需 Form 字段，旧调用/测试不破；真实服务在有持久化设置时用设置阈值覆盖，前端不再显示输入框 |
| 现有 `/api/recognition/search` Top-K 语义 | 保留旧接口与测试；新增 `/api/recognition/candidates` 仅用于新页面，服务端返回全部 >=0.5 |
| 现有单图注册接口 | 保留；新增批量注册接口，前端使用新接口 |
| 身份创建与特征写入原子性 | 新 `create_identity_with_features` 使用同一 SQLite 事务；失败回滚 |
| 设置持久化 | 使用数据库同目录 sidecar JSON，不改 Schema；服务重启后读取 |
| 旧路由 | `/detect` -> `/`、`/identities` -> `/settings`、`/demo` -> `/` 重定向；不修改数据 |
| 演示 API | 保留后端；仅移除前端导航/页面路由 |

---

## 12. 建议的最小修改方案

1. 新增 sidecar JSON 设置存储，默认 `0.966501`，仅保存 1:1 阈值。
2. 新增 `GET/PUT /api/settings/recognition`，后端校验 [-1,1]。
3. 真实 `WebFaceService.verify` 在有设置存储时使用持久化阈值；旧测试通过注入无存储服务保持原语义。
4. 新增批量注册接口：先对全部图片检测/对齐/提取，再在单一 SQLite 事务创建身份和特征；新增删除身份接口。
5. 前端 Settings 内嵌身份管理；注册前用 `/images/analyze` 展示预检结果，确认后调用批量注册。
6. 新增候选搜索接口：服务端取全部身份、按分数降序、过滤 `>=0.5`，不受 Top-K 限制。
7. 主导航四项；旧路由重定向；验证/搜索页面移除普通用户参数控件。
8. 保留所有旧 API、旧测试与底层算法；前端构建后运行现有测试和新增端到端检查。

---

**审查结论：现状支持最小改造，无需修改模型/数据库 Schema/正式数据。进入实施阶段。**
