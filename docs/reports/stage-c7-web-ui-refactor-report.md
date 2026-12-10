# Stage C7 报告：ArcFace Web 端交互与页面结构优化

> 分支：`main`
> HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`（未 commit）
> 日期：2026-12-10
> 性质：Web 页面/交互重构 + 必要接口适配
> 最终结论：**PASS**（功能与验收项完成；保留既有模型识别局限）

---

## 1. 修改总结

### 1.1 前端

| 文件 | 变更 |
|---|---|
| `web/src/router.ts` | 只保留 `/`、`/verify`、`/search`、`/settings`；`/detect`→`/`、`/identities`→`/settings`、`/demo`→`/` 重定向 |
| `web/src/App.vue` | 主导航改为四项：首页、1:1 人脸验证、1:N 身份搜索、设置 |
| `web/src/views/HomeView.vue` | 移除人脸检测/身份管理/演示数据快捷入口；保留三项核心操作 |
| `web/src/views/VerifyView.vue` | 移除阈值输入；读取设置页阈值；保留双图验证与结果 |
| `web/src/views/SearchView.vue` | 移除 Top-K/阈值/跳过选项；调用候选搜索接口；展示全部 ≥0.5 候选 |
| `web/src/views/SettingsView.vue` | 重组为识别参数、身份管理、系统信息、LAN Token |
| `web/src/components/IdentityManager.vue` | 新增多图注册、预检状态、确认注册、删除二次确认 |
| `web/src/api.ts` / `types.ts` | 新增设置、批量注册、删除、候选搜索调用与类型 |
| `web/src/style.css` | 新增设置分组、注册照片卡片/状态样式 |
| `README.md`、`docs/web-app.md` | 更新页面结构、启动说明和阈值/限制说明 |

旧视图文件 `DetectView.vue`、`IdentitiesView.vue`、`DemoView.vue` **保留源码但不再注册路由**，也不会被打包进生产构建；这样保留了潜在复用价值，同时用户入口已移除。

### 1.2 后端

| 文件 | 变更 |
|---|---|
| `app/services/recognition_settings.py` | 新增：数据库同目录 sidecar JSON 保存 1:1 阈值；默认 0.966501；原子写入 |
| `app/services/__init__.py` | 导出设置存储 |
| `app/services/face_service.py` | 接收设置存储；验证时使用持久化阈值；新增批量注册/删除/候选搜索 |
| `app/controller.py` | 新增 `register_identity`（先全部预检，再原子写库）和 `delete_identity` |
| `feature_store/sqlite_store.py` | 新增 `create_identity_with_features` 单事务方法；Schema 不变 |
| `app/errors.py` / `app/api/errors.py` | 新增重复身份名称错误（409） |
| `app/api/routes/identities.py` | 新增 `POST /api/identities/register` 和 `DELETE /api/identities/{id}` |
| `app/api/routes/recognition.py` | 新增 `POST /api/recognition/candidates`（服务端全部候选、≥0.5 过滤） |
| `app/api/routes/settings.py` | 新增 `GET/PUT /api/settings/recognition` |
| `app/api/dependencies.py` / `app/api/main.py` | 注入设置存储与路由 |

保留原有 API：

- `POST /api/identities`
- `POST /api/identities/{id}/register`
- `POST /api/recognition/verify`
- `POST /api/recognition/search`
- `POST /api/images/analyze`
- Demo manifest/asset API

因此旧调用和现有测试不因新页面而被删除。

---

## 2. 最终页面结构

主导航只有四项：

1. **首页** `/`
2. **1:1 人脸验证** `/verify`
3. **1:N 身份搜索** `/search`
4. **设置** `/settings`

`/settings` 内部：

- **识别参数**：1:1 阈值、当前值、保存按钮、来源/限制说明。
- **身份管理**：
  - 已有身份列表/样本数；
  - 多图注册；
  - 自动检测/对齐/特征提取预检；
  - 用户确认后写入；
  - 删除身份（二次确认）。
- **系统信息**：模型、设备、维度、输入尺寸、SCRFD/ArcFace 加载状态、服务/数据库状态。
- **局域网访问令牌**：保留原有 LAN Token 能力（本机模式不需要）。

旧路由：

```text
/detect      -> /
/identities  -> /settings
/demo        -> /
```

旧路由不会触发注册/删除等数据修改。

---

## 3. 身份注册流程

最终流程：

```text
输入身份名称
  -> 上传一张或多张照片
  -> 每张照片调用 /api/images/analyze 预检
     -> SCRFD 检测
     -> 五点对齐
     -> 112×112 RGB
     -> ArcFace 512 维特征
  -> 展示每张照片的检测结果/失败原因
  -> 用户点击“确认注册”
  -> POST /api/identities/register
     -> 后端再次对全部照片执行检测/对齐/特征提取
     -> 全部成功后，在单一 SQLite 事务中创建身份 + 所有特征
     -> 任一失败则回滚，不产生身份/部分特征
  -> 返回身份 ID、特征 ID、检测分数、维度、norm
```

规则：

- 无人脸：`FACE_NOT_FOUND`，不允许注册。
- 多人脸：`MULTIPLE_FACES`，要求重新上传单人照片，不随意选择其中一人。
- 对齐/特征失败：保留错误信息，不写库。
- 重复身份名称：HTTP 409 `IDENTITY_NAME_EXISTS`。
- 用户取消：清空表单，不调用注册接口，不写库。
- 多张照片：支持；全部预检成功后确认，后端原子写入。

预检使用现有 `/api/images/analyze`，确认阶段重新推理用于保证写入特征与最终源图一致；会带来一次额外推理成本，但不改变模型逻辑。

---

## 4. 1:1 验证整改

- `/verify` 不再有阈值输入框、滑块或其他普通用户可修改控件。
- 阈值统一在 `设置 → 识别参数` 配置。
- 默认值：`0.966501`。
- 通过 `GET/PUT /api/settings/recognition` 读取/保存。
- 保存位置：数据库同目录 sidecar JSON（`<database>.settings.json`），不修改 SQLite Schema。
- 真实 `WebFaceService.verify` 在有设置存储时**使用持久化阈值覆盖请求中的旧 threshold 参数**；旧 API 仍保留必需 Form 字段以兼容现有调用/测试，但生产服务最终使用设置值。
- 前端每次验证前读取最新设置，验证结果显示实际使用的阈值。
- 刷新/服务重启后设置保留；已用临时数据库验证。

阈值说明保留：

> 0.966501 是正式 LFW 十折评估中逐折阈值的算术平均值，精确均值为 0.9665014982223511。正式评估没有发布单一全局部署阈值。该值在 C6-B/C6-C 中用于诊断性测试，但没有针对 SCRFD 重新检测和对齐的演示图片管线，以及 1:N/unknown 场景进行独立校准。

---

## 5. 1:N 搜索整改

- `/search` 不再有 Top-K 输入框、Top-K 滑块、阈值输入框或“跳过不兼容”控件。
- 新接口：`POST /api/recognition/candidates`，只接收查询图片。
- 服务端流程：
  - 对查询图执行检测/对齐/512 维特征；
  - 遍历全部身份特征，按身份取最高分；
  - 按分数降序排序；
  - 过滤 `score >= 0.5`；
  - 返回全部符合条件的候选，不受旧 Top-K 默认值限制。
- 0.5 是**候选展示下限**，不是 1:1 确认阈值，不是生产校准阈值，也不是身份确认。
- 页面明确显示：
  - “仅展示相似度不低于 0.5 的候选身份”；
  - “搜索结果为相似度排序，不代表系统已经确认查询者身份”。
- 空结果显示空状态，不虚构候选。
- 旧 `/api/recognition/search` 保留，供旧调用/测试使用；新页面使用 candidates。

---

## 6. 测试结果

### 6.1 后端回归

```bash
python -m pytest -q --ignore=tests/test_web_demo.py
```

```text
623 passed, 24 skipped, 213 subtests passed
```

```bash
python -m pytest tests/test_web_api_real.py -q
# ARCFACE_C3_CHECKPOINT / ARCFACE_SCRFD_MODEL / ARCFACE_C3_FACE_SAMPLE 已设置
```

```text
1 passed
```

`tests/test_web_demo.py` 单独运行：

```text
1 failed, 6 passed
```

失败项为 `DemoManifestTest.test_manifest_api`：测试硬编码期望 `manifest.example.json`，但本地存在
`demo_data/manifest.json`，因此 `source` 为 `manifest.json`。这是 C6-A 以来已存在的测试隔离问题，
不是 C7 引入的回归；本阶段未修改测试。

### 6.2 前端构建

```bash
cd web
npm run typecheck
npm run build
```

```text
vue-tsc --noEmit: PASS
vite build: PASS (1632 modules; 大 chunk 警告，不影响构建)
```

生产构建只包含四个页面：Home、Verify、Search、Settings；旧 Detect/Identities/Demo 视图不进入构建。

### 6.3 C7 新接口/流程检查（临时独立数据库）

使用临时 SQLite 和真实模型（不触碰 C6-C/C6-B/正式库）：

- 默认设置读取：`0.966501`。
- PUT 设置 `0.9` 后读取/重启后读取：`0.9`。
- 1:1 请求旧 threshold 参数为 `0.0`，实际响应 threshold 为 `0.9`（持久化覆盖）。
- 批量注册 2 张照片：创建 1 身份/2 特征，512 维、norm≈1。
- 再注册第二个身份：2 身份/4 特征。
- 重复身份名称：HTTP 409 `IDENTITY_NAME_EXISTS`。
- 多脸照片批量注册：HTTP 422 `MULTIPLE_FACES`，身份/特征数量不变。
- 无人脸批量注册：HTTP 422 `FACE_NOT_FOUND`，0 身份/0 特征（独立空库）。
- 候选搜索：返回全部匹配，分数降序且均 ≥0.5。
- 删除身份：HTTP 200，身份/特征同步减少。
- 候选过滤逻辑单元检查：`0.8、0.5、0.499` -> 仅返回 `0.8、0.5`；top_k 使用全部身份数。
- 设置值无效（2.0）：HTTP 422。

### 6.4 浏览器页面检查

- 主导航只有四项。
- `/identities`、`/demo` 旧地址重定向，无旧页面入口。
- `/verify` 只有文件上传控件，无阈值输入；显示当前阈值 `0.966501`。
- `/search` 只有文件上传控件，无 Top-K/阈值；实际搜索返回 5 个候选，分数降序且均 ≥0.5。
- `/settings` 显示识别参数、身份管理（5 个已有身份）、系统信息；无控制台错误。
- 注册预检 + 清空（取消）：检测成功但未写库，C6-C 数据库仍为 5 身份/10 特征。
- 临时 8001 服务上通过 UI 注册 `C7 UI Test`（1 特征），表格出现；UI 删除确认后表格清空。
- 临时 8001 设置页保存阈值 `0.9`，验证页显示 `0.900000`；设置持久化生效。

---

## 7. 数据安全检查

- C6-C 数据库未被 C7 写入：仍为 5 身份/10 特征，
  SHA-256 `15587fea…f59c`，`integrity_check=ok`，外键无违规。
- C6-B 原始数据库未修改：
  SHA-256 `c924d8dd…b74c7`。
- 正式数据库未打开/未修改（未发现/未配置）。
- C6-A 21 张图片 21/21 SHA-256 未变。
- `demo_data/manifest.json` 未修改（`4ef64a3b…77b38c`）。
- `manifest.example.json` 未修改（`4472a9a0…61dff`）。
- 正式 Checkpoint `1fa3aa18…b8166d`、SCRFD `5e4447f5…b8ea3a`、`.vscode/settings.json`
  `b48be4a0…89850cb` 均未变。
- 测试使用临时数据库（临时目录），未向 C6-C/C6-B/正式库注册或删除数据。

---

## 8. Git 状态

- 当前分支：`main`
- 修改前 HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`
- 修改后 HEAD：同一 HEAD（未 commit）
- 未执行 `git add / commit / push / merge / reset / clean`。
- `git diff --check` 退出码 `0`（仅有 LF/CRLF 提示）。
- 工作区保留 C5/C6/C7 的未提交和未跟踪文件。

C7 修改/新增的主要文件：

```text
app/controller.py
app/errors.py
feature_store/sqlite_store.py
app/services/recognition_settings.py
app/services/__init__.py
app/services/face_service.py
app/api/errors.py
app/api/dependencies.py
app/api/main.py
app/api/routes/identities.py
app/api/routes/recognition.py
app/api/routes/settings.py
web/src/router.ts
web/src/App.vue
web/src/views/HomeView.vue
web/src/views/VerifyView.vue
web/src/views/SearchView.vue
web/src/views/SettingsView.vue
web/src/components/IdentityManager.vue
web/src/api.ts
web/src/types.ts
web/src/style.css
README.md
docs/web-app.md
docs/reports/stage-c7-readonly-audit-report.md
docs/reports/stage-c7-web-ui-refactor-report.md
```

旧 `DetectView.vue`、`IdentitiesView.vue`、`DemoView.vue` 保留但不再路由/构建。

---

## 9. 遗留问题

1. **既有识别误判未改变**：C6-B/C6-C 的跨身份误接受、unknown 边界窄、阈值非生产校准等限制仍然存在；C7 不改变模型、阈值算法或识别核心。
2. **阈值设置存储位置**：使用数据库同目录 sidecar JSON，不改变 Schema；这是新增本地文件，随数据库路径变化，需注意备份。
3. **旧测试 fixture 失败**：`test_web_demo.py::test_manifest_api` 因本地 `manifest.json` 存在而失败（期望 example），C6-A 以来已存在；本阶段按规则未修改测试。
4. **旧视图源码保留**：`DetectView.vue`、`IdentitiesView.vue`、`DemoView.vue` 不再路由/打包，但文件仍在；如后续需要彻底删除，另行确认。
5. **注册预检与确认重复推理**：为保证最终写入特征与源图一致，确认阶段会再次检测/对齐/提取；小规模演示可接受，后续可考虑受控缓存。
6. **UI 自动化测试边界**：本次使用浏览器与临时 8001 服务完成注册/删除/设置流程；未引入 Playwright 等新依赖。

---

## 10. 结论

**C7 PASS。**

- 主导航四项完成；独立人脸检测/身份管理/演示数据入口已移除。
- 身份管理迁移到设置；注册自动检测/对齐/提取，确认后原子写库；删除有二次确认。
- 1:1 阈值统一由设置页持久化配置，验证页无输入；真实服务使用持久化阈值。
- 1:N 无 Top-K/阈值控件；服务端返回全部 ≥0.5 候选，按相似度排序，并明确候选不等于确认。
- 现有核心 API、C2–C5 识别流程、模型和数据库 Schema 保留；回归测试和前端构建通过。
- 保护文件与数据库未被破坏；未执行 Git 写操作。

等待成员 A 验收；不自行 commit、push 或进入新阶段。
