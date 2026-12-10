# Stage C7-Git-A 只读审查报告

> 仓库：`<REPO_ROOT>`
> 远程：`https://github.com/R7141/ArcFace-Reproduction.git`
> 分支：`main`
> HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`
> 审查日期：2026-12-10
> 审查性质：只读；未执行任何 Git 写操作，未修改任何文件（除本报告）
> 最终结论：**BLOCKED**
>
> 后续提交处理：提交前已将 README/C6 历史报告中的本机绝对路径替换为占位符；本报告保留审查时的 BLOCKED 结论。

---

## 1. 审查时间与仓库状态

| 项目 | 结果 |
|---|---|
| 仓库根目录 | `<REPO_ROOT>` |
| 当前分支 | `main` |
| 完整 HEAD | `7aa27301fb3cb637787d3b5698d3cdf7c6d99a27` |
| 远程 | `origin https://github.com/R7141/ArcFace-Reproduction.git` |
| 与远程关系 | `## main...origin/main [ahead 2]`；`origin/main` 为 `334bb66` |
| 暂存文件 | 无（`git diff --cached --name-status` 为空） |
| 已跟踪修改/删除 | 11 个 |
| 未跟踪文件 | 79 个（含 `.vscode`、README、C5/C6/C7 文件） |
| 意外删除 | 有 6 个删除，但均为 C5 GUI 移除，见下文 |
| `git diff --check` | 退出码 `0`，仅有 LF/CRLF 提示 |
| `git diff --cached --check` | 退出码 `0` |

`origin/main` 与 HEAD 的差距：

```text
origin/main 334bb66
  -> 5b8399e
  -> 0bcf099
  -> 334bb66 (origin/main)
local:
  334bb66
  -> fa00a58
  -> 7aa2730 (HEAD)
```

本地领先 2 个既有提交；C7 系列尚未 commit。

---

## 2. 暂存、已修改、未跟踪文件清单

### 2.1 暂存文件

无。

### 2.2 已跟踪的修改/删除

| 文件 | 状态 | 阶段归属 | 允许提交 | 审查意见 |
|---|---|---|---|---|
| `.gitignore` | M | C5 + C6-A | 是 | demo 图片/本地 manifest、web 构建忽略；属于既有工程规则 |
| `app/__init__.py` | M | C5 | 是 | 包说明从 GUI 改为 Web/共享服务 |
| `app/__main__.py` | D | C5 | 是 | GUI 入口移除 |
| `app/controller.py` | M | C7 | 是 | 新增批量注册/删除身份；无模型/算法修改 |
| `app/errors.py` | M | C5 + C7 | 是 | logger 名称调整（C5）+ DuplicateIdentityError（C7） |
| `app/gui.py` | D | C5 | 是 | Tk GUI 移除 |
| `app/worker.py` | D | C5 | 是 | Tk worker 移除 |
| `docs/face-recognition-gui.md` | D | C5 | 是 | GUI 文档移除 |
| `feature_store/sqlite_store.py` | M | C7 | 是 | 新增单事务创建身份+特征；Schema 不变 |
| `tests/test_gui_smoke.py` | D | C5 | 是 | GUI 测试移除 |
| `tests/test_gui_worker.py` | D | C5 | 是 | GUI worker 测试移除 |

### 2.3 未跟踪文件（79 个）与阶段归属

以下为 `git ls-files --others --exclude-standard` 的完整列表；`NO` 表示不得作为当前内容提交，`YES` 表示可以作为候选，`COND` 表示需先脱敏/明确提交范围。

```text
.vscode/settings.json                                      local config; NO
README.md                                                  C6-C3 + C7; COND (contains local paths)
app/api/__init__.py                                        C5/C7 backend; YES
app/api/__main__.py                                        C5/C7 backend; YES
app/api/config.py                                          C5 backend; YES
app/api/dependencies.py                                    C5/C7 backend; YES
app/api/errors.py                                          C5/C7 backend; YES
app/api/main.py                                            C5/C7 backend; YES
app/api/routes/__init__.py                                 C5/C7 backend; YES
app/api/routes/demo.py                                     C5 demo API; YES
app/api/routes/feature_store.py                            C5 backend; YES
app/api/routes/health.py                                   C5 backend; YES
app/api/routes/identities.py                               C5 + C7 batch/delete; YES
app/api/routes/images.py                                   C5 backend; YES
app/api/routes/recognition.py                              C5 + C7 candidates; YES
app/api/routes/settings.py                                 C7 settings API; YES
app/api/routes/system.py                                   C5 backend; YES
app/api/schemas.py                                         C5 backend; YES
app/api/uploads.py                                         C5 backend; YES
app/services/__init__.py                                   C5/C7 services; YES
app/services/face_service.py                               C5 + C7 settings/batch/candidates; YES
app/services/recognition_settings.py                       C7 settings store; YES
demo_data/README.md                                        C5/C6-A demo doc; NO
demo_data/identities/person_a/.gitkeep                     C5 placeholder; NO
demo_data/identities/person_b/.gitkeep                     C5 placeholder; NO
demo_data/identities/person_c/.gitkeep                     C5 placeholder; NO
demo_data/manifest.example.json                            C5 demo example; NO
demo_data/unknown/person_d/.gitkeep                        C5 placeholder; NO
docs/reports/stage-c5-r2-web-backend-report.md             C5; YES
docs/reports/stage-c5-r3-web-frontend-report.md            C5; YES
docs/reports/stage-c5-r4-web-integration-report.md         C5; YES
docs/reports/stage-c5-r5-demo-data-report.md               C5; YES
docs/reports/stage-c5-r6-fix-report.md                     C5; YES
docs/reports/stage-c5-r7-concurrency-fix-report.md         C5; YES
docs/reports/stage-c6-a-lfw-demo-dataset-report.md         C6; COND (contains local paths)
docs/reports/stage-c6-b-e2e-test-report.md                 C6; COND (contains local paths)
docs/reports/stage-c6-b-r1-misclassification-diagnosis-report.md C6; COND (contains local paths)
docs/reports/stage-c6-b-r2-validation-report.md            C6; COND (contains local paths)
docs/reports/stage-c6-c2-local-demo-report.md              C6; COND (contains local paths)
docs/reports/stage-c6-c3-project-closure-report.md         C6; COND (contains local paths)
docs/reports/stage-c7-r1-manifest-test-isolation-report.md C7-R1; YES
docs/reports/stage-c7-r1-readonly-audit-report.md           C7-R1; YES
docs/reports/stage-c7-r2-readonly-audit-report.md           C7-R2; YES
docs/reports/stage-c7-r2-web-layout-search-optimization-report.md C7-R2; YES
docs/reports/stage-c7-readonly-audit-report.md              C7; YES
docs/reports/stage-c7-web-ui-refactor-report.md             C7; YES
docs/web-app.md                                            C5 + C7 doc; YES
requirements-web.txt                                       C5; YES
scripts/build_web.ps1                                      C5; YES
scripts/start_web.ps1                                      C5; YES
scripts/start_web_lan.ps1                                  C5; YES
tests/test_web_api.py                                      C5; YES
tests/test_web_api_real.py                                 C5; YES
tests/test_web_demo.py                                     C5 + C7-R1 isolation; YES
tests/test_web_not_ready.py                                C5; YES
tests/test_web_service.py                                  C5; YES
tests/test_web_static.py                                   C5; YES
web/index.html                                             C5/C7; YES
web/package-lock.json                                      C5; YES
web/package.json                                           C5; YES
web/src/App.vue                                            C5 + C7/C7-R2 nav; YES
web/src/api.ts                                             C5 + C7; YES
web/src/components/IdentityManager.vue                     C7; YES
web/src/components/ImagePicker.vue                         C5/C7; YES
web/src/env.d.ts                                           C5; YES
web/src/main.ts                                            C5; YES
web/src/router.ts                                          C5 + C7 routes; YES
web/src/style.css                                          C5 + C7/C7-R2; YES
web/src/types.ts                                           C5 + C7/C7-R2; YES
web/src/views/DemoView.vue                                 C5 legacy; YES (unused/dead)
web/src/views/DetectView.vue                               C5 legacy; YES (unused/dead)
web/src/views/HomeView.vue                                 C5 + C7; YES
web/src/views/IdentitiesView.vue                           C5 legacy; YES (unused/dead)
web/src/views/SearchView.vue                               C5 + C7/C7-R2; YES
web/src/views/SettingsView.vue                             C5 + C7; YES
web/src/views/VerifyView.vue                               C5 + C7; YES
web/tsconfig.json                                          C5; YES
web/tsconfig.node.json                                     C5; YES
web/vite.config.ts                                         C5; YES
```

未跟踪演示图片、`demo_data/manifest.json`、`web/dist/`、`web/node_modules/`、`local_models/` 等已被 `.gitignore` 忽略，未出现在上述列表。

---

## 3. C7 / C7-R1 / C7-R2 功能差异审查

### 3.1 C7 主体

核对结果：

- `web/src/router.ts` 只注册 `/`、`/verify`、`/search`、`/settings`；`/detect`、`/identities`、`/demo` 为 redirect。
- `web/src/App.vue` 导航四项：首页、1:1 人脸验证、1:N 身份搜索、设置；`:ellipsis=false`。
- `SettingsView` 包含识别参数、身份管理、系统信息、LAN Token。
- `IdentityManager` 支持多图预检、确认注册、错误状态、删除二次确认。
- `app/controller.py` 新增 `register_identity`：先对全部图片 `_extract`，再调用 store；不是逐张写库。
- `feature_store/sqlite_store.py` 新增 `create_identity_with_features`：单 SQLite 事务；Schema 未改。
- `app/api/routes/identities.py` 新增批量注册/删除；旧单图注册 API 保留。
- `app/services/recognition_settings.py` 使用 sidecar JSON；默认 `0.966501`；`WebFaceService.verify` 在有设置时使用持久化值。
- `app/api/routes/recognition.py` 新增 candidates；旧 `/recognition/search` 保留。

未发现与 C7 目标无关的模型/算法改动。

### 3.2 C7-R1

- `tests/test_web_demo.py` 的 `test_manifest_api` 使用 `tempfile.TemporaryDirectory()` + 自建临时 `manifest.json`。
- 使用 `patch.object(demo_route, "_DEMO_ROOT", root)` 局部注入。
- 断言临时来源、3 个 Temp 身份、unknown 内容和图片路径；临时目录自动清理。
- 未修改 `app/api/routes/demo.py`；生产优先级仍为 `manifest.json` 优先。
- 目标测试 `7 passed`；完整 pytest `630 passed, 24 skipped, 213 subtests`。

### 3.3 C7-R2

- `web/src/App.vue` 使用 `:ellipsis=false`；`style.css` 使用三列 grid 居中和响应式规则。
- `SearchView` 无独立搜索设置卡片、无 Top-K/阈值控件，结果全宽。
- `WebFaceService.search_candidates`：

```text
score >= 0.5 过滤
  -> 保持 FaceSearcher 降序
  -> [:20]
```

- `MAX_CANDIDATE_RESULTS = 20`；candidates 响应 `max_candidates=20`。
- 旧 `/api/recognition/search` 未改。
- 页面说明明确“排名第一不代表身份确认”。

未发现功能回退。

---

## 4. 文档完整性

| 报告 | 状态 | 备注 |
|---|---|---|
| `stage-c7-readonly-audit-report.md` | 存在 | 只读审查与最小方案 |
| `stage-c7-web-ui-refactor-report.md` | 存在 | C7 主体实现、测试、遗留 |
| `stage-c7-r1-readonly-audit-report.md` | 存在 | Manifest 隔离原因 |
| `stage-c7-r1-manifest-test-isolation-report.md` | 存在 | 7/0 + 630/24 结果 |
| `stage-c7-r2-readonly-audit-report.md` | 存在 | 导航/1:N 现状 |
| `stage-c7-r2-web-layout-search-optimization-report.md` | 存在 | 居中、布局、Top-20 |

报告之间测试数字的时间线：

- C7-R2 报告记录当时 `623 passed`（排除 demo）。
- C7-R1 随后修复 manifest fixture，记录完整 `630 passed`。
- 两者并不矛盾；C7-R1 是最新结果。

报告没有把模拟候选数量测试描述成真实大规模数据测试；C7-R2 明确说明 C6-C 只有 5 个身份，21/50/100 边界为模拟。

---

## 5. 敏感信息与本地路径检查

### 5.1 发现的个人/本机路径

以下未跟踪文档包含本机绝对路径或用户名：

```text
README.md:79
  ArcFace: <ARCFACE_FORMAL_RUN>/checkpoints/last.pt
README.md:113
  %LOCALAPPDATA%/ArcFace-Reproduction/c6-c-demo.sqlite3

docs/reports/stage-c6-a-lfw-demo-dataset-report.md
docs/reports/stage-c6-b-e2e-test-report.md
docs/reports/stage-c6-b-r1-misclassification-diagnosis-report.md
docs/reports/stage-c6-b-r2-validation-report.md
docs/reports/stage-c6-c2-local-demo-report.md
docs/reports/stage-c6-c3-project-closure-report.md
  多处 <USER_HOME>/...、<USER_HOME>/Desktop/机器学习/...、AppData/Local/Temp/...
```

C7/C7-R1/C7-R2 报告本身扫描未发现绝对个人路径。

### 5.2 Token / 密钥

- 未发现真实访问令牌、密码、API key 或 GitHub token。
- `scripts/start_web_lan.ps1` 仅包含运行时生成 GUID 的代码，没有硬编码 Token。
- 测试中的 `"secret-token"` 是测试字面量，不是生产 Token。
- `.vscode/settings.json` 只包含 Conda 包管理器设置，但仍属于本地配置，不得提交。

### 5.3 结论

- **C7 代码/测试/C7 报告本身没有发现本地敏感路径。**
- **README 与 C6 历史报告包含个人绝对路径，不能按当前内容直接公开提交。** 这是本阶段的主要阻塞项。

---

## 6. 保护文件哈希核验

| 文件 | SHA-256 / 结果 |
|---|---|
| 正式 Checkpoint | `1fa3aa18754f009c6be042839225b010ff4161d10ecb8d26803f9884e1b8166d`，匹配 |
| SCRFD | `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a`，匹配 |
| `.vscode/settings.json` | `b48be4a0808834c155006634c1f3e4c32f577ce9e52b30ee608372c4d89850cb`，未变 |
| `demo_data/manifest.json` | `4ef64a3b72af88f3c8b4eba05682984c9474fce1d52874e5dc9cad22f477b38c`，未变 |
| `manifest.example.json` | `4472a9a01cfb5d4b57b177b5a4e244a19f2b4d6706cd765816f7367f65061dff`，未变 |
| C6-C 数据库 | `15587feaecbed0e4eab7d87a03157424fb5b52c3bfb1eab5da17e5cbcde4f59c`；5 身份/10 特征；`integrity_check=ok`；外键无违规 |
| C6-B 原始数据库 | `c924d8ddc35a02291e5474b1a7f461a2825801a85b441e0f8dbc1e40230b74c7`，未变 |
| C6-A 21 张图片 | 21/21 SHA-256 匹配，无删除/替换 |
| 正式数据库 | 未发现/未打开/未修改 |
| `deploy/local/` | 不存在/未创建 |
| `docker-compose.override.yml` | 不存在/未创建 |

模型、数据库、演示数据均在保护状态。

---

## 7. Git 操作记录

本阶段只执行了只读命令：

```text
git rev-parse --show-toplevel
git branch --show-current
git rev-parse HEAD
git status --short
git status
git status -sb
git remote -v
git diff --name-status
git diff --stat
git diff --cached --name-status
git ls-files --others --exclude-standard
git diff --check
git diff --cached --check
git rev-list --left-right --count origin/main...HEAD
git log --oneline -5
```

未执行：

```text
git add / commit / push / merge / rebase / reset / clean / checkout / switch / stash
```

工作区、索引、分支均未改变。

---

## 8. 允许/不允许提交候选摘要

### 8.1 可作为 C7 提交候选（无本地敏感路径）

- `app/api/**`（C5 基底 + C7 新 API；作为整文件提交）
- `app/services/**`（C5 基底 + C7 设置/批量/候选）
- `app/controller.py`、`app/errors.py`、`feature_store/sqlite_store.py`
- `web/**`（C5 基底 + C7/C7-R2；包含旧视图源码，当前不路由）
- `tests/test_web_*.py`（含 C7-R1 的 `test_web_demo.py`）
- `requirements-web.txt`
- `scripts/build_web.ps1`、`start_web.ps1`、`start_web_lan.ps1`
- C5 报告（6 个）、C7/C7-R1/C7-R2 报告（6 个）
- `docs/web-app.md`
- `.gitignore` 的既有 C5/C6-A 规则

注意：`app/api/`、`app/services/`、`web/` 整个目录仍是未跟踪状态，C5 基底与 C7 修改无法用一次 `git add <file>` 只取 C7 diff；提交方案必须决定是否整体纳入 C5+C7 文件。

### 8.2 不允许按当前内容提交

- `.vscode/settings.json`：本地 IDE 配置，未跟踪，不得提交。
- `demo_data/` 下未跟踪的 README、`manifest.example.json`、`.gitkeep`：任务明确列为保护/不提交演示数据。
- `demo_data/manifest.json`、C6-A 图片、C6-C/C6-B 数据库：已在 `.gitignore`/仓库外，不得提交。
- `README.md`：C7 修改文件，但包含本机绝对路径；需脱敏或明确排除。
- C6 历史报告（6 个）：包含本机绝对路径；不是 C7 系列，当前不应按原样公开提交。
- `local_models/`、`web/dist/`、`web/node_modules/`、缓存/日志：忽略项，不得提交。

---

## 9. `git diff --check`

```text
git diff --check          -> exit 0；仅 LF/CRLF 提示
git diff --cached --check -> exit 0；无输出
```

没有空白错误；CRLF 提示是 Git 的正常换行提示。

---

## 10. 尚未解决的问题

1. **本地绝对路径阻塞**：`README.md` 与 6 个 C6 历史报告包含 `<USER_HOME>/...`、`<USER_HOME>/Desktop/...`。如果它们进入公共 GitHub，会暴露本机用户名/目录结构。需要成员 A 决定：脱敏后再提交，或明确排除这些历史文档。
2. **C7 代码与 C5 基底混合在未跟踪目录**：`app/api/`、`app/services/`、`web/` 整体未跟踪；提交方案需选择整体纳入（包含 C5 基底）或拆分，不能只按 C7 文件名简单提交。
3. **旧视图源码**：`web/src/views/DetectView.vue`、`IdentitiesView.vue`、`DemoView.vue` 不再路由/打包，但仍会被 `web/` 整体提交带入。是否保留为历史源码需在提交方案中明确。
4. **演示数据提交规则冲突**：`.gitignore` 注释/README 曾说明可提交 README/example/.gitkeep，但本任务书将 `demo_data/` 列为不提交保护对象；当前按任务书标记为不提交。
5. **C6 报告与 README 链接**：README 链接到 C6 报告；若排除 C6 报告，README 中链接会指向未提交文件。需要统一决定文档提交范围。

---

## 11. 最终结论

**BLOCKED。**

C7/C7-R1/C7-R2 的代码与 C7 报告本身未发现功能回退或敏感信息，目标测试与完整回归均通过；但当前工作区包含：

- 带本机绝对路径的 `README.md`；
- 带本机绝对路径的 6 个 C6 历史报告；
- 与 C5 基底混在一起的未跟踪目录；
- 任务书明确禁止提交的 `demo_data/` 和 `.vscode/settings.json`。

在这些文档脱敏/提交范围明确之前，不应进入提交阶段。建议成员 A 先决定：

1. 是否对 `README.md` 和 C6 报告脱敏；
2. 是否将 C6 报告 / 旧视图源码排除在 C7 提交之外；
3. 是否整体纳入 C5 基底（`app/api/`、`app/services/`、`web/`）作为 C7 提交的一部分。

**未执行任何 Git 写操作；工作区保持原样；C7-R2 已验收功能未改动。**
