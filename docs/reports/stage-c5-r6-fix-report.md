# 阶段 C5-R6 修复报告：LAN 图片认证与服务初始化异常

> 分支：`main`
> 修改前 HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`
> 修改后 HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`（未 commit）
> 状态：R6-A / R6-B / R6-C 完成；**未 commit / push / merge**。

---

## 1. Git 状态

- 当前分支：`main`。
- 修改前 / 后 HEAD 均为 `7aa2730`（本阶段未创建提交）。
- `.vscode/settings.json` 为用户本地未跟踪文件，未修改、未加入暂存区。
- 工作区包含 C5（R2–R5）尚未提交的变更；R6 修改叠加在其中。
- 本阶段没有新增删除操作；Tkinter 删除是 R4 的既有变更。

### R6 修改文件

```text
app/api/main.py
app/services/face_service.py
web/src/api.ts
web/src/views/DemoView.vue
scripts/start_web_lan.ps1
tests/test_web_demo.py
docs/web-app.md
docs/reports/stage-c5-r5-demo-data-report.md
```

### R6 新增文件

```text
tests/test_web_not_ready.py
docs/reports/stage-c5-r6-fix-report.md
```

`web/dist/` 已重新构建，但属于 `.gitignore` 忽略的构建产物。

---

## 2. R6-A：LAN 演示图片认证

### 2.1 原因

`/api/demo/manifest` 已通过 `require_auth` 保护，但 `/demo-data/*` 由
`demo.asset_router` 单独挂载，未加认证依赖。LAN 模式下可直接访问演示图片，
绕过 Token。

### 2.2 修改方案

- `app/api/main.py`：

```python
app.include_router(demo.asset_router, dependencies=[Depends(require_auth)])
```

- 复用现有 `require_auth`（Bearer / X-API-Token），未新增认证机制。
- 本机模式 `require_auth` 直接放行，行为不变。
- 路径校验、`demo_data` 根目录限制、图片后缀限制、路径遍历拒绝逻辑保持。
- Token 只出现在 Authorization / X-API-Token 头，不写入 URL。

### 2.3 前端适配

浏览器原生 `<img>` 无法附加 Authorization 头，因此：

- `web/src/api.ts` 增加 `authorizedFetch()`，统一附加当前 Token。
- `fetchAsFile()` 改用 `authorizedFetch()`（用于检测/搜索/验证/注册）。
- 新增 `fetchAsObjectUrl()`：带 Token 获取图片 Blob，再生成 Object URL。
- `web/src/views/DemoView.vue`：
  - 加载 manifest 后，逐张通过 `fetchAsObjectUrl()` 获取受保护图片；
  - 使用 Object URL 渲染 `el-image`；
  - 失败时保持“图片未放置/无法显示”占位；
  - `onBeforeUnmount` 与重新加载时统一 `revokeObjectURL`，避免泄漏。
- 不再直接用 `<el-image :src="/demo-data/...">` 访问受保护资源。

### 2.4 R6-A 测试

新增/调整 `tests/test_web_demo.py`：

| 场景 | 结果 |
|---|---|
| LAN 无 Token 访问 demo manifest | 401 |
| LAN 正确 Token 访问 manifest | 200 |
| LAN 无 Token 访问图片 | 401 |
| LAN 错误 Token 访问图片 | 401 |
| LAN 正确 Bearer Token 访问图片 | 200 |
| LAN 正确 X-API-Token 访问图片 | 200 |
| 本机模式无 Token 访问图片 | 200 |
| 图片不存在（正确 Token） | 404 `DEMO_IMAGE_NOT_FOUND` |
| 路径遍历 | 404 |
| 非图片格式（README.md） | 404 |

浏览器实测：

- 本机模式：`/demo` 图片通过 Blob URL 正常显示，`naturalWidth=512`。
- LAN 模式无 Token：manifest 401，页面显示“缺少或无效的访问令牌”；直接 fetch
  图片 401。
- LAN 模式填写正确 Token 后刷新：manifest 200，图片以 Blob URL 正常显示；
  带 Token fetch 图片 200。

---

## 3. R6-B：服务初始化失败异常处理

### 3.1 原因

`WebFaceService` 的业务方法原写法：

```python
return self.call(self._controller.list_identities)
```

在 `call()` 执行前就访问了 `self._controller`。初始化失败时
`self._controller` 为 `None`，产生 `AttributeError`，未进入
`NotConfiguredError` / 503 路径。

### 3.2 修改方案

在 `app/services/face_service.py` 增加 `_controller_call()`：

1. 在锁内检查 `_closing` / `_closed` / `_status.ready` / `_controller is not None`；
2. 通过 `getattr(controller, method_name)` 在检查之后才访问方法；
3. 提交到现有单线程 `ThreadPoolExecutor(max_workers=1)`；
4. 未就绪时抛 `NotConfiguredError`。

所有业务方法改为：

```python
return self._controller_call("list_identities")
return self._controller_call("analyze_image", path)
...
```

未捕获 `AttributeError`，未修改 SQLite 线程策略，未新增 Controller/连接。

### 3.3 R6-B 测试

新增 `tests/test_web_not_ready.py`，使用**真实 `WebFaceService(None)`**，
通过 FastAPI lifespan 进入初始化失败状态：

| 接口 | 结果 |
|---|---|
| `POST /api/images/analyze` | 503 `SERVICE_NOT_READY` |
| `GET /api/identities` | 503 |
| `POST /api/identities` | 503 |
| `POST /api/identities/{id}/register` | 503 |
| `POST /api/recognition/verify` | 503 |
| `POST /api/recognition/search` | 503 |
| `GET /api/feature-store/stats` | 503 |
| `GET /api/health` | 200，`status=degraded` |

Health 响应不包含 Traceback、`C:\`、`A:/` 等敏感路径。
直接调用 `service.list_identities()` / `analyze_image()` / `feature_stats()`
均抛 `NotConfiguredError`，不再出现 `AttributeError`。

正常初始化场景由原有 Web API/Service 测试与真实模型 E2E 覆盖，未受影响。

---

## 4. R6-C：回归测试

### 4.1 指定后端测试

```bash
python -m pytest tests/test_web_api.py tests/test_web_demo.py \
  tests/test_web_service.py tests/test_web_static.py -q
```

```text
37 passed, 1 warning
```

### 4.2 完整 pytest

```bash
python -m pytest -q
```

```text
624 passed, 24 skipped, 213 subtests passed
```

### 4.3 unittest 完整回归

| 运行方式 | 运行 | 通过 | 跳过 | 失败 |
|---|---|---|---|---|
| 默认 | 643 | 622 | 21 | 0 |
| C2/C3/C4 真实模型环境变量 | 643 | 629 | 14 | 0 |

### 4.4 R6 专项

```bash
python -m unittest tests.test_web_service tests.test_web_api \
  tests.test_web_api_real tests.test_web_static tests.test_web_demo \
  tests.test_web_not_ready
```

| 运行方式 | 运行 | 通过 | 跳过 | 失败 |
|---|---|---|---|---|
| 默认 | 41 | 40 | 1 | 0 |
| 真实模型环境变量 | 41 | 41 | 0 | 0 |

### 4.5 前端

```bash
cd web
npm run typecheck
npm run build
```

两者均通过；构建产物 `web/dist` 已更新（未提交）。

### 4.6 本机 / LAN 启动脚本

实际执行 `scripts/start_web.ps1 -Port 8773`：

```text
health = ok, model_loaded=True, database_loaded=True, mode=local
GET / -> 200
```

实际执行 `scripts/start_web_lan.ps1 -Port 8774`：

```text
health = ok, mode=lan
GET /api/identities 无 Token -> 401
GET /api/identities 正确 Token -> 200
GET /demo-data/... 无 Token -> 401
GET /demo-data/... 正确 Token -> 404（文件不存在，说明认证已通过）
```

LAN 脚本已改为优先使用默认路由接口的 IPv4 地址，避免显示虚拟网卡地址。

服务关闭后无监听端口遗留；未发现残留 worker/SQLite 连接。

---

## 5. 前端浏览器验证

- 本机模式：演示图片通过受保护 fetch 获取 Blob 后正常显示；其他缺图显示占位。
- LAN 模式无 Token：manifest 401，页面显示可读错误；图片 fetch 401。
- LAN 模式填写正确 Token：manifest 200，图片显示；带 Token 请求 200。
- Object URL 在页面卸载/重新加载时释放。
- 构建前端时 `vue-tsc` 与 `vite build` 均通过。

---

## 6. 受保护范围

未修改：

- `models/`、训练代码/配置、Checkpoint、数据集、六验证集。
- C2 检测/对齐核心、C3 特征提取核心、C4 验证/搜索核心。
- SQLite schema、用户数据库、`.vscode/`。

---

## 7. 最终状态

- R6-A：**完成**。
- R6-B：**完成**。
- R6-C：**完成**。
- 已知问题：无新增阻塞项；R5 的演示图片仍需用户本地放置，LAN 第二设备真实访问
  仍留待最终验收/C6。
- 建议：进入 C5 最终复验；本阶段修改保留在工作区，未 commit / push / merge。
