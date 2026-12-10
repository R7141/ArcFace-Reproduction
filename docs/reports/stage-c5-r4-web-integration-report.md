# 阶段 C5-R4 报告：前后端集成、启动方式与 Tkinter 清理

> 分支：`main`
> 基线：C4 `fa00a58`、C5-R1 `7aa2730`
> 状态：Web 集成、启动脚本、静态托管、Tkinter 清理完成；**未 commit / push / merge**。
> 本阶段只完成 C5 范围内工作，不进入 C6/C7。

---

## 1. 目标

1. Vue 生产构建产物由 FastAPI 托管；
2. `/api/*` 与 SPA fallback 正确隔离；
3. 本机 / 局域网启动脚本；
4. 真实 Uvicorn 启动与关闭验证；
5. 在 Web 主流程可用后清理 Tkinter GUI。

---

## 2. 静态托管实现

`app/api/main.py`：

- API routers 先注册；
- `web/dist/assets` 存在时挂载 `/assets` `StaticFiles`；
- 增加 SPA fallback `GET /{full_path:path}`：
  - `/api` / `/api/*` 未匹配时返回统一 JSON 404 `NOT_FOUND`，不返回 index.html；
  - 已存在的 dist 文件直接 `FileResponse`；
  - 其他路径返回 `index.html`，支持前端路由刷新；
  - 前端未构建时返回 503 `FRONTEND_NOT_BUILT`，提示运行
    `scripts/build_web.ps1`。
- `/docs` / `/openapi.json` 由 FastAPI 先注册，不被 fallback 遮蔽；
- `/demo-data/*` 由 demo asset router 提供，位于 fallback 之前。

验证：

```text
GET /            -> 200 text/html
GET /detect      -> 200 text/html（SPA 刷新）
GET /api/health  -> 200 application/json
GET /api/unknown -> 404 JSON {"code":"NOT_FOUND"}
GET /assets/...  -> 200 静态资源
```

---

## 3. 启动脚本

新增：

```text
scripts/build_web.ps1
scripts/start_web.ps1
scripts/start_web_lan.ps1
```

### 3.1 build_web.ps1

- 检查 npm；
- `npm ci`（有 lock）或 `npm install`；
- `npm run build`；
- 输出 `web/dist`。
- 已实际执行成功。

### 3.2 start_web.ps1

- 检查 `web/dist/index.html`；
- 检查 `ARCFACE_WEB_CONFIG` 或
  `ARCFACE_CHECKPOINT` / `ARCFACE_SCRFD_MODEL` / `ARCFACE_DATABASE`；
- 设置 `ARCFACE_WEB_MODE=local`；
- 绑定 `127.0.0.1:8000`；
- 打印本机访问地址；
- 使用 `CONDA_PREFIX` 下的 python（若存在）。

### 3.3 start_web_lan.ps1

- 检查前端构建与模型配置；
- 若未设置 `ARCFACE_WEB_TOKEN`，生成一次性随机令牌，仅在控制台显示；
- 设置 `ARCFACE_WEB_MODE=lan`；
- 通过 `Get-NetIPAddress` 获取局域网 IPv4；
- 显示 `http://<IP>:8000`、安全警告、防火墙提示；
- 绑定 `0.0.0.0:8000`；
- 不自动做端口转发、不自动以管理员运行、不把令牌写入应用日志。

PowerShell 5.1 对 UTF-8 无 BOM 中文脚本解析不稳定，三个脚本已保存为
**UTF-8 with BOM**；语法解析全部通过。

---

## 4. 真实 Uvicorn 启动/关闭验证

使用真实 Checkpoint、SCRFD 和临时 SQLite，启动：

```powershell
python -m app.api --host 127.0.0.1 --port 8765
```

实际结果：

```text
health = ok, model_loaded=True, database_loaded=True
GET / -> 200 text/html
system = local, model_loaded=True, embedding_dim=512
demo manifest groups = 3
```

通过 `CTRL_BREAK_EVENT` 停止，Uvicorn 日志：

```text
INFO: Shutting down
INFO: Waiting for application shutdown.
INFO: Application shutdown complete.
INFO: Finished server process
```

说明 FastAPI lifespan 关闭路径、Controller/SQLite close 与 executor shutdown
正常。退出码为 Ctrl-Break 对应值，不是崩溃。

另外通过 `TestClient` 和真实模型 API 测试验证了启动/关闭的自动化路径。

---

## 5. Tkinter GUI 清理

### 5.1 删除文件

```text
app/gui.py
app/__main__.py
app/worker.py
tests/test_gui_smoke.py
tests/test_gui_worker.py
docs/face-recognition-gui.md
```

删除原因：

- `app/gui.py`、`app/__main__.py`：纯 Tkinter 界面/旧入口；
- `app/worker.py`：仅 GUI 事件轮询使用；Web 服务使用
  `ThreadPoolExecutor(max_workers=1)`，不再引用；
- `tests/test_gui_smoke.py`、`tests/test_gui_worker.py`：仅测试 Tkinter/worker；
- `docs/face-recognition-gui.md`：Tkinter 专用旧文档，已由 `docs/web-app.md`
  取代。

### 5.2 保留文件

```text
app/controller.py   # Web 业务编排
app/config.py       # AppConfig
app/errors.py       # 异常/错误映射基础
app/worker.py       # 删除；Web 不再使用
app/api/            # Web 后端
app/services/       # 单线程服务层
```

`app/__init__.py` 已从“GUI package”改为应用包说明；`app/errors.py` 日志名从
`app.gui` 改为 `app`。

### 5.3 引用检查

删除后搜索 `app.gui`、`FaceRecognitionApp`、`app.worker`、`BackgroundWorker`、
`import tkinter`、`app.gui`：

```text
none
```

`python -m app` 旧入口已不存在；Web 入口为 `python -m app.api` 或
`scripts/start_web*.ps1`。

---

## 6. 测试结果

### 6.1 C5 剩余测试

```bash
python -m unittest tests.test_app_config tests.test_app_controller \
    tests.test_app_errors tests.test_c5_integration
```

`37 tests, OK (skipped=1)`（真实模型环境变量未设置时）。

### 6.2 Web/静态/演示数据

```bash
python -m unittest tests.test_web_service tests.test_web_api \
    tests.test_web_api_real tests.test_web_static tests.test_web_demo
```

默认：`35 tests, OK (skipped=1)`（真实模型测试跳过）。
设置真实模型环境变量后：全部通过。

### 6.3 全量

| 运行方式 | 运行 | 通过 | 跳过 | 失败 |
|---|---|---|---|---|
| 默认 | 637 | 616 | 21 | 0 |
| C2/C3/C4 真实模型环境变量 | 637 | 623 | 14 | 0 |

C2/C3/C4 回归未出现失败。

### 6.4 前端

```bash
cd web
npm run typecheck
npm run build
```

两者均通过；构建产物由 FastAPI 实际托管并浏览器验证。

### 6.5 浏览器

- 真实模型下访问首页、检测、1:1、1:N、身份管理、演示数据、设置；
- 页面刷新 `/detect` 正常；
- 1366×768 与 1920×1080 iframe 视口布局验证；
- 检测/验证/搜索/注册 UI 均获真实 API 结果。

---

## 7. 局域网访问

- 认证逻辑：LAN 模式除 `/api/health` 外都需要 Bearer / X-API-Token；
  已通过 TestClient 测试 401/200。
- 访问地址：`system/info` 使用请求的 `base_url`，不显示 `0.0.0.0`。
- 第二台真实设备访问：**未执行**（当前环境没有成员 B 的第二台电脑）；不得
  声称已通过，留给 C6。
- 不在普通日志输出令牌；`start_web_lan.ps1` 仅在控制台显示一次。

---

## 8. 已知问题

- 未实现重复注册检查。
- 未提供删除身份/样本界面。
- CUDA 未实机验证；默认 CPU。
- 前端完整 Element Plus 引入，主包约 1.04 MB（gzip ~344 KB）。
- 演示图片未提交；默认显示占位。
- 第二台局域网设备测试未执行。
- `httpx` TestClient 弃用警告（Starlette 1.10 建议 httpx2），功能正常。

---

## 9. Git 状态

大量 C5 文件未提交（R2/R3/R4/R5）；`.vscode/` 未修改、未提交；
`web/node_modules/`、`web/dist/`、`demo_data` 图片被 `.gitignore` 忽略。

**未 commit / push / merge；未进入 C6。**
