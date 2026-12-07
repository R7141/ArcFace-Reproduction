# 阶段 C5-R1 报告：GUI 后台线程与 SQLite 生命周期修复

> 分支：`main`
> C4 commit：`fa00a58db7861be5ea02d23eb6ff6a307c6cced6`
> 状态：修复、测试、文档完成；**已按授权提交 C5；未 push / 未 merge / 未进入 C6**。
> Commit SHA：见 `git log -1 --format=%H`（本报告随该提交一起提交）。

---

## 1. 修复前问题

原 GUI 的 `_run_async()` 每次业务操作都新建一个 daemon thread：

```text
configure() 在 worker-1 创建 SQLiteFeatureStore
analyze/search/list/... 在 worker-2/3/... 使用同一个 SQLite connection
_on_close() 在 Tk main thread 直接 controller.close()
```

SQLite 默认 `check_same_thread=True`，因此跨线程使用/关闭连接可能触发
`sqlite3.ProgrammingError`；关闭时如果后台任务仍在执行，还存在资源生命周期
竞态。

未采用 `check_same_thread=False` 规避，也未修改 `feature_store/sqlite_store.py`。

---

## 2. 修复方案

新增 `app/worker.py`：

- `BackgroundWorker` 持有一个 **单一、持久、非 daemon** 工作线程。
- 任务通过 FIFO `queue.Queue` 提交，串行执行。
- 结果通过独立结果队列回传 `WorkerEvent`（success / error / closed）。
- worker 不调用任何 Tk API；Tk 主线程通过 `_poll_queue()` 轮询结果并更新控件。

`FaceRecognitionApp` 修改：

- 初始化时创建 `BackgroundWorker`。
- `_run_async(description, work, on_success)` 只把任务提交到 worker，
  不再创建新线程。
- 所有 Controller 调用都通过 worker：
  - `configure()`
  - `analyze_image()`
  - `verify()`
  - `search()`
  - `list_identities()`
  - `create_identity()`
  - `register_face()`
  - `close()`
- `SQLiteFeatureStore` 的创建、查询、写入、关闭全部发生在同一个 worker 线程。
- 业务任务期间 `_busy=True`，按钮禁用，避免并发。
- 结果回调只在 Tk 主线程执行；迟到结果在关闭过程中被丢弃，不弹出对话框。

---

## 3. 关闭生命周期

`_on_close()`：

1. 若已有任务运行，询问用户是否等待任务完成后关闭；用户取消则保持可用。
2. `_begin_close()` 设置 `closing` 标志，禁用按钮，状态栏显示“正在安全关闭...”。
3. 向 worker 队列追加 close 任务（FIFO，排在已有任务之后）。
4. worker 完成当前任务及之前已排队任务后，在 worker 线程调用
   `controller.close()`。
5. worker 发送 `closed` 事件并退出。
6. Tk 主线程收到 `closed` 后取消 `after` 轮询、短暂 `join` worker、销毁 root。
7. `controller.close()` 异常会被记录，但 worker 仍会退出并关闭窗口。
8. 关闭期间拒绝新任务；不通过 `join()` 永久阻塞事件循环。

`main()` 在 `root.mainloop()` 结束后调用 `app.shutdown()` 作为兜底。

---

## 4. SQLite 线程归属验证

新增 `tests/test_gui_worker.py::test_real_sqlite_operations_stay_on_worker_thread`：

- 使用真实 `SQLiteFeatureStore`，默认 `check_same_thread=True`。
- 通过 worker 依次提交任务：
  1. 创建 `SQLiteFeatureStore`、`create_identity()`
  2. `add_feature()`
  3. `list_identities()` / `list_features()`
  4. `close()`
- 每个任务记录 `threading.get_ident()`。
- 断言所有 ident 相同，且等于 worker 的 `thread_ident`。
- 未使用 fake store，未设置 `check_same_thread=False`。

该测试验证了多个 GUI 请求复用同一个 Controller/Store 时不会触发
`sqlite3.ProgrammingError`。

---

## 5. 新增/修改文件

修改：

```text
app/gui.py
tests/test_gui_smoke.py
docs/face-recognition-gui.md
docs/reports/stage-c5-implementation-report.md
```

新增：

```text
app/worker.py
tests/test_gui_worker.py
docs/reports/stage-c5-r1-thread-lifecycle-report.md
```

其余 C5 文件保持原状；未修改 C2/C3/C4 或受保护模块。

---

## 6. 测试结果

### 6.1 C5 新增测试

```bash
python -m unittest tests.test_app_config tests.test_app_controller \
    tests.test_app_errors tests.test_gui_smoke tests.test_gui_worker \
    tests.test_c5_integration
```

| 运行方式 | 运行 | 通过 | 跳过 | 失败 |
|---|---|---|---|---|
| 默认（未设真实模型环境变量） | 49 | 48 | 1 | 0 |
| 设置真实模型环境变量 | 49 | 49 | 0 | 0 |

### 6.2 Worker/SQLite 专项

```bash
python -m unittest tests.test_gui_worker
```

结果：6 tests, OK。

覆盖：

- 多个任务同一 worker thread、串行顺序；
- 业务异常回传后 worker 继续可用；
- 关闭等待正在运行的任务；
- 关闭 callable 抛异常仍退出；
- closing 后拒绝新任务；
- 真实 SQLite 创建/读取/写入/关闭同一线程。

### 6.3 GUI display 测试

```bash
python -m unittest tests.test_gui_smoke
```

结果：6 tests, OK。覆盖：

- 主窗口 5 个页签构造；
- 初始配置预填；
- 取消文件选择不触发推理；
- 关闭时 `controller.close()` 在 worker thread 执行；
- 任务执行中请求关闭：等待任务结束后关闭；
- 用户取消关闭：应用继续可用。

显示环境：本机 Tk 8.6 可用；若在无显示环境，测试会自动 skip 并报告原因。

### 6.4 回归

| 范围 | 运行 | 通过 | 跳过 | 失败 |
|---|---|---|---|---|
| C4（默认） | 46 | 45 | 1 | 0 |
| C4（真实模型环境变量） | 46 | 46 | 0 | 0 |
| C3（真实模型环境变量） | 56 | 56 | 0 | 0 |
| C2（真实模型环境变量） | 33 | 33 | 0 | 0 |
| 全量（默认） | 614 | 594 | 20 | 0 |
| 全量（C2/C3/C4 真实模型环境变量） | 614 | 600 | 14 | 0 |

无新增失败。skip 为真实模型用例或项目原有跳过项。

---

## 7. 真实模型 / GUI 执行情况

- 真实模型服务层 E2E：已执行并通过（`RealC5IntegrationTest`），
  包含 configure → analyze → create identity → register → list → search →
  verify → close。
- GUI 手动鼠标点击流程：自动化环境未执行。
- GUI 窗口构造与事件循环：已执行，`GUI launch/event loop OK; tabs = 5`。
- 安全关闭实测：`closed=True; worker_alive=False`。

未重新训练，未重跑六个验证集。

---

## 8. Commit

```text
message: fix(gui): serialize background work and close resources safely
```

提交文件：

```text
app/__init__.py
app/__main__.py
app/config.py
app/errors.py
app/controller.py
app/gui.py
app/worker.py
docs/face-recognition-gui.md
docs/reports/stage-c5-audit.md
docs/reports/stage-c5-gui-technical-design.md
docs/reports/stage-c5-implementation-report.md
docs/reports/stage-c5-r1-thread-lifecycle-report.md
tests/test_app_config.py
tests/test_app_controller.py
tests/test_app_errors.py
tests/test_gui_smoke.py
tests/test_c5_integration.py
tests/test_gui_worker.py
```

共 18 个文件。未提交模型权重、Checkpoint、数据库、图片、日志或缓存。

`app/worker.py` 是 C5-R1 必需的新增模块，已按任务书要求在本报告说明并在提交
清单中明确列出。

**Commit SHA：见 `git log -1 --format=%H`。**
**未 push、未 merge、未进入 C6。**

---

## 9. 最终 Git 状态

提交后预期：

```text
git status --short
（空）
```

实际结果以最终终端输出为准；见交付回复中的 `git rev-parse HEAD` 和
`git show --stat HEAD`。

---

## 10. 剩余限制

- GUI 手动点击流程仍需成员 A 在本地按 `docs/face-recognition-gui.md` 验收；
  自动化环境只验证构造、事件循环、关闭流程和服务层真实 E2E。
- 未提供删除身份/样本界面。
- 未实现摄像头/视频流/批量目录识别。
- CUDA 路径未实机验证。
- 阈值仍需用户按场景设置；`0.42` 只是示例。
- 1:N 为本地 SQLite 线性扫描，适合小规模特征库。
