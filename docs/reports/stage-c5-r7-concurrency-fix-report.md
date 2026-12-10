# 阶段 C5-R7 报告：WebFaceService 关闭并发安全修复

> 分支：`main`
> 修改前 / 后 HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`（未 commit）
> 状态：R7-A / R7-B / R7-C 完成；**未 commit / push / merge**。

---

## 1. Git 状态

- 当前分支：`main`。
- 修改前 HEAD：`7aa2730`。
- 修改后 HEAD：`7aa2730`（未提交）。
- `.vscode/settings.json` 保持原样，未修改、未暂存。
- 工作区仍包含 C5（R2–R6）未提交变更；R7 只叠加服务层与测试修改。

### 修改文件

```text
app/services/face_service.py
tests/test_web_service.py
```

### 新增文件

```text
docs/reports/stage-c5-r7-concurrency-fix-report.md
```

---

## 2. 原竞争问题

原 `_controller_call()`：

```python
with self._lock:
    # 检查 closing / ready / controller
    controller = self._controller
    executor = self._executor
# 锁在这里已经释放
future = executor.submit(getattr(controller, method_name), ...)
return future.result()
```

竞争时序：

```text
业务线程：完成状态检查，释放锁
业务线程：准备 executor.submit(...)
关闭线程：获取锁，设置 closing
关闭线程：executor.submit(controller.close) -> 先进入单线程队列
业务线程：executor.submit(业务任务) -> 排在 controller.close 之后
结果：业务任务在 Controller 关闭后执行
```

`call()` 也存在相同的“检查与提交不在同一锁区间”问题。

---

## 3. 修复方案

### 3.1 原子提交

`_controller_call()` 与 `call()` 现在都在 `self._lock` 内完成：

1. 检查 `_closing` / `_closed`；
2. 检查 `status.ready` 与 `_controller`；
3. 获取 Controller 方法（`_controller_call`）；
4. 调用现有 `executor.submit()`；
5. 释放锁；
6. 锁外 `future.result()`。

```python
with self._lock:
    # checks...
    controller = self._controller
    executor = self._executor
    future = executor.submit(getattr(controller, method_name), *args, **kwargs)
return future.result()
```

### 3.2 锁范围

- `_lock` 保护：状态检查、`getattr`、`executor.submit()`。
- `future.result()` 在锁外；不会持锁等待任务完成。
- 关闭流程 `close()` 也必须先获得同一把锁，因此：
  - 若业务先获得锁：业务任务先提交，close 的 `controller.close()` 只能排在其后；
  - 若关闭先获得锁：业务请求看到 `_closing=True`，直接拒绝。

### 3.3 关闭顺序

```text
业务任务在锁内提交
      ↓
close() 获得锁，设置 _closing=True，拒绝新任务
      ↓
close() 将 controller.close() 放入同一单线程队列（排在已提交业务任务之后）
      ↓
等待已提交业务任务完成
      ↓
controller.close() 执行
      ↓
executor.shutdown(wait=True)
      ↓
_closed=True，事件通知其他 close() 调用者
```

### 3.4 重复关闭

新增 `self._close_complete = threading.Event()`：

- 第一个 `close()` 负责设置 closing、取出 executor/controller、提交 close、shutdown；
- 其他并发 `close()` 等待 `_close_complete`，不重复提交/关闭；
- 第一个 close 在 `finally` 中设置 `_closed` 与事件，保证即使 `controller.close()` 抛异常也能结束等待；
- `controller.close()` 只会被提交一次。

### 3.5 Executor 已关闭 / 初始化失败

- `executor is None`、`_closing`、`_closed` 都映射为 `NotConfiguredError`；
- 初始化失败时 `_controller=None`：`close()` 直接 shutdown executor，不访问 Controller；
- `start()` 与 `_initialize()` 增加 closing 检查，避免关闭期间发布 Controller；
- 未捕获 `AttributeError`，未修改 SQLite 线程策略，未新增 Executor。

---

## 4. 六项并发测试

`tests/test_web_service.py` 新增 6 项（共 11 项）：

1. `test_business_task_submitted_before_close_finishes`
   - 业务任务阻塞执行；
   - close 等待；
   - 放行后业务完成，最后才执行 Controller.close()。
2. `test_closing_rejects_new_tasks`
   - 关闭中的 Controller.close() 阻塞；
   - 新业务请求抛 `NotConfiguredError`，不进入 Executor。
3. `test_check_and_submit_are_atomic_under_close_race`
   - 使用 `TrackingLock` + 阻塞 `executor.submit` 复现“检查后、提交前关闭”的时序；
   - 断言 close 必须等待 `_lock`，任务顺序为 `business → close`；
   - 修复前语义会得到 `close → business`。
4. `test_multiple_close_calls_close_controller_once`
   - 8 个线程同时 close；
   - `close_calls == 1`，全部结束，最终 closed。
5. `test_business_call_after_close_is_controlled_error`
   - close 后 `list_identities()` / `call()` 抛 `NotConfiguredError`；
   - 不出现未处理 `RuntimeError`。
6. `test_initialization_failure_can_close_without_attribute_error`
   - 真实 `WebFaceService(None)` 初始化失败后 close；
   - 无 AttributeError，closed 状态正确，业务调用仍为 `NotConfiguredError`。

结果：

```text
python -m unittest tests.test_web_service -v
Ran 11 tests
OK
```

并发测试全部使用 `threading.Event` / `Barrier` / 锁竞争，不依赖 sleep 猜测执行顺序；
所有线程 join 均带超时。

---

## 5. 回归测试

### 5.1 服务层专项

```bash
python -m pytest tests/test_web_service.py tests/test_web_not_ready.py -q
```

```text
14 passed, 7 subtests passed
```

### 5.2 C5 Web 专项

```bash
python -m pytest \
  tests/test_web_api.py tests/test_web_demo.py tests/test_web_service.py \
  tests/test_web_static.py tests/test_web_not_ready.py -q
```

```text
46 passed, 7 subtests passed
```

### 5.3 完整 pytest

默认：

```text
630 passed, 24 skipped, 213 subtests passed
```

真实模型环境变量：

```text
637 passed, 17 skipped, 213 subtests passed
```

没有新增失败。

### 5.4 R6 功能保持

- LAN 图片无 Token -> 401；正确 Token -> 200；本机模式 -> 200。
- 初始化失败业务 API -> 503 `SERVICE_NOT_READY`；health -> 200 `degraded`。
- 上述由 `tests/test_web_demo.py`、`tests/test_web_not_ready.py` 和实际服务验证覆盖。

---

## 6. 实际服务启动 / 关闭

### 本机模式

```text
health = ok, model_loaded=True, database_loaded=True
GET /api/identities -> 200
CTRL_BREAK -> Application shutdown complete
```

### LAN 模式

```text
health = ok, mode=lan
GET /api/identities 无 Token -> 401
GET /api/identities 正确 Token -> 200
GET /demo-data/... 无 Token -> 401
GET /demo-data/... 正确 Token -> 404（认证通过，文件不存在）
CTRL_BREAK -> Application shutdown complete
```

### 初始化失败

```text
GET /api/health -> 200 degraded
GET /api/identities -> 503 SERVICE_NOT_READY
CTRL_BREAK -> Application shutdown complete
```

关闭后无监听端口、worker 线程或 SQLite 连接遗留。

---

## 7. 最终状态

- 上一轮复现的“业务任务在 Controller 关闭后执行”竞争：**已修复**。
- `Controller.close()` 在已提交业务任务之后执行：**是**。
- closing 后拒绝新任务：**是**。
- Controller 只关闭一次：**是**（8 线程测试）。
- 持锁等待 Future：**否**。
- 改动了 `app/services/face_service.py` 与 `tests/test_web_service.py`；
  未修改 C2/C3/C4、SQLite schema、前端、LAN 认证、`.vscode/`。
- 未发现新增死锁或资源泄漏；无未解决 R7 问题。
- **未 commit / push / merge；未进入 C6。**

**R7 完成，停止等待成员 A 复验。**
