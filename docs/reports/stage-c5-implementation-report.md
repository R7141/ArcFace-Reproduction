# 阶段 C5 实施报告：人脸识别 GUI

> 分支：`main`
> C4 提交：`fa00a58db7861be5ea02d23eb6ff6a307c6cced6`
> C5 HEAD：`fa00a58`（C5 文件尚未提交）
> 状态：GUI 实现、测试与文档完成；**未 commit / push / merge**，等待成员 A 验收。
> 本机 Checkpoint 绝对路径统一写作 `<LOCAL_CHECKPOINT_PATH>`。

---

## 1. C4 独立提交

C5 开始前已按任务要求单独提交 C4：

```text
SHA:     fa00a58db7861be5ea02d23eb6ff6a307c6cced6
short:   fa00a58
message: feat(recognition): add face verification and identity search
files:   15 files changed, 2296 insertions(+)
```

提交文件与任务书 C4 清单完全一致；提交后工作区 clean；未 push / merge。

---

## 2. C5-A 审查结论

详见：

- `docs/reports/stage-c5-audit.md`
- `docs/reports/stage-c5-gui-technical-design.md`

结论：

- 仓库此前没有 GUI / Web 入口，也没有 GUI 依赖。
- 选择 **Python 标准库 Tkinter 8.6（ttk）**：零新增依赖、Windows 本地可直接运行、
  不改变现有架构。
- GUI 位于独立 `app/`，通过 C2/C3/C4 公开 API 编排，不修改受保护模块。
- 无需成员 A 额外审批。

---

## 3. 技术选型与依赖变化

| 项 | 结果 |
|---|---|
| GUI 框架 | Tkinter 8.6（标准库） |
| 新增依赖 | **无** |
| Python | 3.13.18 |
| 已验证设备 | CPU |
| CUDA | 本机不可用，未实机验证 |
| 原有 CLI | `scripts/c3_demo.py`、`scripts/c4_demo.py` 保留不变 |

---

## 4. 新增文件

| 文件 | 职责 |
|---|---|
| `app/__init__.py` | GUI 包 |
| `app/__main__.py` | `python -m app [--config JSON]` 入口 |
| `app/config.py` | `AppConfig`、路径/设备校验、JSON 读写 |
| `app/errors.py` | 异常到中文提示映射、日志 |
| `app/controller.py` | 无 Tk 依赖的服务编排层 |
| `app/gui.py` | Tkinter 界面、预览、忙状态、结果展示 |
| `tests/test_app_config.py` | 配置校验测试 |
| `tests/test_app_controller.py` | 控制器/服务层测试 |
| `tests/test_app_errors.py` | 错误映射测试 |
| `tests/test_gui_smoke.py` | Tk 主窗口/取消选择 smoke 测试 |
| `tests/test_c5_integration.py` | mock 集成 + 真实模型服务层 E2E |
| `docs/face-recognition-gui.md` | GUI 使用文档 |
| `docs/reports/stage-c5-audit.md` | C5-A 审查报告 |
| `docs/reports/stage-c5-gui-technical-design.md` | C5 技术设计 |
| `docs/reports/stage-c5-implementation-report.md` | 本报告 |

未修改任何既有文件；`git diff --stat` 为空。

---

## 5. 功能完成情况

| 功能 | 状态 | 说明 |
|---|---|---|
| 系统配置 | ✅ | Checkpoint / SCRFD / SQLite / device；初始化状态与元数据摘要 |
| 图片导入与预览 | ✅ | 单个文件选择；JPG/PNG/BMP/WebP；坏图提示；不扫描目录 |
| C2 检测/对齐 | ✅ | 通过 C3 `FaceRecognizer` 调用；展示对齐图与 bbox |
| C3 特征提取 | ✅ | 只展示维度、L2 norm、指纹前缀；不显示完整 embedding |
| 1:1 验证 | ✅ | 阈值必填；`similarity >= threshold`；协议不兼容拒绝 |
| 1:N 检索 | ✅ | Top-K、阈值、最多身份候选、样本数、状态 |
| unknown / no_compatible | ✅ | 状态 + 总数/兼容数/跳过数区分 |
| 兼容性跳过统计 | ✅ | `skipped_incompatible` + `skip_reasons` |
| 特征库查看 | ✅ | identity_id / 姓名 / 样本数 |
| 新建身份 | ✅ | 调用 C3 `create_identity` |
| 注册人脸样本 | ✅ | 调用 C3 `extract_from_image` + `add_feature` |
| 删除身份/样本 | ⛔ 未实现 | 避免误删；文档记录为后续建议 |
| 忙状态/防并发 | ✅ | 单一持久 worker 串行执行 + 按钮禁用 |
| 错误提示 | ✅ | 中文映射；堆栈仅写日志 |
| 隐私边界 | ✅ | 不联网、不存照片、仅显式注册写库 |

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

覆盖：配置路径/设备/JSON、未配置状态、初始化成功/失败与资源关闭、单图分析、
1:1 匹配/不匹配/异常、1:N matched/unknown/no_compatible/skip、身份列表/创建/
注册、错误映射、Tk 主窗口构造、取消文件选择不触发推理、worker 单线程/串行/
异常恢复/关闭拒绝新任务/真实 SQLite 线程归属、关闭等待与取消、mock + 临时
SQLite 重开稳定性。

### 6.2 C4 回归

```bash
python -m unittest tests.test_similarity tests.test_face_verifier \
    tests.test_face_searcher tests.test_c4_integration
```

| 运行方式 | 运行 | 通过 | 跳过 | 失败 |
|---|---|---|---|---|
| 默认 | 46 | 45 | 1 | 0 |
| 真实模型环境变量 | 46 | 46 | 0 | 0 |

### 6.3 C3 回归

```bash
python -m unittest tests.test_feature_store tests.test_inference_recognizer \
    tests.test_inference_feature_store_integration
```

真实模型环境变量：`56 tests, OK`。

### 6.4 C2 回归

```bash
python -m unittest tests.test_face_aligner tests.test_face_detector tests.test_face_pipeline
```

真实模型环境变量：`33 tests, OK`。

### 6.5 全量回归

```bash
python -m unittest discover -s tests -p "test_*.py"
```

| 运行方式 | 运行 | 通过 | 跳过 | 失败 |
|---|---|---|---|---|
| 默认 | 614 | 594 | 20 | 0 |
| 设置 C2/C3/C4 真实模型环境变量 | 614 | 600 | 14 | 0 |

除真实模型用例外，其余 skip 为项目原有跳过项；全量无失败。

### 6.7 C5-R1 线程生命周期修复

原问题：

- GUI 每次操作新建 daemon thread；`configure()` 在一个线程创建
  `SQLiteFeatureStore`，后续任务在其他线程使用同一连接，可能触发
  `sqlite3.ProgrammingError`。
- `_on_close()` 在 Tk 主线程直接 `controller.close()`，也可能跨线程关闭连接。

修复：

- 新增 `app/worker.py`：单一持久、非 daemon worker thread + FIFO 任务队列。
- 所有 Controller 调用（configure / analyze / verify / search / list /
  create / register / close）都提交到该 worker 串行执行。
- 结果通过队列回 Tk 主线程；Tk 控件只由主线程操作。
- 关闭时先拒绝新任务，把 close 任务排在已有任务之后；worker 内执行
  `controller.close()`，worker 退出后再销毁 root。
- SQLite 仍使用默认 `check_same_thread=True`，未修改 `feature_store/`。

详细报告：`docs/reports/stage-c5-r1-thread-lifecycle-report.md`。

### 6.6 GUI 启动检查

```bash
python -m app --help
```

输出 argparse 帮助，退出码 0。

另外执行了 Tk 事件循环启动检查：

```text
Tk root: OK
GUI launch/event loop OK; tabs = 5
```

（窗口使用 `withdraw()` 隐藏，300 ms 后自动关闭，不进行人工点击。）

---

## 7. 真实模型 E2E

**服务层真实 E2E 已执行。** 使用：

- Checkpoint：`<LOCAL_CHECKPOINT_PATH>/checkpoints/last.pt`（v2）
- 检测器：`local_models/det_500m.onnx`
- 样例：`astronaut.png`（NASA 公共领域，未提交仓库）

`RealC5IntegrationTest` 通过：

```text
configure -> analyze_image -> create_identity -> register_face
-> list_identities -> search (matched) -> verify (similarity≈1) -> close
```

GUI 的手动鼠标点击流程未在自动化环境中执行；但 GUI 已成功构造并进入/退出 Tk
事件循环，且所有按钮调用的 controller 方法均通过真实模型 E2E 验证。

未重新训练，未重跑六个验证集。

---

## 8. Git 状态（C5-R1 commit 前）

```text
分支: main
HEAD: fa00a58db7861be5ea02d23eb6ff6a307c6cced6

git status --short:
?? app/
?? docs/face-recognition-gui.md
?? docs/reports/stage-c5-audit.md
?? docs/reports/stage-c5-gui-technical-design.md
?? docs/reports/stage-c5-implementation-report.md
?? tests/test_app_config.py
?? tests/test_app_controller.py
?? tests/test_app_errors.py
?? tests/test_c5_integration.py
?? tests/test_gui_smoke.py
```

`git diff --stat`：空（全部为新增文件）。
无 `.db/.sqlite/.onnx/.pt/.pth/.ckpt/.npy/.npz` 等未跟踪文件；
未修改 `models/`、`training/`、`data_pipeline/`、`evaluation/`、
`face_pipeline/`、`inference/`、`feature_store/`、`recognition/`、`configs/`。

**未执行 C5 commit、push、merge。**

---

## 9. 完成标准对照

| 标准 | 状态 |
|---|---|
| C4 按清单独立 commit，未 push/merge | ✅ `fa00a58` |
| C5-A 审查与技术设计 | ✅ |
| GUI 可在本地启动 | ✅ `python -m app` / Tk 事件循环检查 |
| 图片导入与预览 | ✅ |
| C2 检测/对齐通过 GUI 调用 | ✅ |
| C3 特征提取通过 GUI 调用 | ✅ |
| C4 1:1 通过 GUI 调用 | ✅ |
| C4 1:N 通过 GUI 调用 | ✅ |
| 特征库查看；注册（API 支持） | ✅；删除未实现（有意） |
| 异常与空状态提示 | ✅ |
| C5/回归测试记录 | ✅ |
| 用户文档与报告 | ✅ |
| 未修改保护文件 | ✅ |
| 未执行 C5 commit/push/merge | ✅ |

---

## 10. 已知问题与后续建议

- 未提供删除身份/样本界面；如需要，应在后续阶段增加明确二次确认并复用
  `delete_identity` / `delete_feature`。
- 未实现摄像头、视频流、批量目录识别（不在 C5 范围）。
- CUDA 路径未实机验证；本机只验证 CPU。
- 没有实验校准的通用阈值；GUI 中的 `0.42` 只是示例。
- 1:N 为本地 SQLite 线性扫描，适合小规模特征库。
- GUI 为单进程桌面演示，不承诺多用户并发。
- GUI 手动点击流程需成员 A 在本地按使用文档验收；自动化环境只验证了构造、
  事件循环和服务层真实 E2E。

**结论：C5 完成标准满足；停止，等待成员 A 验收，不进入 C6。**
