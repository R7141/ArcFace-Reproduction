# 阶段 C5 GUI 技术设计

> 基于 C5-A 审查结论。
> GUI 框架：Python 标准库 **Tkinter 8.6**（ttk）。
> 新增依赖：**无**。
> 受保护模块不修改；GUI 仅通过 C2/C3/C4 公开 API 编排。

---

## 1. 目录结构

```text
app/
├── __init__.py
├── __main__.py       # python -m app [--config JSON]
├── config.py         # AppConfig、路径/设备校验、JSON 读写
├── errors.py         # 异常到中文提示的映射、日志辅助
├── controller.py     # 无 Tk 依赖的服务编排层
└── gui.py            # Tkinter 界面

tests/
├── test_app_config.py
├── test_app_controller.py
├── test_gui_smoke.py
└── test_c5_integration.py
```

GUI 分层：

```text
Tkinter widgets (app/gui.py)
    -> RecognitionController (app/controller.py)
        -> FaceRecognizer (C3)
        -> FaceVerifier / FaceSearcher (C4)
        -> SQLiteFeatureStore (C3)
```

`controller.py` 不导入 tkinter，便于纯单元测试。`gui.py` 只处理控件、预览、
文件选择、忙状态和结果展示。

---

## 2. 配置模型

`AppConfig`：

```python
@dataclass(frozen=True)
class AppConfig:
    checkpoint_path: str
    detector_path: str
    database_path: str
    device: str = "cpu"
```

校验：

- checkpoint/detector 必须是存在的文件。
- database_path 非空；父目录可创建；不能是已存在的目录。
- device 为 `cpu` 或 `cuda` / `cuda:N`；CUDA 可用性由 C3 `FaceRecognizer` 最终
  校验。
- `from_dict()` / `to_dict()` / `load_config()` / `save_config()` 支持可选 JSON；
  JSON 只含路径和 device，不含照片、embedding 或模型权重。

GUI 启动不自动读取配置；用户可手动填写，或通过 `--config` 预填。

---

## 3. 控制器 API

```python
class RecognitionController:
    def configure(config: AppConfig) -> SystemStatus
    def analyze_image(path) -> ImageAnalysis
    def verify(image_a, image_b, threshold) -> VerificationResult
    def search(image, top_k, threshold, skip_incompatible=False) -> SearchResult
    def list_identities() -> list[IdentitySummary]
    def create_identity(name) -> str
    def register_face(identity_id, image_path) -> RegistrationResult
    def close() -> None
```

- 未初始化时调用业务方法抛 `NotConfiguredError`。
- 输入路径在 controller 层先做存在性/文件类型检查；底层 API 仍保留最终校验。
- `analyze_image` 不返回完整 embedding，只返回：
  - 对齐图、bbox、landmarks、det_score；
  - embedding 维度、L2 norm；
  - Checkpoint SHA 前缀、format version、extractor version。
- `register_face` 内部使用 C3 `extract_from_image` 和 `store.add_feature`，
  保存 `checkpoint_sha256`、`checkpoint_format_version`、`extractor_version`。
- `list_identities` 对每个身份调用 `list_features` 统计样本数。
- 不实现删除：避免误删；文档记录为后续建议。
- `close()` 关闭 store 与 recognizer，可重复调用。

---

## 4. 页面布局与操作流程

主窗口使用 `ttk.Notebook`，包含五个页签：

### 4.1 系统配置

- Checkpoint 路径 + 浏览按钮
- SCRFD ONNX 路径 + 浏览按钮
- SQLite 数据库路径 + 浏览/新建按钮
- 设备下拉：`cpu` / `cuda`（本机只验证 CPU）
- “初始化 / 重新加载”按钮
- 状态标签
- Checkpoint 元数据摘要：format version、epoch、global_step、SHA 前缀、
  embedding dim、extractor version

初始化在后台线程执行，按钮禁用，完成后恢复；失败时显示可读错误。

### 4.2 单图识别

- 选择图片 + 原图预览
- “检测并提取特征”按钮
- 结果：
  - 检测状态 / 人脸数
  - 对齐图预览（C3 `aligned_image`）
  - det_score、bbox
  - embedding 维度、L2 norm
  - Checkpoint 指纹前缀、format version、extractor version
- 不显示完整 embedding。

### 4.3 1:1 人脸验证

- 图片 A / 图片 B 选择与预览
- 阈值输入（必填；提示“示例 0.42，非推荐值”）
- “验证”按钮
- 结果：similarity、threshold、is_match、模型/协议摘要
- 无脸、多脸、坏图、协议不兼容显示明确错误。

### 4.4 1:N 身份检索

- 查询图片选择与预览
- Top-K 输入（默认 5）
- 阈值输入（必填）
- “跳过不兼容特征”复选框
- “检索”按钮
- 结果：
  - status：matched / unknown / no_compatible_features
  - 兼容/总数、跳过数量与原因
  - Treeview：排名、identity_id、姓名、分数、样本数
  - best_match 仅在 matched 时显示
- 低分候选不显示为“已识别”。

### 4.5 特征库

- 身份 Treeview：identity_id、姓名、样本数
- “刷新”按钮
- 新建身份：姓名输入 + 按钮
- 注册人脸样本：选中身份 + 选择图片 + 按钮
- 写入成功/失败反馈
- 不提供删除和数据库编辑入口

---

## 5. 交互与线程

- 长耗时操作（初始化、特征提取、验证、检索、注册）在后台线程执行。
- 操作期间禁用相关按钮，避免并发推理/写库。
- UI 更新通过 `root.after(0, callback)` 回到 Tk 主线程。
- 用户取消文件选择时立即返回，不触发任何推理。
- 文件预览只读取用户选择的单个文件，不扫描目录。
- 输入校验在调用 controller 前完成；controller 和底层模块仍做最终校验。

---

## 6. 错误映射

`app/errors.py` 将异常映射为中文提示：

| 异常 | 提示方向 |
|---|---|
| `NoFaceDetectedError` | 未检测到人脸 |
| `MultipleFacesDetectedError` | 检测到多张人脸，请使用单人照片 |
| `ModelLoadError` / `CheckpointLoadError` | 模型/检测器加载失败 |
| `DeviceUnavailableError` | 设备不可用（CUDA 未启用等） |
| `CompatibilityError` | 模型/特征协议不兼容 |
| `ThresholdError` / `SearchError` | 阈值/Top-K 参数错误 |
| `FeatureStoreError` | 特征库打开/写入失败 |
| `UnidentifiedImageError` / `OSError` | 图片不存在或无法解码 |
| `ConfigError` / `NotConfiguredError` | 配置缺失或路径非法 |

详细堆栈写入 `logs/gui.log`；界面只显示简短原因。

---

## 7. 隐私与安全

- 不访问网络；不上传图片、embedding 或数据库。
- 不自动保存图片；预览仅在内存中。
- 只有“注册人脸样本”会写入 SQLite；不写照片。
- 日志不含照片内容、完整 embedding 或绝对路径列表。
- 特征库路径由用户显式指定；文档提示数据库属于敏感生物特征数据。
- GUI 不提供数据库文件编辑或删除入口。

---

## 8. 测试计划

| 测试 | 内容 |
|---|---|
| `test_app_config.py` | 有效/无效路径、空路径、device、JSON 往返 |
| `test_app_controller.py` | 初始化、未配置、单图分析、1:1、1:N、身份列表/创建/注册、异常传播、关闭 |
| `test_gui_smoke.py` | Tk 可用时构造主窗口与页签；无显示环境 skip；取消文件选择不触发推理 |
| `test_c5_integration.py` | mock recognizer + 临时 SQLite 的服务层完整链路；真实模型环境变量存在时执行真实 E2E |

回归：C5、C4、C3、C2、全量测试；`python -m app --help` 检查。

---

## 9. 实施顺序

1. `app/config.py`、`app/errors.py`
2. `app/controller.py`
3. `app/gui.py`、`app/__main__.py`
4. 测试
5. 文档与实施报告
6. 全量回归、真实模型演示（如可用）

---

## 10. 决策状态

- 技术选型：Tkinter（标准库），无新增依赖。
- 需要成员 A 审批的事项：**无**。
- 按任务书允许直接进入 C5-B。
