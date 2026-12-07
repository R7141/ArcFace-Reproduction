# 阶段 C5-A 只读审查报告

> 阶段：C5-A（只读审查）
> 分支：`main`
> HEAD：`fa00a58db7861be5ea02d23eb6ff6a307c6cced6`
> C4 提交：`feat(recognition): add face verification and identity search`
> 工作区：`git status --short` 为空
> 结论：仓库无既有 GUI；使用 Python 标准库 Tkinter 实现，无需新增依赖，无需成员 A 额外审批。

---

## 1. C4 提交与基线

```text
C4 commit SHA: fa00a58db7861be5ea02d23eb6ff6a307c6cced6
short SHA:     fa00a58
message:       feat(recognition): add face verification and identity search
files:         15 files changed, 2296 insertions(+)
branch:        main
HEAD:          fa00a58
status:        clean
```

C5-A 开始时未创建任何 C5 文件。

---

## 2. 现有目录与 GUI 入口

仓库当前没有 GUI / Web 入口：

```text
app/      不存在
gui/      不存在
pyproject.toml / setup.py  不存在
```

现有入口均为 CLI 脚本：

```text
scripts/train.py
scripts/c3_demo.py
scripts/c4_demo.py
scripts/evaluate_verification.py
...
```

全仓库未发现 `tkinter`、`PyQt`、`PySide`、`wxPython`、`streamlit`、
`gradio`、`flask`、`fastapi` 等 GUI / Web 依赖。

---

## 3. 运行环境

| 项 | 值 |
|---|---|
| Python | `3.13.18` |
| 平台 | Windows（成员 A 本地） |
| Tkinter | `8.6`，`import tkinter` 与 `tkinter.Tk()` 均成功 |
| torch | `2.15.0+cpu` |
| onnxruntime | `1.32.0`，CPUExecutionProvider |
| CUDA | 本机不可用 |

依赖文件：

```text
requirements.txt        # torch/torchvision/numpy/pillow/scipy/sklearn/PyYAML/tqdm
requirements-face.txt   # onnxruntime + opencv-python
requirements-dev.txt    # pytest
```

**Tkinter 属于 Python 标准库，不需要新增 `requirements` 条目。**

---

## 4. 可复用 API

### 4.1 C2 检测与对齐

```python
from face_pipeline import FaceAlignmentPipeline

pipeline = FaceAlignmentPipeline(detector_model_path, providers=["CPUExecutionProvider"])
result = pipeline.process(image, face_selection="single")
# result.aligned_image: 112x112 RGB PIL
# result.bbox / landmarks / score / all_faces
```

异常：`NoFaceDetectedError`、`MultipleFacesDetectedError`、
`InvalidLandmarksError`、`ModelLoadError` 等。

### 4.2 C3 特征提取

```python
from inference import FaceRecognizer

recognizer = FaceRecognizer(checkpoint_path, detector_model_path, device="cpu")
result = recognizer.extract_from_image(image, face_selection="single")
# result.embedding (512,) float32
# result.aligned_image / bbox / landmarks / det_score
# result.checkpoint_meta: sha256 / format_version / extractor_version / epoch ...
```

`FaceRecognizer` 已封装 C2 检测对齐、冻结预处理、Checkpoint 加载和
`extract_features(normalize=True)`，GUI 不得重复实现。

### 4.3 C3 特征库

```python
from feature_store import SQLiteFeatureStore

store = SQLiteFeatureStore(database_path)
store.create_identity(name) -> identity_id
store.list_identities() -> list[Identity]
store.list_features(identity_id) -> list[StoredFeature]
store.add_feature(identity_id, embedding, checkpoint_sha256=..., extractor_version=...,
                  checkpoint_format_version=2, source_label=...) -> feature_id
store.delete_feature / delete_identity
store.close()
```

- 支持身份查看、创建身份、注册人脸样本。
- 删除 API 存在，但 C5 不提供删除界面，避免误删（记录为后续建议）。
- 不得修改 schema，不得绕过 API 拼 SQL。

### 4.4 C4 验证与检索

```python
from recognition import FaceVerifier, FaceSearcher

FaceVerifier(recognizer).verify_images(a, b, threshold=..., face_selection="single")
FaceSearcher(recognizer, store).search_image(
    image, top_k=..., threshold=..., skip_incompatible=False, face_selection="single"
)
```

返回 `VerificationResult` / `SearchResult`，包含相似度、状态、候选身份、
`skipped_incompatible` / `skip_reasons`、模型指纹等。

---

## 5. GUI 技术选型

**选择：Python 标准库 Tkinter + ttk。**

理由：

1. **零新增依赖**：Python 3.13 自带 Tkinter 8.6，已在本机验证可创建 Tk 根窗口。
2. **Windows 本地运行最简单**：无需安装 Qt / Web 框架 / 浏览器。
3. **不改变项目架构**：GUI 作为独立 `app/` 目录，通过公开 API 调用 C2/C3/C4。
4. **保留 CLI**：`scripts/c3_demo.py`、`scripts/c4_demo.py` 不受影响。
5. **可测试**：业务编排放在无 Tk 依赖的 controller 层，单元测试不依赖真实窗口。

未选择：

- PyQt/PySide：需要新增大依赖，安装体积和许可/打包复杂度更高。
- Web（Flask/Streamlit）：引入服务端/网络边界，不符合本地桌面演示目标。
- 其他 GUI 框架：均需新增依赖，无必要。

**无新增依赖，因此不存在需要成员 A 审批的技术选型事项。**

---

## 6. 路径配置方案

GUI 不硬编码任何本机绝对路径。配置页提供：

| 配置项 | 说明 |
|---|---|
| Checkpoint 路径 | 项目 v2 `.pt` 文件；只接受 `head_type=arcface` |
| SCRFD ONNX 路径 | C2 `det_500m.onnx` 等 KPS 模型 |
| SQLite 特征库路径 | 用户指定；不存在时由 C3 store 初始化 |
| 设备 | `cpu` 或 `cuda` / `cuda:N`；CUDA 不可用会明确报错 |

可选通过 `python -m app --config <json>` 预填路径；JSON 仅保存路径和 device，
不保存照片、embedding 或模型内容。

---

## 7. 错误处理与隐私

- GUI 捕获 `FacePipelineError`、`InferenceError`、`FeatureStoreError`、
  `RecognitionError`、`ConfigError` 等，转换为中文可读提示。
- 不把异常堆栈直接展示给用户；详细堆栈写入 `logs/gui.log`。
- 日志不包含照片内容或完整 embedding；只允许维度、范数、指纹前缀等摘要。
- 不自动扫描目录、不自动批量识别、不上传图片或特征到网络。
- 只有用户显式点击“注册人脸样本”才会写入 SQLite。
- C5 不提供删除入口，避免误删；不提供数据库文件编辑入口。

---

## 8. 测试计划

1. `tests/test_app_config.py`：配置读取、非法路径、JSON 往返。
2. `tests/test_app_controller.py`：配置/初始化、单图分析、1:1、1:N、
   身份列表/创建/注册、未配置/异常映射、关闭。
3. `tests/test_gui_smoke.py`：Tk 根窗口可创建时构造主界面；无显示环境 skip。
4. `tests/test_c5_integration.py`：mock 模型 + 临时 SQLite 的完整服务层链路；
   真实模型环境变量存在时执行真实图片 E2E。
5. 回归：C5、C4、C3、C2、全量测试；`python -m app --help` 启动/帮助检查。

真实模型 E2E 若执行，使用与本项目 C2/C3/C4 相同的本地授权样例；未执行时明确
标注“未执行”。

---

## 9. 需要成员 A 决策的事项

**无。**

Tkinter 为标准库、零新增依赖，GUI 位于独立 `app/` 目录，通过现有公开 API
调用 C2/C3/C4，不修改受保护模块。按任务书允许直接进入 C5-B。
