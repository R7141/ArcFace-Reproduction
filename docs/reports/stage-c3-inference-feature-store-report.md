# 阶段 C3 报告：ArcFace 推理封装与人脸特征库

> 分支：`main`
> 基线 HEAD：`8c17a5e09e4fd45b440bada325c6f9875fc946f5`
> 状态：实现、测试与文档完成；C3 主体未提交；C3-R1 已按授权 commit 一次，未 push / merge；等待成员 A 审查。
> 说明：本报告隐藏本机 Checkpoint 绝对路径，统一写作 `<LOCAL_CHECKPOINT_PATH>`。

---

## 1. C3-A 审查结论与 Checkpoint 元数据

C3-A 详细审查见 `docs/reports/stage-c3-audit.md`。结论：

- 正式训练 Checkpoint 存在，为项目 **v2** 格式，现有
  `evaluation.verification.load_model_from_checkpoint()` 可成功加载。
- C2 `FaceAlignmentPipeline`、`build_transform()`、
  `extract_features(normalize=True)` 与 C3 假设一致。
- 未发现需要修改受保护模块的情况。

权威 Checkpoint（`last.pt`，路径隐去）：

| 项 | 值 |
|---|---|
| 本地位置 | `<LOCAL_CHECKPOINT_PATH>/checkpoints/last.pt` |
| 大小 | `135,175,819` 字节 |
| SHA-256 | `1fa3aa18754f009c6be042839225b010ff4161d10ecb8d26803f9884e1b8166d` |
| `format_version` | `2` |
| `epoch` | `10` |
| `global_step` | `76650` |
| `samples_seen` | `4905600` |
| `head_type` | `arcface` |
| `num_classes` | `10572` |
| `embedding_dim` | `512` |
| `scale` / `margin` | `64.0` / `0.5` |

实机确认：`load_model_from_checkpoint(..., device="cpu")` 成功，模型
`training=False`，`embedding_dim=512`。

---

## 2. 新增 / 修改文件

### 2.1 新增

| 文件 | 职责 |
|---|---|
| `inference/__init__.py` | 导出推理 API 与异常 |
| `inference/exceptions.py` | `InferenceError`、`CheckpointLoadError`、`ModelContractError`、`DeviceUnavailableError`、`EmbeddingValidationError` |
| `inference/recognizer.py` | `FaceRecognizer`、`CheckpointMeta`、`RecognitionResult`；复用现有 Checkpoint 加载器、C2 对齐与冻结预处理 |
| `feature_store/__init__.py` | 导出特征库 API |
| `feature_store/sqlite_store.py` | `SQLiteFeatureStore`、`Identity`、`StoredFeature`、schema v1、CRUD、校验、事务 |
| `scripts/c3_demo.py` | 最小可运行示例（真实模式 + `--synthetic`） |
| `tests/test_inference_recognizer.py` | 推理封装单元测试 |
| `tests/test_feature_store.py` | 特征库单元测试 |
| `tests/test_inference_feature_store_integration.py` | 组合测试 + 真实模型端到端（环境变量控制） |
| `docs/inference-and-feature-store.md` | API、依赖、Checkpoint、设备、schema、示例、隐私说明 |
| `docs/reports/stage-c3-audit.md` | C3-A 只读审查报告 |
| `docs/reports/stage-c3-inference-feature-store-report.md` | 本报告 |

### 2.2 修改

| 文件 | 变更 |
|---|---|
| `.gitignore` | 仅追加 9 行：`*.db`、`*.db-*`、`*.sqlite`、`*.sqlite3`、`*.sqlite-*`、`*.npy`、`*.npz` 及注释 |

未修改 `models/`、`training/`、`data_pipeline/`、`evaluation/`。

---

## 3. `FaceRecognizer` API

### 3.1 冻结签名

```python
FaceRecognizer(
    checkpoint_path: str | Path | None = None,
    detector_model_path: str | Path | None = None,
    device: str | torch.device = "cpu",
    *,
    model: Any | None = None,              # 测试注入
    checkpoint_meta: CheckpointMeta | None = None,
    detector: Any | None = None,           # 测试注入
    providers: Sequence[str] | None = None,
    transform: Any | None = None,
)

extract_from_image(
    image: str | Path | PIL.Image.Image | numpy.ndarray, *,
    face_selection="single",
) -> RecognitionResult

extract_embedding_from_aligned(
    aligned_image: PIL.Image.Image | numpy.ndarray,
) -> numpy.ndarray
```

### 3.2 `RecognitionResult`

```text
embedding       np.ndarray, (512,), float32, L2 norm ~ 1
aligned_image   PIL.Image, RGB, 112x112
bbox            (x1, y1, x2, y2)，原图坐标
landmarks       (5, 2) float32，原图坐标
det_score       float
checkpoint_meta CheckpointMeta
```

### 3.3 使用示例

```python
from inference import FaceRecognizer
from feature_store import SQLiteFeatureStore

recognizer = FaceRecognizer(
    checkpoint_path="local_models/last.pt",
    detector_model_path="local_models/det_500m.onnx",
    device="cpu",
)
try:
    result = recognizer.extract_from_image("person.jpg", face_selection="single")
    with SQLiteFeatureStore("D:/private/face_features.db") as store:
        identity_id = store.create_identity("demo")
        feature_id = store.add_feature(
            identity_id,
            result.embedding,
            checkpoint_sha256=result.checkpoint_meta.sha256,
            extractor_version=result.checkpoint_meta.extractor_version,
            checkpoint_format_version=result.checkpoint_meta.format_version,
            source_label="person.jpg",
        )
finally:
    recognizer.close()
```

### 3.4 行为要求

- 模型加载后 `eval()`；提特征使用 `torch.inference_mode()`。
- 默认 `cpu`；请求 `cuda` 但不可用抛 `DeviceUnavailableError`，不静默回退。
- 预处理只使用 `build_transform()`；特征只调用
  `extract_features(..., normalize=True)`。
- 输出前校验 `(512,)`、`float32`、有限、非零、L2 norm 误差 `<= 1e-4`。
- C2 的 `NoFaceDetectedError` / `MultipleFacesDetectedError` /
  `InvalidLandmarksError` / `ModelLoadError` 原样透传。
- `face_selection` 默认 `"single"`，多脸不静默取第一张。
- Checkpoint SHA-256 只在初始化时计算一次并缓存。

---

## 4. 特征库 Schema 与 CRUD

### 4.1 Schema（`PRAGMA user_version = 1`）

```sql
CREATE TABLE identities (
    identity_id TEXT PRIMARY KEY,
    name TEXT NOT NULL CHECK (length(trim(name)) > 0),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE face_features (
    feature_id TEXT PRIMARY KEY,
    identity_id TEXT NOT NULL
        REFERENCES identities(identity_id) ON DELETE CASCADE,
    embedding BLOB NOT NULL CHECK (length(embedding) = 2048),
    embedding_dim INTEGER NOT NULL CHECK (embedding_dim = 512),
    normalization TEXT NOT NULL CHECK (normalization = 'l2'),
    checkpoint_sha256 TEXT NOT NULL,
    checkpoint_format_version INTEGER NOT NULL
        CHECK (checkpoint_format_version = 2),
    extractor_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    source_label TEXT
);
```

- 启用外键；删除身份级联删除特征。
- embedding 为 512 个 little-endian `float32`（2048 字节）。
- 新库自动初始化；未知版本或未版本化的旧库拒绝修改。
- 重复身份名称**允许**（`identity_id` 唯一）；已在文档与测试中说明。

### 4.2 CRUD

```python
identity_id = store.create_identity("张三")
store.get_identity(identity_id)
store.list_identities()

feature_id = store.add_feature(
    identity_id,
    embedding,
    checkpoint_sha256=...,
    extractor_version=...,
    checkpoint_format_version=2,
    source_label="photo_01.jpg",
)
store.get_feature(feature_id)
store.list_features(identity_id)

store.delete_feature(feature_id)
store.delete_identity(identity_id)
store.close()
```

### 4.3 校验与事务

写入拒绝：非 512 维、NaN/Inf、零向量、非归一化（norm 误差 `> 1e-4`）、
不存在的 identity、空名称、非法 SHA-256、空 extractor version、非 `l2`、
`checkpoint_format_version != 2`、绝对路径 `source_label`。

读取返回独立的 `float32 (512,)` 数组，并再次校验 BLOB 长度/有限值/归一化。

写操作使用 `with connection:`：成功提交、异常回滚；`add_feature` 同时更新
`identities.updated_at`。

---

## 5. 测试结果

### 5.1 C3 新增测试

命令：

```bash
python -m unittest tests.test_feature_store tests.test_inference_recognizer \
    tests.test_inference_feature_store_integration -v
```

| 运行方式 | 运行 | 通过 | 跳过 | 失败 |
|---|---|---|---|---|
| 默认（未设真实模型环境变量） | 52 | 51 | 1 | 0 |
| 设置真实模型环境变量 | 52 | 52 | 0 | 0 |

覆盖：Checkpoint 成功/失败/字段缺失/维度错误、CUDA 不可用、unsupported
device、eval 与 no-grad、C2 结果进入 `build_transform`、`normalize=True`、
shape/dtype/finite/norm、错误维度/NaN/Inf/零向量/未归一化/非 Tensor、
无脸/多脸透传、非法图片、重复使用、close/context manager；身份 CRUD、
重复名称、特征 CRUD、持久化、独立副本、级联删除、回滚、schema 版本、
两个连接、metadata 与绝对路径校验。

### 5.2 C2 回归

```text
Ran 33 tests
OK (skipped=3)
```

设置真实模型环境变量后 33 项全部通过。C2 代码未修改。

### 5.3 全量回归

```bash
python -m unittest discover -s tests -p "test_*.py"
```

| 运行方式 | 运行 | 通过 | 跳过 | 失败 |
|---|---|---|---|---|
| 默认 | 515 | 497 | 18 | 0 |
| 设置 C2 + C3 真实模型环境变量 | 515 | 501 | 14 | 0 |

除真实模型用例外，其余 skip 为项目原有跳过项；全量无失败。

---

## 6. 真实模型是否执行

**已执行。** 使用：

- Checkpoint：`<LOCAL_CHECKPOINT_PATH>/checkpoints/last.pt`（v2，SHA-256
  `1fa3aa18…b8166d`）
- 检测器：`local_models/det_500m.onnx`（C2 SCRFD-500M-KPS）
- 样例：`astronaut.png`（NASA 公共领域，scikit-image v0.24.0 数据；
  SHA-256 `88431cd9…3ea6cb5`，未提交仓库）

结果：

```text
aligned_image = (112, 112) RGB
det_score = 0.8000
embedding shape = (512,)
embedding norm = 1.000000
checkpoint_sha256_prefix = 1fa3aa18754f
extractor_version = c3-v1
SQLite 写入后关闭、重开、读回成功，向量 allclose
```

同日执行：

- 真实集成测试 `RealRecognizerStoreIntegrationTest` 通过。
- `scripts/c3_demo.py --synthetic` 通过。
- `scripts/c3_demo.py` 真实模式通过。

CUDA 路径未执行（本机 `torch.cuda.is_available() == False`）；代码在请求 CUDA
时会明确报错，已由单元测试覆盖该分支。

---

## 7. Git HEAD、工作区状态与变更清单

```text
HEAD: 8c17a5e09e4fd45b440bada325c6f9875fc946f5
分支: main
```

当前 `git diff --stat`：

```text
 .gitignore | 9 +++++++++
 1 file changed, 9 insertions(+)
```

`git status --short`（含本报告写入后的预期清单）：

```text
 M .gitignore
?? docs/inference-and-feature-store.md
?? docs/reports/stage-c3-audit.md
?? docs/reports/stage-c3-inference-feature-store-report.md
?? feature_store/__init__.py
?? feature_store/sqlite_store.py
?? inference/__init__.py
?? inference/exceptions.py
?? inference/recognizer.py
?? scripts/c3_demo.py
?? tests/test_feature_store.py
?? tests/test_inference_feature_store_integration.py
?? tests/test_inference_recognizer.py
```

仓库内未出现 `.db/.sqlite/.onnx/.pt/.pth/.ckpt/.npy/.npz` 未跟踪文件；
`local_models/det_500m.onnx` 被 `*.onnx` 忽略，未进入 Git。

---

## 8. Git 操作声明

C3 主体实现阶段未执行 commit / push / merge。C3-R1 按任务授权执行了一次
`fix(inference): require ArcFace checkpoint for recognition` 提交；**未 push、
未 merge**。未执行 `git reset --hard`、`git clean`、强制覆盖或批量格式化。

---

## 9. 遗留问题与完成度

### 9.1 已知限制

- SQLite 面向单进程；不承诺多线程并发写。
- 数据库 schema 为 v1；若存在更早的非正式中间 schema，会被
  `SchemaMismatchError` 拒绝，不自动迁移（交付前未发布过正式库）。
- 真实模型测试通过环境变量控制；缺少权重/样例时自动 skip。
- CUDA 路径未在实机执行（本机无 CUDA）；默认 CPU 路径已完成真实测试。
- 不实现 1:1 阈值、1:N 检索、Top-K 或 GUI（按阶段边界留给 C4/C5）。
- 更换 Checkpoint 后特征不可直接比较；C4 必须校验
  `checkpoint_sha256` / `checkpoint_format_version` / `extractor_version`。

### 9.2 完成标准对照

| 标准 | 状态 |
|---|---|
| Checkpoint 路径与元数据实际检查 | ✅ v2，SHA-256 已记录 |
| FaceRecognizer 完成 C2 → transform → 512D | ✅ 真实模型跑通 |
| 输出 `(512,) float32` 有限且 norm≈1 | ✅ |
| SQLite 身份/样本 CRUD、持久化、校验、事务、版本 | ✅ |
| 组合示例可演示登记入库 | ✅ 真实 + synthetic |
| 新增测试、C2、全量回归如实记录 | ✅ |
| 文档与报告完整 | ✅ |
| Git 变更范围合规，无权重/数据库/照片入库 | ✅ |
| C3 主体未提交；C3-R1 授权 commit；未 push / merge | ✅ |

**结论：C3 完成标准全部满足；停止，等待成员 A 审查，不进入 C4。**

---

## 10. 审查修正 / C3-R1（ArcFace 类型契约）

### 10.1 审查发现

此前 `inference/recognizer.py` 的 `_build_meta()` 只检查 `head_type` 是非空
字符串，`softmax`、`norm_softmax` 等非 ArcFace Checkpoint 可能被推理服务接受。

### 10.2 修复

- `_build_meta()`：`model_config.head_type` 必须存在、为字符串，且
  `head_type.strip().lower() == "arcface"`；否则抛 `ModelContractError`，消息
  明确包含 `FaceRecognizer requires an ArcFace checkpoint`。
- `_validate_meta()`：对注入/外部传入的 `checkpoint_meta.model_config.head_type`
  执行同样的严格校验，防止依赖注入绕过加载路径。
- 缺失、`None`、空字符串、非字符串、`softmax`、`norm_softmax` 及其他任意值均
  拒绝；不做默认转换。
- 保留既有 `format_version == 2`、`embedding_dim == 512`、SHA-256、归一化等
  校验，不修改 `models/`、`training/`、`data_pipeline/`、`evaluation/`。

### 10.3 新增测试

| 输入 | 预期 |
|---|---|
| `head_type="arcface"` | 接受 |
| `head_type="ArcFace"` / `" ARCFACE "` / `" arcface "` | 接受（大小写不敏感、去首尾空格） |
| `head_type="softmax"` | `ModelContractError` |
| `head_type="norm_softmax"` | `ModelContractError` |
| `head_type` 缺失 | `ModelContractError` |
| `head_type=None` | `ModelContractError` |
| `head_type=""` | `ModelContractError` |
| `head_type=123` | `ModelContractError` |
| 注入 meta 使用 `softmax` / 缺失 `head_type` | `ModelContractError` |

同时保留原有 embedding 维度、shape、dtype、有限值、L2 norm、CUDA 不可用、
`extract_features(normalize=True)` 等测试。

### 10.4 测试命令与结果

```bash
python -m pytest tests/test_inference_recognizer.py -q
# 28 passed, 26 subtests passed

python -m pytest tests/test_inference_recognizer.py \
    tests/test_feature_store.py \
    tests/test_inference_feature_store_integration.py -q
# 55 passed, 1 skipped, 26 subtests passed

# 设置真实 Checkpoint / 样例 / 检测器环境变量
python -m pytest tests/test_inference_feature_store_integration.py -q
# 2 passed
```

C3-R1 重新执行了真实 Checkpoint 集成测试（2 passed），确认正式 `arcface`
Checkpoint 仍被接受；未重新训练，未重跑六个验证集。

### 10.5 提交

```text
fix(inference): require ArcFace checkpoint for recognition
```

仅提交：

```text
inference/recognizer.py
tests/test_inference_recognizer.py
docs/reports/stage-c3-inference-feature-store-report.md
```

提交 SHA 见 `git log -1 --format=%H`。
