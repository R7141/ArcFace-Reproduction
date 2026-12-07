# 推理服务与本地人脸特征库（阶段 C3）

本文件记录 Stage C3 的 `FaceRecognizer` 推理封装、SQLite 人脸特征库、
Checkpoint 准备方式、设备选择、隐私约束和使用示例。

> 阶段边界：C3 只做“图片 → 检测/对齐 → 512 维单位特征 → 本地登记/读取”。
> 不做 1:1 阈值判定、1:N 检索、Top-K 或 GUI（C4/C5）。

---

## 1. 模块结构

```text
inference/
├── __init__.py
├── exceptions.py       # 推理层异常
└── recognizer.py       # FaceRecognizer / CheckpointMeta / RecognitionResult

feature_store/
├── __init__.py
└── sqlite_store.py     # SQLiteFeatureStore / Identity / StoredFeature

scripts/
└── c3_demo.py          # 最小可运行示例（真实模式 + --synthetic）
```

推理链路：

```text
image
  -> face_pipeline.FaceAlignmentPipeline.process()
  -> 112x112 RGB PIL.Image
  -> data_pipeline.preprocessing.build_transform()
  -> [1,3,112,112] float32 [-1,1]
  -> FaceRecognitionModel.extract_features(normalize=True)
  -> [1,512] -> CPU numpy.float32 (512,)
  -> SQLiteFeatureStore.add_feature()
```

---

## 2. 依赖

C3 **没有新增第三方依赖**：

- PyTorch / NumPy / Pillow：项目已有。
- SQLite：Python 标准库 `sqlite3`（本机 `sqlite3 2.6.0` / SQLite `3.54.1`）。
- 未引入 ORM、Web 框架、向量数据库或新的深度学习框架。

C2 的 `onnxruntime` / `opencv-python` 依赖仍见 `requirements-face.txt`。

---

## 3. Checkpoint 准备

### 3.1 支持的格式

只支持项目自己的 **v2 Checkpoint**（`format_version == 2`），由
`training/checkpoint.py` 生成。推理层复用
`evaluation.verification.load_model_from_checkpoint()`，不另写权重加载逻辑。

必须满足：

| 字段 | 要求 |
|---|---|
| `format_version` | `2` |
| `model_config.head_type` | 非空字符串（正式模型为 `arcface`） |
| `model_config.num_classes` | 整数且 `>= 2` |
| `model_config.embedding_dim` | **必须为 512** |
| `epoch` / `global_step` / `samples_seen` | 非负整数 |
| `model_state_dict` | 与当前 `FaceRecognitionModel` 结构严格匹配 |

不满足时抛 `CheckpointLoadError` 或 `ModelContractError`。

### 3.2 权重放置

Checkpoint 不得提交 Git。`.gitignore` 已忽略 `*.pt`、`*.pth`、`*.ckpt`、
`checkpoints/`、`runs/`、`outputs/`：

```text
ArcFace-Reproduction/
└── local_models/
    └── last.pt          # 被 *.pt 忽略，不进入 Git
```

也可以放在仓库外部任意受控目录。路径由调用方显式传入，`FaceRecognizer`
不会自动下载或猜测 Checkpoint 路径。

### 3.3 安全边界

现有加载器使用：

```python
torch.load(checkpoint_path, map_location="cpu", weights_only=False)
```

因此 **只允许加载项目自己生成、可信的 v2 Checkpoint**；不要加载来源不明的
`.pt` 文件。C3 不修改训练恢复逻辑。

### 3.4 指纹缓存

`FaceRecognizer` 初始化时对 Checkpoint 计算一次 SHA-256，写入
`CheckpointMeta.sha256` 并在多次推理中复用；不会每张图重复计算。正式模型
实测指纹：

```text
1fa3aa18754f009c6be042839225b010ff4161d10ecb8d26803f9884e1b8166d
```

---

## 4. 设备选择

```python
FaceRecognizer(..., device="cpu")          # 默认
FaceRecognizer(..., device="cuda")         # 需要 CUDA 可用
FaceRecognizer(..., device="cuda:0")
```

- 默认 `cpu`，适合本项目 CPU 环境。
- 请求 `cuda` 但 `torch.cuda.is_available() == False` 时抛
  `DeviceUnavailableError`，**不会静默回退 CPU**。
- 显式 CUDA 索引越界同样抛 `DeviceUnavailableError`。
- 不支持的设备类型（如 `"mps"`）抛 `DeviceUnavailableError`。
- 模型加载后执行 `eval()`；每次提特征使用 `torch.inference_mode()`。

---

## 5. `FaceRecognizer` API

```python
from inference import FaceRecognizer

recognizer = FaceRecognizer(
    checkpoint_path="local_models/last.pt",
    detector_model_path="local_models/det_500m.onnx",
    device="cpu",
)

result = recognizer.extract_from_image(
    "person.jpg",
    face_selection="single",
)

result.embedding       # np.ndarray, (512,), float32, L2 norm ~ 1
result.aligned_image   # PIL.Image, RGB, 112x112
result.bbox            # (x1, y1, x2, y2)，原图坐标
result.landmarks       # (5,2) float32，原图坐标
result.det_score       # float
result.checkpoint_meta # CheckpointMeta
```

### 5.1 构造签名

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
) -> None
```

生产调用应传 `checkpoint_path` 与 `detector_model_path`；`model` / `detector`
仅用于单元测试。构造失败时不会遗留半初始化对象。

### 5.2 方法

```python
extract_from_image(
    image: str | Path | PIL.Image.Image | numpy.ndarray, *,
    face_selection="single",
) -> RecognitionResult

extract_embedding_from_aligned(
    aligned_image: PIL.Image.Image | numpy.ndarray,
) -> np.ndarray
```

- `extract_from_image`：完整检测 + 对齐 + 提特征；C2 异常原样透传。
- `extract_embedding_from_aligned`：对已经是 112×112 RGB 的对齐图直接提特征，
  供测试/内部复用；尺寸不是 112×112 时抛 `ValueError`。
- 输入图片遵循 C2 的 RGB 约定；路径、PIL、`uint8 (H,W,3)` ndarray 均可。
- `face_selection` 默认 `"single"`；多脸不会静默取第一张。

### 5.3 输出契约

返回前强制检查：

- shape `(512,)`；
- dtype `numpy.float32`；
- 所有值有限；
- 非零向量；
- L2 norm 与 1 的误差 `<= 1e-4`。

不满足时抛 `EmbeddingValidationError`。

### 5.4 `CheckpointMeta`

```python
CheckpointMeta(
    path,               # 运行时路径；不写入特征库
    sha256,             # Checkpoint 文件 SHA-256
    format_version,     # 2
    epoch,
    global_step,
    samples_seen,
    model_config,       # head_type / num_classes / embedding_dim / scale / margin
    embedding_dim=512,
    normalization="l2",
    extractor_version="c3-v1",
)
```

### 5.5 生命周期

```python
with FaceRecognizer(...) as recognizer:
    result = recognizer.extract_from_image("x.jpg")
# 或者
recognizer = FaceRecognizer(...)
try:
    ...
finally:
    recognizer.close()
```

`close()` 可重复调用；关闭后继续调用推理会抛 `InferenceError`。模型与 ONNX
session 在对象释放后由 Python/ONNX Runtime 回收。

---

## 6. 异常

| 异常 | 触发条件 |
|---|---|
| `InferenceError` | 推理层公共基类；关闭后调用 |
| `CheckpointLoadError` | Checkpoint 缺失、读取失败、加载失败 |
| `ModelContractError` | 非 v2、缺字段、`embedding_dim != 512` 等 |
| `DeviceUnavailableError` | CUDA 不可用、索引越界、设备类型不支持 |
| `EmbeddingValidationError` | 维度错误、NaN/Inf、零向量、未归一化、非 Tensor |
| C2 异常 | `NoFaceDetectedError`、`MultipleFacesDetectedError`、`InvalidLandmarksError`、`InvalidDetectionError`、`ModelLoadError` 原样透传 |

---

## 7. SQLite 特征库

### 7.1 打开方式

```python
from feature_store import SQLiteFeatureStore

store = SQLiteFeatureStore("D:/private/face_features.db")
# 或测试用
store = SQLiteFeatureStore(":memory:")
```

- 数据库路径必须由调用方显式提供；没有“默认写入仓库根目录”的行为。
- 父目录不存在时会创建。
- 新建数据库文件时尽力设置 `0600` 权限（Windows 上可能忽略）。
- 单进程使用；不承诺多线程并发写。

### 7.2 Schema（`PRAGMA user_version = 1`）

```sql
CREATE TABLE identities (
    identity_id TEXT PRIMARY KEY,
    name TEXT NOT NULL CHECK (length(trim(name)) > 0),
    created_at TEXT NOT NULL,   -- UTC ISO 8601, e.g. 2026-12-07T12:00:00Z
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

CREATE INDEX idx_face_features_identity_id
    ON face_features(identity_id);
```

- `embedding` 是 512 个 little-endian `float32`（2048 字节）。
- 启用 `PRAGMA foreign_keys = ON`。
- 删除身份时通过 `ON DELETE CASCADE` 原子删除其特征。
- 数据库版本不是 `0`（新库）或 `1` 时抛
  `UnsupportedSchemaVersionError`；已有表但 `user_version=0` 时拒绝修改。
- 只比较同一 `checkpoint_sha256` / `extractor_version` 的特征（C4 规则）。

### 7.3 CRUD API

```python
identity_id = store.create_identity("张三")

identity = store.get_identity(identity_id)
identities = store.list_identities()

feature_id = store.add_feature(
    identity_id=identity_id,
    embedding=embedding,
    checkpoint_sha256=result.checkpoint_meta.sha256,
    extractor_version=result.checkpoint_meta.extractor_version,
    checkpoint_format_version=result.checkpoint_meta.format_version,
    source_label="photo_01.jpg",
)

features = store.list_features(identity_id)
feature = store.get_feature(feature_id)

store.delete_feature(feature_id)
store.delete_identity(identity_id)   # 级联删除特征

store.close()
```

`add_feature` 也支持位置参数：

```python
store.add_feature(identity_id, embedding, checkpoint_sha256=..., extractor_version=...)
```

### 7.4 校验规则

写入时拒绝：

- 非 `(512,)` 向量；
- 非数值/空输入；
- NaN / Inf；
- 零向量；
- L2 norm 与 1 的误差 `> 1e-4`；
- 不存在的 `identity_id`；
- 空身份名称；
- 非 64 位十六进制 `checkpoint_sha256`；
- 空 `extractor_version`；
- 非 `l2` 归一化；
- `checkpoint_format_version != 2`；
- 绝对路径形式的 `source_label`。

读取时再次检查 BLOB 长度、维度、归一化和有限值；返回独立的
`numpy.float32` 数组，不暴露 SQLite 内部缓冲区。

**重复身份名称**：允许。`identity_id` 才是唯一主键，`name` 仅用于显示；
需要唯一显示名时由上层业务自行约束。

### 7.5 事务

- 写操作使用 `with connection:`，成功提交，异常回滚。
- `add_feature` 同时更新 `identities.updated_at`。
- 删除身份与关联特征在同一事务中完成（外键级联）。

---

## 8. 隐私与数据安全

特征向量属于**生物特征敏感数据**：

- 数据库应放在受控本地目录，限制文件访问权限。
- 不要把数据库、`*.db`、`*.sqlite`、`*.npy`、`*.npz` 上传 Git、网盘或公共仓库；
  `.gitignore` 已追加相应规则。
- C3 默认**不保存原始照片或人脸裁剪图**，只保存 512 维特征和必要元数据。
- `source_label` 只允许相对文件名或备注，拒绝绝对路径。
- 特征库不记录 Checkpoint 的机器绝对路径；`CheckpointMeta.path` 仅存在于运行时
  对象中。
- 更换 Checkpoint 后新旧特征可能不可比；每条记录保存 `checkpoint_sha256`、
  `checkpoint_format_version` 和 `extractor_version`。C4 只能比较相同指纹/协议
  的特征，或明确报告模型不匹配。
- SCRFD 权重许可限制沿用 C2 文档：官方预训练模型仅限非商业研究用途。

---

## 9. 使用示例

### 9.1 合成特征演示（无需权重）

```bash
python scripts/c3_demo.py \
    --synthetic \
    --database local_models/demo.db \
    --name demo-user
```

输出（不打印完整向量）：

```text
database=demo.db
mode=synthetic
identity_id=...
feature_id=...
embedding_shape=(512,)
embedding_norm=1.000000
checkpoint_sha256_prefix=564471ad38af
extractor_version=c3-v1-synthetic
```

### 9.2 真实推理演示

```bash
python scripts/c3_demo.py \
    --checkpoint <LOCAL_CHECKPOINT_PATH>/last.pt \
    --detector local_models/det_500m.onnx \
    --image <LOCAL_AUTHORISED_FACE_IMAGE> \
    --database local_models/demo.db \
    --name demo-user
```

脚本流程：读图 → C2 检测/对齐 → `build_transform` → 512 维特征 → SQLite 登记
→ 关闭 → 重新打开 → 读取并打印 shape / norm / 指纹前缀。

示例不包含真实个人照片、真实人名或硬编码绝对路径；真实推理请使用有授权的本地
样本。

---

## 10. 测试

```bash
# C3 新增测试
python -m unittest \
    tests.test_inference_recognizer \
    tests.test_feature_store \
    tests.test_inference_feature_store_integration -v

# 真实端到端（本机权重与授权样本）
ARCFACE_C3_CHECKPOINT=<...>/last.pt \
ARCFACE_C3_FACE_SAMPLE=<...>/face.png \
ARCFACE_SCRFD_MODEL=<...>/det_500m.onnx \
python -m unittest tests.test_inference_feature_store_integration -v

# C2 回归
python -m unittest tests.test_face_aligner tests.test_face_detector tests.test_face_pipeline

# 全量
python -m unittest discover -s tests -p "test_*.py"
```

合成测试使用 mock 模型/检测器，不依赖外部权重；真实端到端测试在缺少环境变量
时自动 skip。

---

## 11. 已知限制

- 不支持批量文件夹推理、摄像头、视频流。
- 不做相似度阈值、Top-K、识别结论（C4）。
- SQLite 并发能力有限；C3 面向单进程。
- 真实推理速度取决于 CPU 和 Checkpoint 大小；模型只加载一次。
- 真实模型测试默认 skip，需本地权重与授权样本。
- 训练数据未被 C3 重新处理；C3 仅面向系统推理入口。
