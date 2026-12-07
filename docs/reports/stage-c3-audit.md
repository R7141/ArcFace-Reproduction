# 阶段 C3-A 只读审查报告

> 阶段：C3-A（只读审查）
> 分支：`main`
> HEAD：`8c17a5e09e4fd45b440bada325c6f9875fc946f5`
> 工作区：`git status --short` 为空（审查开始时）
> 结论：正式训练 Checkpoint 可用，格式与现有加载器兼容；可以继续 C3-B/C/D。

---

## 1. 现有模块与接口

### 1.1 `models/face_recognition.py`

`FaceRecognitionModel` 提供两条推理路径：

```python
model(images)                                    # [B, C] logits
model.extract_features(images, normalize=False)  # [B, embedding_dim] 原始特征
model.extract_features(images, normalize=True)   # [B, embedding_dim] L2 单位化特征
```

- `embedding_dim` 默认 `512`。
- L2 归一化只在 `extract_features(..., normalize=True)` 内执行。
- 分类 logits 与特征向量是不同 API，C3 只能使用 `extract_features`。
- 模型本身不做设备迁移；由调用方 `model.to(device)`。

### 1.2 `evaluation/verification.py`

已有：

```python
load_model_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[torch.nn.Module, dict]
```

- 使用 `torch.load(..., map_location="cpu", weights_only=False)`。
- 要求 payload 含 `model_state_dict` 与 `model_config`。
- 根据 `model_config` 构造 `FaceRecognitionModel`，`load_state_dict(..., strict=True)`。
- 返回 `model` 与元数据（`format_version`、`epoch`、`global_step`、`samples_seen`、`model_config`、`training_config`）。
- 现有函数未显式拒绝非 v2；C3 封装会额外校验 `format_version == 2` 和关键字段。
- `extract_embeddings()` 是验证集批量逻辑，C3 不复制、不改写。

### 1.3 `training/checkpoint.py`

- `CHECKPOINT_FORMAT_VERSION = 2`。
- v2 payload 必需字段包括 `model_state_dict`、`model_config`、`epoch`、`global_step`、`samples_seen` 等。
- C3 只读，不修改保存/恢复逻辑与格式。

### 1.4 `face_pipeline`

C2 对外入口：

```python
FaceAlignmentPipeline(
    model_path=None, *, providers=None, det_thresh=0.5, nms_thresh=0.4,
    input_size=None, detector=None,
)

process(
    image: str | Path | PIL.Image.Image | numpy.ndarray, *,
    face_selection="single",
) -> FaceAlignmentResult
```

`FaceAlignmentResult`：

```text
aligned_image  PIL.Image, RGB, 112×112
bbox           (x1, y1, x2, y2)，原图坐标
landmarks      (5, 2) float32，原图坐标
score          float
all_faces      tuple[FaceDetection, ...]
```

异常：`ModelLoadError`、`NoFaceDetectedError`、`MultipleFacesDetectedError`、
`InvalidLandmarksError`、`InvalidDetectionError`。C3 直接透传，不吞掉。

### 1.5 `data_pipeline/preprocessing.py`

```python
build_transform() -> Compose(
    Resize((112, 112)),
    ToTensor(),
    Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
)
```

输入 RGB PIL Image，输出 `[3,112,112] float32`，范围 `[-1,1]`。C3 必须复用，
不得重复实现 mean/std 或二次归一化。

---

## 2. 正式训练 Checkpoint 审查

本机已找到正式训练产物（绝对路径隐去）：

```text
<LOCAL_CHECKPOINT_PATH>/checkpoints/last.pt
<LOCAL_CHECKPOINT_PATH>/checkpoints/checkpoint_epoch_0001.pt ... _0010.pt
<LOCAL_CHECKPOINT_PATH>/weights/arcface_resnet18_112px_epoch10_step76650.pt
```

以 `last.pt` 为权威权重，只读元数据如下：

| 项 | 值 |
|---|---|
| 文件大小 | `135,175,819` 字节 |
| SHA-256 | `1fa3aa18754f009c6be042839225b010ff4161d10ecb8d26803f9884e1b8166d` |
| `format_version` | `2` |
| `epoch` | `10` |
| `global_step` | `76650` |
| `samples_seen` | `4905600` |
| `model_config.head_type` | `arcface` |
| `model_config.num_classes` | `10572` |
| `model_config.embedding_dim` | `512` |
| `model_config.scale` | `64.0` |
| `model_config.margin` | `0.5` |
| `class_to_idx` 数量 | `10572` |
| `mapping_sha256` | `9ea13cab9e6935de773d6e74ce83d9a87fec7bb820e7d1aed801644e2657a9f5` |

实机验证：

- `load_model_from_checkpoint(path, device="cpu")` 成功。
- 模型为 `FaceRecognitionModel`，`training=False`，`embedding_dim=512`。
- C2 + `build_transform` + 真实模型链路已手工跑通：
  - 对齐图 `112×112 RGB`；
  - Tensor `[1,3,112,112] float32 [-1,1]`；
  - 特征 `(1,512) float32`，L2 norm `1.0`，全部有限。

结论：**真实 Checkpoint 可用，C3 真实端到端测试可以执行，不需要标记为待补测。**

---

## 3. 环境与依赖

| 组件 | 版本 / 状态 |
|---|---|
| Python | `3.13.18` |
| torch | `2.15.0+cpu` |
| torchvision | `0.29.2+cpu` |
| numpy | `2.5.4` |
| Pillow | `13.0.0` |
| sqlite3 模块 | `2.6.0`（Python 标准库） |
| SQLite 引擎 | `3.54.1` |
| CUDA | 不可用（`torch.cuda.is_available() == False`） |
| ONNX Runtime | `1.32.0`，CPUExecutionProvider |

数据库使用标准库 `sqlite3`，不新增 ORM 或数据库依赖。

---

## 4. `.gitignore` 现状与必要补充

现有规则已覆盖：

```text
checkpoints/
runs/
outputs/
logs/
*.pth
*.pt
*.ckpt
*.onnx
data/raw/
data/processed/
data/**/*.jpg|jpeg|png|bmp
```

尚未覆盖本地特征库与特征向量文件。拟**仅追加**：

```gitignore
# Stage C3 local face feature databases / extracted features
*.db
*.db-*
*.sqlite
*.sqlite3
*.sqlite-*
*.npy
*.npz
```

不修改或删除任何现有规则。

---

## 5. 拟新增文件

```text
inference/
├── __init__.py
├── recognizer.py       # FaceRecognizer、CheckpointMeta、RecognitionResult
└── exceptions.py       # 推理层异常

feature_store/
├── __init__.py
└── sqlite_store.py     # SQLiteFeatureStore、Identity、StoredFeature

scripts/
└── c3_demo.py          # 最小可运行示例（支持 --synthetic）

tests/
├── test_inference_recognizer.py
├── test_feature_store.py
└── test_inference_feature_store_integration.py

docs/
├── inference-and-feature-store.md
└── reports/
    ├── stage-c3-audit.md
    └── stage-c3-inference-feature-store-report.md
```

不修改 `models/`、`training/`、`data_pipeline/`、`evaluation/`。

---

## 6. 关键设计决策

1. **复用 Checkpoint 加载器**：`FaceRecognizer` 调用
   `evaluation.verification.load_model_from_checkpoint()`，仅在外部增加 v2/字段/
   维度校验和异常包装，不另写权重加载逻辑。
2. **设备显式**：默认 `cpu`；请求 `cuda` 但 CUDA 不可用或索引越界时抛
   `DeviceUnavailableError`，绝不静默回退 CPU。
3. **特征契约**：只调用 `extract_features(..., normalize=True)`；输出转 CPU
   `numpy.float32`，形状 `(512,)`，有限，L2 norm 与 1 的误差 `<= 1e-4`。
4. **特征库**：SQLite，`PRAGMA user_version = 1`，启用外键，
   `ON DELETE CASCADE`；UUID 主键；embedding 存 `<f4` 小端 BLOB。
5. **重复身份名称**：允许（`identity_id` 才是主键），文档与测试明确说明。
6. **归一化校验**：写入时拒绝非 512 维、NaN/Inf、零向量、norm 偏离 1 超过
   `1e-4` 的向量。
7. **隐私**：数据库只存特征和必要业务元数据，不存照片；`source_label` 拒绝
   绝对路径；数据库默认路径必须由调用方显式提供。
8. **Checkpoint 指纹**：初始化时对 Checkpoint 计算一次 SHA-256 并缓存，不逐图
   重复计算；特征记录保存指纹、format version、extractor version。

---

## 7. 风险与处理

| 风险 | 处理 |
|---|---|
| `torch.load(weights_only=False)` 安全边界 | 仅加载项目自己生成的正式 Checkpoint；文档明确“只加载可信文件”，不修改训练恢复逻辑 |
| Checkpoint 较大（约 129 MiB），加载耗时/内存 | 只加载一次，服务对象复用；不逐图加载 |
| CUDA 不可用 | 默认 CPU；显式 `cuda` 时报错，不静默回退 |
| 特征库属敏感生物特征数据 | 文档要求受控本地目录、限制权限、禁止上传 Git/网盘；`.gitignore` 追加数据库规则 |
| 换 Checkpoint 后特征不可比 | 每条特征保存 `checkpoint_sha256` 与 `extractor_version`；C4 必须校验一致 |
| SQLite 并发 | 单进程使用；测试两个独立连接顺序访问；不承诺多线程写并发 |
| 现有工作区改动被覆盖 | 审查开始时工作区干净；C3 只新增文件，不重写已有模块 |

---

## 8. 实施计划

1. 追加最小 `.gitignore` 规则。
2. 实现 `inference/`：异常、`CheckpointMeta`、`RecognitionResult`、`FaceRecognizer`。
3. 实现 `feature_store/`：SQLite schema、CRUD、校验、事务与版本管理。
4. 实现 `scripts/c3_demo.py`（真实模式 + 合成特征模式）。
5. 编写单元测试与组合测试；真实模型测试通过环境变量控制，缺少权重时 skip。
6. 运行 C3 新增测试、C2 测试和全量回归。
7. 用真实 Checkpoint + 真实 SCRFD 权重 + 公共领域样例执行一次真实端到端
   （图片 → 对齐 → 512D → SQLite → 读回）。
8. 写 `docs/inference-and-feature-store.md` 与最终 C3 报告。
9. 结束时记录 `git status --short`、`git diff --stat`、HEAD；**不 commit / push / merge**。

---

## 9. C3-A 结论

- 正式 Checkpoint 存在、为 v2、模型配置完整、`embedding_dim=512`，现有加载器
  可成功加载。
- C2 API、`build_transform()`、`extract_features(normalize=True)` 与本任务假设
  一致。
- 无需修改受保护的训练、模型、预处理或验证核心代码。
- 可以继续 C3-B/C/D。
