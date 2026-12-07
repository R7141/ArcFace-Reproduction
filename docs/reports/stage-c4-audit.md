# 阶段 C4-A 只读审查报告

> 阶段：C4-A（只读审查）
> 分支：`main`
> HEAD：`334bb6654eb96932afd38290273643780361425a`（merge）
> 工作区：`git status --short` 为空（审查开始时）
> 结论：C3-R1 已提交，C3 API 与元数据满足 C4 需求；无需修改 C3 schema 或受保护模块。

---

## 1. 前置检查：C3-R1

```text
分支：main
HEAD：334bb6654eb96932afd38290273643780361425a
工作区：clean
```

相关提交：

```text
334bb66 Merge branch 'main'
0bcf099 feat(inference): 新增 ArcFace 推理封装与人脸特征库（C3）
5b8399e fix(inference): require ArcFace checkpoint for recognition
```

C3-R1 的 ArcFace 类型校验已存在：

- `inference/recognizer.py:285`：`_validate_meta()` 检查
  `head_type.strip().lower() == "arcface"`。
- `inference/recognizer.py:304`：`_build_meta()` 执行同样检查。
- 异常消息包含 `FaceRecognizer requires an ArcFace checkpoint`。
- `tests/test_inference_recognizer.py` 覆盖：
  - 接受 `arcface`、`ArcFace`、首尾空格、全大写；
  - 拒绝 `softmax`、`norm_softmax`、缺失、`None`、空字符串、非字符串；
  - 同时覆盖 Checkpoint 加载路径和注入 `checkpoint_meta` 路径。

前置条件满足。

---

## 2. C3 推理 API

`inference/recognizer.py`：

```python
FaceRecognizer.extract_from_image(
    image: str | Path | PIL.Image.Image | numpy.ndarray, *,
    face_selection="single",
) -> RecognitionResult
```

`RecognitionResult`：

```text
embedding       np.ndarray, (512,), float32, L2 norm≈1
aligned_image   PIL.Image, RGB, 112×112
bbox            (x1, y1, x2, y2)，原图坐标
landmarks       (5, 2) float32
det_score       float
checkpoint_meta CheckpointMeta
```

`CheckpointMeta`：

```text
path                       运行时路径（不入库）
sha256                     Checkpoint SHA-256
format_version             2
epoch / global_step / samples_seen
model_config               head_type / num_classes / embedding_dim / scale / margin
embedding_dim              512
normalization              "l2"
extractor_version          "c3-v1"
```

- 默认 `face_selection="single"`。
- C2 的 `NoFaceDetectedError`、`MultipleFacesDetectedError`、
  `InvalidLandmarksError`、`ModelLoadError` 原样透传。
- 输出前已校验 shape、dtype、有限值、L2 norm；C4 仍会再次校验。

---

## 3. C3 特征库 API 与元数据

`feature_store/sqlite_store.py`：

```python
SQLiteFeatureStore.create_identity(name) -> identity_id
SQLiteFeatureStore.get_identity(identity_id) -> Identity
SQLiteFeatureStore.list_identities() -> list[Identity]
SQLiteFeatureStore.add_feature(...) -> feature_id
SQLiteFeatureStore.get_feature(feature_id) -> StoredFeature
SQLiteFeatureStore.list_features(identity_id) -> list[StoredFeature]
SQLiteFeatureStore.delete_feature(feature_id)
SQLiteFeatureStore.delete_identity(identity_id)
SQLiteFeatureStore.close()
```

`Identity`：

```text
identity_id, name, created_at, updated_at
```

`StoredFeature`：

```text
feature_id, identity_id, embedding (512,) float32,
embedding_dim, normalization,
checkpoint_sha256, checkpoint_format_version,
extractor_version, created_at, source_label
```

确认：

1. 每条特征包含 `checkpoint_sha256`、`checkpoint_format_version`、
   `extractor_version`、`embedding_dim`、`normalization`，满足 C4 兼容性检查。
2. 读取返回独立 `(512,) float32` ndarray；C3 已用
   `np.frombuffer(...).astype(np.float32, copy=True)`。
3. Schema v1 不需要修改。
4. 特征库不保存照片、绝对路径或完整训练配置。

---

## 4. 相似度 / 兼容性假设

- C4 需要新的余弦相似度模块，不能复用训练/验证评估逻辑。
- 输入为 `(512,)` 向量；允许非单位但合法的向量，由余弦公式归一化。
- 兼容性必须同时检查：
  - `embedding_dim == 512`
  - `normalization == "l2"`
  - `checkpoint_sha256`
  - `checkpoint_format_version`
  - `extractor_version`
- 阈值必须由调用者显式提供，不设默认值。
- 1:N 默认严格模式；可用显式 `skip_incompatible=True` 跳过并报告数量/原因。
- 身份聚合采用 max；需在文档说明其局限。

---

## 5. 拟新增文件

```text
recognition/
├── __init__.py
├── exceptions.py
├── similarity.py       # 余弦相似度、阈值校验
├── verifier.py         # 1:1 FaceVerifier
└── searcher.py         # 1:N FaceSearcher

scripts/
└── c4_demo.py          # verify / search CLI

tests/
├── test_similarity.py
├── test_face_verifier.py
├── test_face_searcher.py
└── test_c4_integration.py

docs/
├── face-verification-and-search.md
└── reports/
    ├── stage-c4-audit.md
    └── stage-c4-verification-search-report.md
```

不修改 `inference/`、`feature_store/`、`models/`、`training/`、
`data_pipeline/`、`evaluation/`、`face_pipeline/`。

---

## 6. 关键设计决策

1. **余弦相似度**：输入转 float64 计算，返回有限 Python `float`；仅对
   `1e-9` 内的浮点舍入做 `[-1,1]` 截断，超界视为错误。
2. **阈值显式**：`FaceVerifier.verify_images(..., threshold)` 与
   `FaceSearcher.search_image(..., threshold)` 均为必需关键字参数；CLI 使用
   `--threshold` required。拒绝 bool、NaN、Inf、越界。
3. **判定规则**：`similarity >= threshold`。
4. **兼容性**：默认严格，任一不兼容记录抛 `CompatibilityError` 并带
   identity/feature ID；`skip_incompatible=True` 时跳过并返回数量与原因。
5. **1:N 结果**：
   - `status`：`matched` / `unknown` / `no_compatible_features`；
   - `matches`：Top-K 不同身份，分数降序，同分按 `identity_id` 字典序；
   - `best_match`：仅当最高分 `>= threshold` 时非空；
   - 返回 `total_features`、`compatible_features`、`skipped_incompatible`，
     用于区分空库、无兼容特征和低分 unknown；
   - 身份分数取该身份所有兼容样本的 max，返回参与样本数。
6. **异常边界**：C2/C3 的检测、对齐、模型异常不转换为“不匹配”；
   兼容性错误、阈值错误、相似度错误使用独立异常类型。
7. **隐私**：不保存照片或 embedding 文件；CLI 不打印完整向量；数据库路径由
   调用者提供。

---

## 7. 风险与处理

| 风险 | 处理 |
|---|---|
| 阈值没有实验校准 | 不设默认阈值；文档明确“示例值不代表推荐值” |
| max 聚合偏向样本多的身份 | 文档说明；返回 `sample_count` |
| 记录混用不同模型指纹 | 逐条检查 5 个兼容字段；默认严格拒绝 |
| 空库 / 无兼容 / 低分 unknown 混淆 | 用 `status` + `total_features` + `compatible_features` + `best_match` 区分 |
| C3 数据库 schema 不足 | 审计确认字段齐全，无需修改 |
| 真实模型加载耗时 | 复用 C3 `FaceRecognizer`，模型只加载一次 |
| 相似度浮点误差 | float64 计算 + 微小舍入截断，不做大范围裁剪 |

---

## 8. 实施计划

1. 实现 `recognition/`：异常、相似度、1:1、1:N。
2. 实现 `scripts/c4_demo.py`。
3. 编写四个测试文件，覆盖任务要求的全部场景。
4. 执行 C4 新增测试、C3 测试、C2 测试、全量回归。
5. 若真实 Checkpoint/SCRFD/样例可用，执行一次真实 1:1 与 1:N 演示。
6. 编写文档与最终报告。
7. 结束时记录 `git status --short`、`git diff --stat`、HEAD；**不 commit / push / merge**。

---

## 9. C4-A 结论

- C3-R1 前置条件满足。
- C3 推理结果、特征库字段、独立 ndarray 读取均符合 C4 假设。
- 兼容性元数据齐全，无需修改 C3 schema 或受保护模块。
- 可以进入 C4-B/C/D 实现。
