# 阶段 C4 报告：1:1 人脸验证与 1:N 身份检索

> 分支：`main`
> 基线 HEAD：`334bb6654eb96932afd38290273643780361425a`（merge）
> 状态：实现、测试与文档完成；**未 commit / push / merge**，等待成员 A 审查。
> 本机 Checkpoint 绝对路径统一写作 `<LOCAL_CHECKPOINT_PATH>`。

---

## 1. C3-R1 前置校验

相关提交：

```text
334bb66 Merge branch 'main'
0bcf099 feat(inference): 新增 ArcFace 推理封装与人脸特征库（C3）
5b8399e fix(inference): require ArcFace checkpoint for recognition
```

确认：

- `inference/recognizer.py:285` 的 `_validate_meta()` 强制
  `head_type.strip().lower() == "arcface"`。
- `inference/recognizer.py:304` 的 `_build_meta()` 执行同样校验。
- 测试覆盖 `arcface` / `ArcFace` / 空格 / 全大写，以及
  `softmax`、`norm_softmax`、缺失、`None`、空字符串、非字符串。
- 工作区开始时 clean。

前置条件满足。

---

## 2. C4-A 审查结果

详细审查见 `docs/reports/stage-c4-audit.md`。确认：

- `FaceRecognizer.extract_from_image()` 返回 `RecognitionResult`，包含
  `embedding (512,) float32`、`aligned_image`、`bbox`、`landmarks`、
  `det_score`、`checkpoint_meta`。
- `CheckpointMeta` 包含 `sha256`、`format_version`、`extractor_version`、
  `embedding_dim=512`、`normalization="l2"`。
- `SQLiteFeatureStore` 提供 `list_identities()` / `list_features(identity_id)`，
  每条 `StoredFeature` 包含 C4 需要的 5 个兼容性字段。
- 特征读取返回独立 `(512,) float32` ndarray。
- 无需修改 C3 schema、C2/C3 代码、`models/`、`training/`、
  `data_pipeline/`、`evaluation/`。

---

## 3. 新增文件

| 文件 | 职责 |
|---|---|
| `recognition/__init__.py` | 导出 C4 API 与异常 |
| `recognition/exceptions.py` | `RecognitionError`、`SimilarityError`、`ThresholdError`、`CompatibilityError`、`SearchError` |
| `recognition/similarity.py` | 余弦相似度、向量校验、阈值校验 |
| `recognition/compatibility.py` | 模型/特征协议兼容性检查 |
| `recognition/verifier.py` | 1:1 `FaceVerifier` / `VerificationResult` |
| `recognition/searcher.py` | 1:N `FaceSearcher` / `SearchResult` / `SearchMatch` |
| `scripts/c4_demo.py` | `verify` / `search` CLI |
| `tests/test_similarity.py` | 相似度与阈值单元测试 |
| `tests/test_face_verifier.py` | 1:1 单元测试 |
| `tests/test_face_searcher.py` | 1:N 单元测试 |
| `tests/test_c4_integration.py` | mock 集成 + 真实模型端到端 |
| `tests/c4_test_helpers.py` | 测试共享 fake/helper |
| `docs/face-verification-and-search.md` | C4 API、阈值、聚合、兼容性、隐私说明 |
| `docs/reports/stage-c4-audit.md` | C4-A 审查报告 |
| `docs/reports/stage-c4-verification-search-report.md` | 本报告 |

未修改任何既有文件；`git diff --stat` 为空。

---

## 4. 相似度实现

`recognition.similarity.cosine_similarity(left, right)`：

```text
s = (x · y) / (||x||₂ * ||y||₂)
```

- 输入必须为 `(512,)` 数值向量。
- 拒绝错误 shape、非数值、NaN/Inf、零向量。
- float64 计算，返回有限 Python `float`。
- 仅对 `1e-9` 内的浮点舍入误差截断到 `[-1,1]`；超出范围抛
  `SimilarityError`。
- 不做欧氏距离替代。

`validate_threshold(value)`：仅接受 `[-1,1]` 内的有限实数；拒绝 bool、
NaN/Inf、越界、字符串。

---

## 5. 1:1 API 与阈值语义

```python
from recognition import FaceVerifier

verifier = FaceVerifier(recognizer=recognizer)
result = verifier.verify_images(
    image_a="a.jpg",
    image_b="b.jpg",
    threshold=0.42,          # 必需，无默认值
    face_selection="single",
)
```

返回：

```text
similarity
threshold
is_match                  # similarity >= threshold
checkpoint_sha256
checkpoint_format_version
extractor_version
```

- 两张图片调用同一个 C3 `FaceRecognizer`。
- 阈值必须由调用者显式提供；CLI `--threshold` 为 required。
- 模型 SHA / format version / extractor version / 维度 / 归一化不一致时抛
  `CompatibilityError`。
- 无脸、多脸、坏图异常原样透传，不伪装成“不匹配”。

---

## 6. 1:N API、聚合、Top-K、unknown

```python
from recognition import FaceSearcher

searcher = FaceSearcher(recognizer=recognizer, feature_store=store)
result = searcher.search_image(
    image="query.jpg",
    top_k=5,
    threshold=0.42,          # 必需，无默认值
    skip_incompatible=False,
    face_selection="single",
)
```

### 6.1 聚合

- 每个兼容样本分别计算余弦相似度。
- 身份分数 = 该身份所有兼容样本的 **max**。
- 同一身份只出现一次。
- 返回 `sample_count`。
- 文档明确 max 聚合会让样本多的身份更容易获得高分。

### 6.2 Top-K 与状态

- `top_k` 必须是正整数；拒绝 bool、0、负数、浮点数、字符串。
- 分数降序；同分按 `identity_id` 字典序。
- `status`：
  - `matched`：最高分 `>= threshold`，`best_match` 非空；
  - `unknown`：有兼容特征但最高分 `< threshold`，`best_match=None`，
    候选仍返回；
  - `no_compatible_features`：无兼容特征；用 `total_features` 区分空库
    （0）和非空但全不兼容（>0）。
- 不把最高候选直接当作身份确认。

### 6.3 兼容性

每条特征检查：

- `embedding_dim == 512`
- `normalization == "l2"`
- `checkpoint_sha256`
- `checkpoint_format_version`
- `extractor_version`

默认严格模式抛 `CompatibilityError`，消息包含 identity/feature ID 和字段；
显式 `skip_incompatible=True` 时跳过并返回数量与原因，不静默忽略。

---

## 7. CLI

```bash
python scripts/c4_demo.py verify \
  --image-a person_a.jpg --image-b person_b.jpg \
  --checkpoint <CHECKPOINT_PATH> --detector <SCRFD_ONNX_PATH> \
  --threshold 0.42

python scripts/c4_demo.py search \
  --image query.jpg \
  --checkpoint <CHECKPOINT_PATH> --detector <SCRFD_ONNX_PATH> \
  --database <FEATURE_DB_PATH> \
  --top-k 5 --threshold 0.42
```

- 路径全部由调用者提供，无硬编码。
- 不输出完整 embedding，不保存照片。
- 输出 similarity / status / Top-K / threshold / Checkpoint 指纹前缀。

---

## 8. 测试结果

### 8.1 C4 新增测试

```bash
python -m unittest tests.test_similarity tests.test_face_verifier \
    tests.test_face_searcher tests.test_c4_integration
```

| 运行方式 | 运行 | 通过 | 跳过 | 失败 |
|---|---|---|---|---|
| 默认（未设真实模型环境变量） | 46 | 45 | 1 | 0 |
| 设置真实模型环境变量 | 46 | 46 | 0 | 0 |

覆盖：相同/相反/正交/非单位向量、错误维度、零向量、NaN/Inf、阈值边界；
1:1 匹配/不匹配、阈值缺失/非法、SHA/format/extractor/维度不匹配、无脸/多脸/
坏图、同一 recognizer、face_selection 透传；1:N 空库、单/多样本、多身份、
max 聚合、Top-K、tie-break、unknown、无兼容特征、strict/skip、非 512 维、
非 L2、同身份去重、参数校验；mock 集成与 SQLite 重开稳定性。

### 8.2 C3 回归

```bash
python -m unittest tests.test_feature_store tests.test_inference_recognizer \
    tests.test_inference_feature_store_integration
```

设置真实模型环境变量：`56 tests, OK`。

### 8.3 C2 回归

```bash
python -m unittest tests.test_face_aligner tests.test_face_detector tests.test_face_pipeline
```

设置真实模型环境变量：`33 tests, OK`。

### 8.4 全量回归

```bash
python -m unittest discover -s tests -p "test_*.py"
```

| 运行方式 | 运行 | 通过 | 跳过 | 失败 |
|---|---|---|---|---|
| 默认 | 565 | 546 | 19 | 0 |
| 设置 C2/C3/C4 真实模型环境变量 | 565 | 551 | 14 | 0 |

除真实模型用例外，其余 skip 为项目原有跳过项。全量无失败。

---

## 9. 真实模型 E2E

**已执行。** 使用：

- Checkpoint：`<LOCAL_CHECKPOINT_PATH>/checkpoints/last.pt`（v2，SHA-256
  `1fa3aa18…b8166d`）
- 检测器：`local_models/det_500m.onnx`
- 样例：`astronaut.png`（NASA 公共领域，未提交仓库）

真实集成测试：`RealC4IntegrationTest` 通过（2 项）。

CLI 实测：

```text
verify:
similarity=1.000000
threshold=0.990000
is_match=True
checkpoint_sha256_prefix=1fa3aa18754f
checkpoint_format_version=2
extractor_version=c3-v1

search:
status=matched
total_features=1
compatible_features=1
rank=1 score=1.000000 sample_count=1
best_match=... score=1.000000
```

未重新训练，未重跑六个验证集。

---

## 10. Git 状态

```text
分支: main
HEAD: 334bb6654eb96932afd38290273643780361425a
git status --short:
?? docs/face-verification-and-search.md
?? docs/reports/stage-c4-audit.md
?? recognition/
?? scripts/c4_demo.py
?? tests/c4_test_helpers.py
?? tests/test_c4_integration.py
?? tests/test_face_searcher.py
?? tests/test_face_verifier.py
?? tests/test_similarity.py
```

`git diff --stat`：空（全部为新增文件）。
仓库内无 `.db/.sqlite/.onnx/.pt/.pth/.ckpt/.npy/.npz` 未跟踪文件；
未修改 `models/`、`training/`、`data_pipeline/`、`evaluation/`、
`inference/`、`feature_store/`、`face_pipeline/`。

**未执行 commit、push、merge。**

---

## 11. 完成标准与遗留项

| 标准 | 状态 |
|---|---|
| C3-R1 前置条件核实 | ✅ |
| 余弦相似度与输入校验 | ✅ |
| 1:1 阈值显式传入 | ✅ |
| 1:N Top-K、身份 max 聚合、unknown | ✅ |
| 模型/协议不兼容拒绝比较 | ✅ |
| 空库/无兼容/低分 unknown 区分 | ✅ |
| CLI/Python 示例可运行 | ✅ 真实模型实测 |
| C4/C3/C2/全量测试记录 | ✅ |
| 文档报告完整 | ✅ |
| 未修改已验收代码/训练验证核心 | ✅ |
| 未 commit/push/merge | ✅ |

遗留限制：

- 没有实验校准的通用阈值；`0.42` / `0.99` 仅为示例。
- max 聚合偏向样本较多的身份。
- 1:N 为本地线性扫描，适合小规模特征库。
- 不实现 GUI、摄像头、视频流、阈值学习或拒识策略（C5 及以后）。
- 单次比较不等于验证集准确率或真实部署认证。

**结论：C4 完成标准满足；停止，等待成员 A 审查，不进入 C5。**
