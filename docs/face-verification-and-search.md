# 人脸验证与身份检索（阶段 C4）

本文件记录 Stage C4 的余弦相似度、1:1 人脸验证、1:N 身份检索、模型兼容性规则
与使用示例。

> 阶段边界：C4 只做两张图片的相似度验证和本地特征库的身份检索。
> 不做 GUI、摄像头、视频流、模型训练或阈值实验校准。

---

## 1. 模块结构

```text
recognition/
├── __init__.py
├── exceptions.py
├── similarity.py       # 余弦相似度 + 阈值校验
├── compatibility.py    # 模型/特征协议兼容性检查
├── verifier.py         # 1:1 FaceVerifier
└── searcher.py         # 1:N FaceSearcher

scripts/
└── c4_demo.py          # verify / search CLI
```

C4 只读取 C3 的 `RecognitionResult`、`CheckpointMeta` 和
`SQLiteFeatureStore`，不修改 C3 数据库 schema。

---

## 2. 余弦相似度

定义：

```text
s(x, y) = (x · y) / (||x||_2 * ||y||_2)
```

`recognition.similarity.cosine_similarity(x, y)`：

- 两个输入必须是一维 `(512,)` 数值向量。
- 自动拒绝：错误 shape、非数值、NaN/Inf、零向量。
- 输入不需要预先 L2 归一化；分母会处理。
- 使用 float64 计算，返回有限 Python `float`。
- 仅在 `1e-9` 内的浮点舍入误差允许截断到 `[-1, 1]`；超出范围抛
  `SimilarityError`，不做大范围裁剪。
- 不使用欧氏距离冒充余弦相似度。

阈值校验：

```python
validate_threshold(value) -> float
```

- 必须是有限实数，位于 `[-1, 1]`。
- 拒绝 bool、NaN、Inf、越界值、字符串。
- C4 没有推荐阈值；`0.42` 只是示例占位值。

---

## 3. 1:1 人脸验证

```python
from recognition import FaceVerifier

verifier = FaceVerifier(recognizer=recognizer)

result = verifier.verify_images(
    image_a="person_a.jpg",
    image_b="person_b.jpg",
    threshold=0.42,          # 必须由调用者显式提供
    face_selection="single", # 默认
)

result.similarity               # float, [-1,1]
result.threshold                # float
result.is_match                 # bool
result.checkpoint_sha256
result.checkpoint_format_version
result.extractor_version
```

规则：

- 两张图片分别调用同一个 C3 `FaceRecognizer.extract_from_image()`。
- 默认 `face_selection="single"`；多脸不会静默取第一张。
- 判定规则固定为 `similarity >= threshold`。
- 阈值是必需关键字参数，没有默认值；CLI 的 `--threshold` 也是 required。
- 两张图的 Checkpoint SHA、format version、extractor version、
  `embedding_dim`、`normalization` 必须一致，否则抛
  `CompatibilityError`。
- C2 的 `NoFaceDetectedError`、`MultipleFacesDetectedError`、
  `InvalidLandmarksError`、坏图异常原样透传，不会伪装成“不匹配”。
- 不复制预处理逻辑；C3 内部继续使用冻结的 `build_transform()`。

---

## 4. 1:N 身份检索

```python
from recognition import FaceSearcher

searcher = FaceSearcher(recognizer=recognizer, feature_store=store)

result = searcher.search_image(
    image="query.jpg",
    top_k=5,
    threshold=0.42,          # 必须显式提供
    skip_incompatible=False, # 默认严格模式
    face_selection="single",
)
```

### 4.1 结果

```text
status                    matched / unknown / no_compatible_features
matches                   Top-K 不同身份候选
best_match                仅当最高分 >= threshold 时非空
threshold
top_k
checkpoint_sha256
checkpoint_format_version
extractor_version
total_features            特征库中的特征总数
compatible_features       参与比较的兼容特征数
skipped_incompatible      跳过的不兼容记录数
skip_reasons              跳过原因（identity/feature ID + 字段）
```

### 4.2 身份级聚合

对同一身份的所有兼容样本分别计算余弦相似度：

```text
identity_score = max(sample_scores)
sample_count   = 参与计算的兼容样本数
```

- 同一身份只出现一次。
- 返回该身份参与计算的样本数。
- 文档明确局限：登记样本较多的身份更容易获得较高 max 分数；max 聚合不等于
  概率，也不等于身份确认。

### 4.3 Top-K

- `top_k` 必须是正整数；拒绝 bool、0、负数、浮点数、字符串。
- 按分数降序排列。
- 同分时按 `identity_id` 字典序稳定排序。
- `matches` 返回 Top-K 候选，即使低于阈值；但低于阈值时
  `status="unknown"` 且 `best_match=None`，不会把最高候选冒充已识别身份。

### 4.4 三种状态

| 状态 | 含义 |
|---|---|
| `matched` | 至少一条兼容特征，且最高身份分数 `>= threshold`；`best_match` 非空 |
| `unknown` | 有兼容特征，但最高分 `< threshold`；`best_match=None`，候选仍返回 |
| `no_compatible_features` | 没有任何兼容特征；用 `total_features` 区分空库（0）与非空但全不兼容（>0） |

### 4.5 兼容性

每条特征必须同时满足：

- `embedding_dim == 512`
- `normalization == "l2"`
- `checkpoint_sha256 == 查询模型 SHA-256`
- `checkpoint_format_version == 查询模型 format version`
- `extractor_version == 查询模型 extractor version`

默认严格模式：遇到不兼容记录立即抛 `CompatibilityError`，消息包含
identity/feature ID 和具体不匹配字段。

显式 `skip_incompatible=True`：

- 跳过不兼容记录；
- 返回 `skipped_incompatible` 数量和 `skip_reasons`；
- 不静默忽略；
- 若没有兼容特征，`status="no_compatible_features"`。

C4 不会比较不同模型指纹或不同 extractor 协议的特征。

---

## 5. CLI 示例

### 5.1 1:1 验证

```bash
python scripts/c4_demo.py verify \
  --image-a person_a.jpg --image-b person_b.jpg \
  --checkpoint <CHECKPOINT_PATH> --detector <SCRFD_ONNX_PATH> \
  --threshold 0.42
```

输出：

```text
mode=verify
similarity=...
threshold=0.420000
is_match=True/False
checkpoint_sha256_prefix=...
checkpoint_format_version=2
extractor_version=c3-v1
```

### 5.2 1:N 检索

```bash
python scripts/c4_demo.py search \
  --image query.jpg \
  --checkpoint <CHECKPOINT_PATH> --detector <SCRFD_ONNX_PATH> \
  --database <FEATURE_DB_PATH> \
  --top-k 5 --threshold 0.42
```

输出：

```text
mode=search
status=matched/unknown/no_compatible_features
threshold=...
top_k=...
total_features=...
compatible_features=...
skipped_incompatible=...
checkpoint_sha256_prefix=...
checkpoint_format_version=2
extractor_version=c3-v1
rank=1 identity_id=... identity_name=... score=... sample_count=...
best_match=... / none
```

不输出完整 embedding，不保存照片，不硬编码本机路径。

---

## 6. 异常

| 异常 | 触发条件 |
|---|---|
| `RecognitionError` | C4 公共基类 |
| `SimilarityError` | 向量 shape/数值非法、零向量、相似度越界 |
| `ThresholdError` | 阈值非有限实数或越界、bool |
| `CompatibilityError` | 模型 SHA / format / extractor / 维度 / 归一化不匹配 |
| `SearchError` | `top_k`、`skip_incompatible` 等参数非法 |
| C2/C3 异常 | 无脸、多脸、坏图、Checkpoint/检测器错误原样透传 |

---

## 7. 隐私与安全

- 特征向量属于敏感生物识别数据；数据库应放在受控本地目录，限制文件访问权限。
- 不上传 Git、网盘或公共仓库；`.gitignore` 已忽略 `*.db`、`*.sqlite*`、
  `*.npy`、`*.npz`。
- C4 不保存照片、不写入新特征、不修改 C3 schema。
- CLI 不打印 embedding 或照片内容，只打印分数、状态和指纹前缀。
- 单次比较结果不等于验证集准确率，也不等于真实部署认证结论。

---

## 8. 已知限制

- 没有经过实验校准的通用阈值；调用者必须根据自己的数据/场景提供阈值。
- max 聚合会偏向样本较多的身份。
- 1:N 检索为线性扫描本地 SQLite 特征库，适合小规模本地场景，不是大规模
  向量数据库。
- 不提供 Top-K 之外的排序解释、拒识策略或阈值学习（后续阶段）。
- 不实现 GUI/摄像头/视频流。
- 同一 Checkpoint 指纹是特征可比较的必要条件，但不是充分条件；特征质量仍
  取决于训练数据与模型。
