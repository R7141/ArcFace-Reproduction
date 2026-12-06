# 阶段 C2 报告：人脸检测与五点对齐

> 分支：`main`  
> 基线 HEAD：`e88fed0cca5988dcc9b902349f0e406d4b140fe0`  
> 状态：实现与测试完成，已按用户要求提交，等待成员 A 审查。

---

## 1. 检测模型、来源、权重与 SHA-256

| 项 | 值 |
|---|---|
| 模型 | InsightFace **SCRFD-500M-KPS**（五关键点） |
| 官方发布包 | `buffalo_sc.zip`（InsightFace v0.7 Release） |
| 下载地址 | <https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip> |
| 包内权重文件 | `det_500m.onnx` |
| 权重大小 | `2,524,817` 字节 |
| 权重 SHA-256 | `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a` |
| 发布包 SHA-256 | `57d31b56b6ffa911c8a73cfc1707c73cab76efe7f13b675a05223bf42de47c72` |
| 实际放置路径 | 仓库内 `local_models/det_500m.onnx`（被 `*.onnx` 忽略） |
| 是否提交仓库 | **否**（仅本地存在，Git 不跟踪该权重） |

**许可限制（必须保留）**：InsightFace 代码为 MIT 许可，但其官方预训练模型仅限
**非商业研究用途**。本课程设计属于学术研究场景；若未来商业使用，不能默认沿用
这些权重。

> 说明：官方 SCRFD 页面另有 `SCRFD_500M_KPS` 单独下载链接（OneDrive）。本执行
> 环境无法连接 OneDrive（`curl: (28) Failed to connect ... port 443`），因此改用
> 官方 GitHub Release 的 `buffalo_sc.zip`；其中 `det_500m.onnx` 即 SCRFD-500M
> 五点模型。运行时仍按输出数量/形状校验，不单靠文件名判断（见 §3）。

---

## 2. 依赖与 Python 3.13 安装验证

新增 `requirements-face.txt`（与训练依赖分离，未改 `requirements.txt`）：

```text
onnxruntime>=1.20,<2
opencv-python>=4.8
```

实测环境：

| 组件 | 版本 |
|---|---|
| Python | `3.13.18` |
| numpy | `2.5.4` |
| opencv-python | `5.1.0.95`（`cv2.__version__ == 5.1.0`） |
| pillow | `13.0.0` |
| torch | `2.15.0+cpu`（未改动） |
| torchvision | `0.29.2+cpu`（未改动） |
| onnxruntime | `1.32.0` |
| ONNX Runtime providers | `AzureExecutionProvider`, `CPUExecutionProvider` |

安装命令与结果：

```text
pip install "onnxruntime>=1.20,<2"
Successfully installed flatbuffers-25.12.19 onnxruntime-1.32.0 protobuf-7.36.2
```

- 未安装 `insightface` 包；直接使用 ONNX Runtime 读取 SCRFD ONNX，避免其在
  Python 3.13 上的构建风险。
- 未安装 `onnxruntime-gpu`，不存在两个发行包冲突。
- 未升级/降级 PyTorch、TorchVision 或 Python。

---

## 3. 关键点输出顺序及核对依据

顺序：`左眼(图像左) -> 右眼(图像右) -> 鼻尖 -> 左嘴角 -> 右嘴角`。

核对依据（源码级，不是文件名推断）：

1. `insightface/app/face_analysis.py`：检测结果直接构造
   `Face(bbox=bbox, kps=kps, det_score=det_score)`。
2. `insightface/model_zoo/arcface_onnx.py`：直接调用
   `face_align.norm_crop(img, landmark=face.kps, image_size=112)`。
3. `insightface/utils/face_align.py`：`norm_crop` 的目标点 `arcface_dst` 正是
   本项目 112×112 模板，顺序为左眼、右眼、鼻尖、左嘴角、右嘴角。

结论：SCRFD KPS 顺序与本项目模板顺序一致，无需交换点位。

真实模型实测（样本图，原图坐标）：

```text
kps = [[204.1, 100.6],   # 左眼（图像左）
       [246.8, 103.6],   # 右眼（图像右）
       [223.8, 129.2],   # 鼻尖
       [202.0, 139.7],   # 左嘴角
       [245.7, 142.3]]   # 右嘴角
```

左眼 x < 右眼 x，鼻尖位于两眼之间偏下，左右嘴角依次排列，与模板一致。

真实模型 ONNX 元数据（`det_500m.onnx`）：

```text
input.1 [1, 3, ?, ?]
score   [12800,1] [3200,1] [800,1]
bbox    [12800,4] [3200,4] [800,4]
kps     [12800,10] [3200,10] [800,10]
```

与 InsightFace `scrfd.py` 的 `net_outs[idx]` / `[idx+fmc]` / `[idx+fmc*2]`
读取方式一致；本实现运行时还会校验 anchor 数、bbox 形状 `(N,4)`、kps 形状
`(N,10)`。

---

## 4. 对齐模板、坐标系与变换算法

模板（RGB 图像坐标，x 向右、y 向下）：

```python
[
    [38.2946, 51.6963],  # 左眼
    [73.5318, 51.5014],  # 右眼
    [56.0252, 71.7366],  # 鼻尖
    [41.5493, 92.3655],  # 左嘴角
    [70.7299, 92.2041],  # 右嘴角
]
```

算法：

1. 校验关键点：`(5,2)`、有限值、非退化；否则 `InvalidLandmarksError`。
2. `cv2.estimateAffinePartial2D(points, template)` 求相似变换（旋转 + 统一缩放
   + 平移，禁止任意仿射形变）。
3. 校验矩阵：`(2,3)`、全有限、行列式 `> 0`（拒绝反射/塌缩）、尺度在合理范围。
4. `cv2.warpAffine` 输出 112×112 `uint8` RGB。
5. 求解失败直接报错，**不**退化为整图 resize。

坐标系：`bbox` 与 `landmarks` 均为**原图**像素坐标；`aligned_image` 为对齐后的
112×112 RGB PIL Image。

色彩约定：对外输入 RGB；内部按 InsightFace 方式转 BGR 后
`blobFromImage(..., swapRB=True)` 送入模型；输出仍为 RGB。

---

## 5. API 最终签名与示例

```python
from pathlib import Path
from face_pipeline import FaceAlignmentPipeline

pipeline = FaceAlignmentPipeline(
    model_path=Path("local_models/det_500m.onnx"),
    providers=["CPUExecutionProvider"],
    det_thresh=0.5,
    nms_thresh=0.4,
    input_size=None,
)
result = pipeline.process("input.jpg", face_selection="single")

result.aligned_image   # PIL.Image, RGB, 112×112
result.bbox            # (x1,y1,x2,y2)，原图坐标
result.landmarks       # (5,2) float32，原图坐标
result.score           # float
result.all_faces       # tuple[FaceDetection, ...]
```

```python
FaceAlignmentPipeline(
    model_path: str | Path | None = None, *,
    providers: Sequence[str] | None = None,
    det_thresh: float = 0.5,
    nms_thresh: float = 0.4,
    input_size: tuple[int, int] | None = None,
    detector: Any | None = None,
) -> None

process(
    image: str | Path | PIL.Image.Image | numpy.ndarray, *,
    face_selection: str = "single",
) -> FaceAlignmentResult

SCRFDDetector(
    model_path: str | Path | None, *,
    providers: Sequence[str] | None = None,
    input_size: tuple[int, int] | None = None,
    det_thresh: float = 0.5,
    nms_thresh: float = 0.4,
    session: Any | None = None,
) -> None

SCRFDDetector.detect(image) -> list[FaceDetection]
```

- `detector=` / `session=` 只用于测试注入，生产不要传。
- `face_selection`：`"single"`（默认，多脸报错）、`"largest"`、
  `"highest_score"`；其它值抛 `ValueError`。
- 异常：`ModelLoadError`、`NoFaceDetectedError`、`MultipleFacesDetectedError`、
  `InvalidLandmarksError`、`InvalidDetectionError`，公共基类
  `FacePipelineError`。

后续接入既有预处理（未修改其代码）：

```python
from data_pipeline.preprocessing import build_transform
tensor = build_transform()(result.aligned_image)   # (3,112,112) float32, [-1,1]
```

---

## 6. 测试命令与结果

### 6.1 合成/单元测试（不需要权重）

```bash
python -m unittest tests.test_face_aligner tests.test_face_detector tests.test_face_pipeline -v
```

结果：

```text
Ran 33 tests
OK (skipped=3)
```

- 通过：30
- 跳过：3（真实模型类；未设置 `ARCFACE_SCRFD_MODEL` / `ARCFACE_FACE_SAMPLE`）
- 失败：0

### 6.2 真实模型端到端测试

```bash
ARCFACE_SCRFD_MODEL=<det_500m.onnx> \
ARCFACE_FACE_SAMPLE=<face.png> \
python -m unittest tests.test_face_pipeline.RealModelPipelineTest -v
```

结果：

```text
Ran 3 tests
OK
```

覆盖：单脸输出 112×112 RGB 且 Tensor 为 `[3,112,112] float32 [-1,1]`；无脸抛
`NoFaceDetectedError`；同一图片左右拼接后检测到 2 张脸，默认抛
`MultipleFacesDetectedError`，`largest` / `highest_score` 正常输出。

### 6.3 全量回归

```bash
python -m unittest discover -s tests -p "test_*.py"
```

| 运行方式 | 运行 | 通过 | 跳过 | 失败 |
|---|---|---|---|---|
| 默认（未设模型环境变量） | 463 | 446 | 17 | 0 |
| 设置真实模型环境变量 | 463 | 449 | 14 | 0 |

除 C2 的 3 个真实模型用例外，其余跳过项为项目原有跳过项，与 C2 无关。全量
测试未出现失败。

---

## 7. 测试图片来源

| 项 | 值 |
|---|---|
| 文件 | `astronaut.png`（NASA 宇航员 Eileen Collins 肖像） |
| 来源 | scikit-image v0.24.0 数据目录：<https://github.com/scikit-image/scikit-image/blob/v0.24.0/skimage/data/astronaut.png> |
| 许可 | NASA 公共领域（public domain） |
| SHA-256 | `88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5` |
| 是否提交仓库 | **否**（仅本地临时目录使用） |

多脸测试图由该样本左右拼接**运行时生成**，未保存或提交；无脸测试图由纯色
`PIL.Image` 运行时生成。

---

## 8. 新增 / 修改文件

全部为新增，未修改任何既有文件：

```text
face_pipeline/__init__.py
face_pipeline/_image.py
face_pipeline/aligner.py
face_pipeline/detector.py
face_pipeline/exceptions.py
face_pipeline/pipeline.py
tests/test_face_aligner.py
tests/test_face_detector.py
tests/test_face_pipeline.py
docs/face-detection-alignment.md
requirements-face.txt
docs/reports/stage-c2-face-detection-alignment-report.md   # 本文件
```

说明：任务建议结构中的 `aligner.py` / `detector.py` / `pipeline.py` /
`exceptions.py` 均已采用；额外新增内部 `_image.py` 以避免三个模块重复实现
RGB 输入校验。未采用 `insightface` 包，因此没有该依赖。

---

## 9. Git 状态与提交记录

### 9.1 提交前快照

```text
$ git diff --stat
（空）

$ git status --short
?? docs/face-detection-alignment.md
?? face_pipeline/
?? requirements-face.txt
?? tests/test_face_aligner.py
?? tests/test_face_detector.py
?? tests/test_face_pipeline.py
```

`git status --porcelain=v1 -uall`（展开目录）：

```text
?? docs/face-detection-alignment.md
?? face_pipeline/__init__.py
?? face_pipeline/_image.py
?? face_pipeline/aligner.py
?? face_pipeline/detector.py
?? face_pipeline/exceptions.py
?? face_pipeline/pipeline.py
?? requirements-face.txt
?? tests/test_face_aligner.py
?? tests/test_face_detector.py
?? tests/test_face_pipeline.py
```

提交前 `git diff --stat` 为空，是因为所有变更都是**未跟踪的新文件**；没有对已
跟踪文件做修改。

### 9.2 提交后状态

实现提交：

```text
b04a75a feat(face-pipeline): 新增 SCRFD 人脸检测与五点对齐（阶段 C2）
12 files changed, 2060 insertions(+)
```

提交后工作区与暂存区均干净：

```text
$ git status --short
（空）

$ git diff --stat
（空）

$ git diff --cached --stat
（空）
```

权重未进入提交：

```text
$ git ls-tree -r --name-only HEAD | grep -i "\.onnx"
（无输出）

$ git check-ignore -v local_models/det_500m.onnx
.gitignore:43:*.onnx	local_models/det_500m.onnx
```

`local_models/det_500m.onnx` 位于仓库目录内，但被 `*.onnx` 忽略，未进入 Git；
本次提交只包含代码、测试和文档。本报告随后另有一次仅修改本章节的 docs 提交。

```text
分支：main
实现提交：b04a75a
上游：origin/main（main 跟踪 origin/main）
```

---

## 10. 是否触碰禁止修改文件

**没有。** 明确核对：

| 禁止项 | 是否触碰 |
|---|---|
| `data_pipeline/preprocessing.py` | 否 |
| `models/` 结构、分类头 | 否 |
| 训练器 / 优化器 / 学习率 / AMP | 否 |
| Checkpoint 保存与恢复逻辑 | 否 |
| 正式训练 YAML / 历史实验结果 | 否 |
| 六验证集评估逻辑 | 否 |
| 重新训练 ArcFace | 否 |
| 下载 / 复制训练数据集 | 否 |
| 提交第三方检测权重 | 否（权重在 `local_models/`，且 `*.onnx` 被忽略） |
| commit / push / merge | commit：已按用户要求执行（实现提交 + 本节状态修订）；push：按用户要求推送 `origin/main`；merge：否 |

未执行 `git reset --hard`、`git clean`。工作区原有的用户改动（若有）未被覆盖。

---

## 11. 验收对照

| 验收项 | 状态 | 证据 |
|---|---|---|
| 加载 SCRFD KPS，CPU 可运行 | 通过 | `onnxruntime 1.32.0` + `det_500m.onnx` 实测 |
| 检测结果含 bbox、score、5 点 | 通过 | `FaceDetection`，真实样本单脸 score≈0.80 |
| 五点顺序有证据确认 | 通过 | §3 源码链 + 实测坐标 |
| 相似变换输出 112×112 RGB | 通过 | 对齐器测试 + 真实样本输出 |
| 无脸/多脸/关键点异常明确 | 通过 | 异常类型与测试 |
| 输出进入既有预处理 | 通过 | `build_transform` -> `(3,112,112) float32 [-1,1]` |
| 对齐器单元测试 | 通过 | 11 项 |
| 真实检测端到端 | 通过 | 3 项真实模型测试 |
| 受保护文件无修改 | 通过 | §10 |
| 文档记录依赖/来源/放置/许可/API | 通过 | `docs/face-detection-alignment.md` |
| 工作区变更清单完整、提交范围正确 | 通过 | §9 |

---

## 12. 留给后续阶段的注意事项

- C3 应直接使用 `result.aligned_image` 调用 `data_pipeline.preprocessing`，
  不要重复实现归一化。
- 部署时需自行准备 `det_500m.onnx`；程序不会自动下载。
- 若未来商用，必须替换为非限制性许可的检测权重。
- 本阶段未验证检测精度指标（如 WIDER FACE），仅验证接口与端到端契约。

**报告结束。已按用户要求提交；未 push/merge；停止，等待成员 A 审查；不进入 C3。**
