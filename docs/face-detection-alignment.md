# 人脸检测与五点对齐（阶段 C2）

本文件记录 `face_pipeline/` 的依赖、模型来源、关键点顺序依据、对齐算法、冻结
API 和测试结果。阶段 C2 只负责把普通图片变成 **112×112 RGB 人脸图**；不加载
ArcFace Checkpoint、不提取特征、不建身份库、不做 GUI。

---

## 1. 模块与职责

```text
face_pipeline/
├── __init__.py       # 对外导出
├── _image.py         # PIL / ndarray -> 连续 uint8 RGB 数组（内部）
├── aligner.py        # 五点相似变换 + 112×112 裁剪
├── detector.py       # SCRFD ONNX Runtime 适配、输出解码、NMS
├── pipeline.py       # 单张图片端到端：检测 -> 选脸 -> 对齐
└── exceptions.py     # 明确异常类型
```

边界：

| 步骤 | 归属 |
|---|---|
| 读图、检测、五点、相似变换、112×112 RGB 输出 | `face_pipeline/`（C2） |
| `/255`、mean/std、`ToTensor`、`[-1,1]` | `data_pipeline/preprocessing.py`（已冻结，C2 不改） |
| 特征提取、身份判断 | C3 及以后 |

---

## 2. 依赖

新增 `requirements-face.txt`，与训练依赖 `requirements.txt` 分开：

```text
onnxruntime>=1.20,<2
opencv-python>=4.8
```

- 在 Python **3.13.18 / Windows CPU** 上验证通过：`onnxruntime 1.32.0`，
  `CPUExecutionProvider` 可用；`opencv-python 5.1.0.95`。
- 未安装 `insightface` 包，直接使用 ONNX Runtime 读取 SCRFD 模型，避免
  `insightface` 在 Python 3.13 上的构建/依赖风险。
- 不安装 `onnxruntime-gpu`，不同时安装两个 ONNX Runtime 发行包。
- 未修改 PyTorch / TorchVision 版本，未修改 `requirements.txt`。
- 无图形界面依赖；若部署到无头 Linux，可将 `opencv-python` 换成
  `opencv-python-headless`，二者不要同时安装。

---

## 3. 检测模型

### 3.1 来源与文件

| 项 | 值 |
|---|---|
| 模型 | InsightFace **SCRFD-500M-KPS**（带五点关键点的轻量 SCRFD） |
| 官方发布包 | `buffalo_sc.zip` |
| 下载地址 | <https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip> |
| 包内文件 | `det_500m.onnx` |
| 文件大小 | `2,524,817` 字节（`det_500m.onnx`） |
| `det_500m.onnx` SHA-256 | `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a` |
| `buffalo_sc.zip` SHA-256 | `57d31b56b6ffa911c8a73cfc1707c73cab76efe7f13b675a05223bf42de47c72` |
| 官方模型表 | <https://github.com/deepinsight/insightface/tree/master/detection/scrfd> |

> 说明：SCRFD 官方页面另有一个 `SCRFD_500M_KPS` 单独下载链接（OneDrive）。
> 本环境无法连上 OneDrive，因此使用官方 GitHub Release 的 `buffalo_sc.zip`；
> 其中 `det_500m.onnx` 即同一个 SCRFD-500M 五点模型。文件名不能单独作为
> “一定有五点输出”的证据，运行时仍会检查输出数量与形状（见 §3.3）。

### 3.2 放置方式（不提交权重）

权重不得进入 Git。仓库 `.gitignore` 已忽略 `*.onnx`。本项目实际放置：

```text
ArcFace-Reproduction/
└── local_models/
    └── det_500m.onnx        # 被 *.onnx 忽略，不进入 Git
```

该文件位于仓库目录内便于本地复跑，但因 `*.onnx` 规则不会被 Git 跟踪；也可以
放在仓库外部任意路径。程序不会自动下载模型；路径不存在时抛
`ModelLoadError`。

### 3.3 运行时结构校验

`SCRFDDetector` 加载模型后读取 ONNX 元数据，并强制检查：

- 输入必须是 4 维 NCHW；动态输入默认按 `640×640` 处理。
- 输出数量只接受 **9**（3 个 stride）或 **15**（5 个 stride）；6 个输出直接
  判定为“无关键点模型”并拒绝。
- 每个 stride 的 score 数量必须等于 anchor 数，bbox 形状为 `(N,4)`，
  关键点形状为 `(N,10)`；不一致时抛 `InvalidDetectionError`。
- 关键点若含 NaN/Inf，抛 `InvalidLandmarksError`。

`buffalo_sc/det_500m.onnx` 实测输出：

```text
input.1   [1, 3, ?, ?]           # 动态 HW，默认 640×640
443/468/493   [12800, 1] [3200, 1] [800, 1]     # stride 8/16/32 score
446/471/496   [12800, 4] [3200, 4] [800, 4]     # bbox
449/474/499   [12800,10] [3200,10] [800,10]     # 5 点 keypoint
```

输出顺序与 InsightFace `insightface/model_zoo/scrfd.py` 的
`net_outs[idx]`、`net_outs[idx+fmc]`、`net_outs[idx+fmc*2]` 一致。

---

## 4. 关键点顺序依据

SCRFD 五点顺序为：

```text
0 左眼（图像左侧）  1 右眼（图像右侧）  2 鼻尖  3 左嘴角  4 右嘴角
```

依据（不是从文件名推断）：

1. `insightface/app/face_analysis.py` 把检测器返回的 `kps` 直接赋给
   `Face(kps=...)`。
2. `insightface/model_zoo/arcface_onnx.py` 直接调用
   `face_align.norm_crop(img, landmark=face.kps)`。
3. `insightface/utils/face_align.py` 的 `arcface_dst` 就是本项目的
   112×112 模板，顺序为左眼、右眼、鼻尖、左嘴角、右嘴角。

因此 SCRFD KPS 顺序与 ArcFace 112×112 模板顺序一致，无需交换点位。真实模型
在样本图上的输出也符合该顺序（左眼 x < 右眼 x，鼻尖在两眼之间偏下，左右嘴角
依次排列），见 `docs/reports/stage-c2-face-detection-alignment-report.md`。

---

## 5. 对齐算法

目标模板（RGB 图像坐标，`x` 向右、`y` 向下）：

```python
ARCFACE_112_TEMPLATE = [
    [38.2946, 51.6963],  # 左眼
    [73.5318, 51.5014],  # 右眼
    [56.0252, 71.7366],  # 鼻尖
    [41.5493, 92.3655],  # 左嘴角
    [70.7299, 92.2041],  # 右嘴角
]
```

流程：

1. `validate_landmarks`：形状必须 `(5,2)`、全部有限、不能退化（跨度或最大点距
   过小直接拒绝）。
2. `cv2.estimateAffinePartial2D(points, template)`：只允许旋转、统一缩放、平移。
3. 校验矩阵：形状 `(2,3)`、全有限、行列式 `> 0`（拒绝反射/塌缩）、尺度在合理
   范围。
4. `cv2.warpAffine(..., (112,112), INTER_LINEAR, BORDER_CONSTANT, 0)` 输出
   `uint8` RGB。
5. 失败时抛 `InvalidLandmarksError`，**不会**退化为整图 resize。

注意：`estimateAffinePartial2D` 在 OpenCV 5.x 的 `method` 参数不再接受 `0`
（会报 “Unknown or unsupported robust estimation method”），本实现使用默认的
RANSAC + 最小二乘精化（`refineIters=10`）。五点均为内点时等价于相似变换最小
二乘拟合；实测合成数据最大残差 `< 5e-5`，与 InsightFace 的
`SimilarityTransform` 语义一致。

---

## 6. 冻结 API

```python
from pathlib import Path
from face_pipeline import FaceAlignmentPipeline

pipeline = FaceAlignmentPipeline(
    model_path=Path("local_models/det_500m.onnx"),
    providers=["CPUExecutionProvider"],   # 默认即 CPU
    det_thresh=0.5,
    nms_thresh=0.4,
    input_size=None,                      # None: 用模型固定尺寸或 640×640
)

result = pipeline.process("input.jpg", face_selection="single")

result.aligned_image   # PIL.Image, RGB, 112×112
result.bbox            # (x1, y1, x2, y2)，原图坐标
result.landmarks       # np.ndarray (5,2) float32，原图坐标
result.score           # float，检测置信度
result.all_faces       # tuple[FaceDetection, ...]，本次全部检测
```

### 6.1 `FaceAlignmentPipeline`

```python
FaceAlignmentPipeline(
    model_path: str | Path | None = None,
    *,
    providers: Sequence[str] | None = None,
    det_thresh: float = 0.5,
    nms_thresh: float = 0.4,
    input_size: tuple[int, int] | None = None,
    detector: Any | None = None,   # 仅测试注入，生产不要传
) -> None

process(
    image: str | Path | PIL.Image.Image | numpy.ndarray,
    *,
    face_selection: str = "single",
) -> FaceAlignmentResult
```

### 6.2 `SCRFDDetector`

```python
SCRFDDetector(
    model_path: str | Path | None,
    *,
    providers: Sequence[str] | None = None,
    input_size: tuple[int, int] | None = None,
    det_thresh: float = 0.5,
    nms_thresh: float = 0.4,
    session: Any | None = None,    # 仅测试注入
) -> None

detect(image) -> list[FaceDetection]
```

`detect` 默认返回**全部**人脸，按 score 降序；不做“只取第一张”的静默选择。

### 6.3 `FaceDetection`

```python
FaceDetection(
    bbox: np.ndarray,       # (4,)  x1, y1, x2, y2，原图坐标
    score: float,
    landmarks: np.ndarray,  # (5, 2) 原图坐标
)
```

---

## 7. 色彩与坐标约定

| 项 | 约定 |
|---|---|
| 对外输入 | 路径、PIL Image、或 `(H,W,3)` `uint8` **RGB** ndarray |
| 内部检测输入 | 由 RGB 转 BGR 后按 InsightFace 方式 `swapRB=True` 送入模型 |
| `bbox` / `landmarks` | **原图**像素坐标，`x` 向右、`y` 向下 |
| `aligned_image` | **RGB** PIL Image，112×112 |
| 后续 Tensor | 交给 `data_pipeline.preprocessing.build_transform()`，得到 `[3,112,112] float32 [-1,1]` |

C2 输出 PIL Image，不在这里做归一化，也不重复归一化。

---

## 8. 多人脸策略与异常

`process(..., face_selection=...)`：

| 取值 | 行为 |
|---|---|
| `"single"`（默认） | 恰好 1 张脸；0 张抛 `NoFaceDetectedError`，>1 张抛 `MultipleFacesDetectedError` |
| `"largest"` | 选 bbox 面积最大者（显式选择，不静默） |
| `"highest_score"` | 选 score 最高者 |

其它取值抛 `ValueError`。任何策略下都不会默认取“第一张”。

| 异常 | 触发条件 |
|---|---|
| `ModelLoadError` | 模型路径不存在、ONNX Runtime 缺失、provider 不可用、加载失败 |
| `NoFaceDetectedError` | 没有检测到人脸 |
| `MultipleFacesDetectedError` | `single` 策略下检测到多张脸 |
| `InvalidLandmarksError` | 关键点形状/数值非法、退化、无法求出有效相似变换 |
| `InvalidDetectionError` | 模型输出数量/形状不一致、推理失败、bbox 非法 |
| `FacePipelineError` | 以上异常的公共基类 |

模型加载失败时保留原始异常（`raise ... from exc`），便于排查根因。

---

## 9. 测试

### 9.1 命令

```bash
# 合成测试（不需要模型权重；真实模型用例自动 skip）
python -m unittest tests.test_face_aligner tests.test_face_detector tests.test_face_pipeline -v

# 真实模型端到端（权重与样例不提交仓库）
ARCFACE_SCRFD_MODEL=/path/to/det_500m.onnx \
ARCFACE_FACE_SAMPLE=/path/to/face.png \
python -m unittest tests.test_face_pipeline.RealModelPipelineTest -v
```

Windows PowerShell：

```powershell
$env:ARCFACE_SCRFD_MODEL="C:\path\det_500m.onnx"
$env:ARCFACE_FACE_SAMPLE="C:\path\face.png"
python -m unittest tests.test_face_pipeline.RealModelPipelineTest -v
```

### 9.2 覆盖内容

- 对齐器：模板输入、112×112 RGB 输出、平移/旋转/缩放、矩阵方向（每个点落到
  自己的模板点）、少于五点/错误形状/NaN/Inf/退化、求解失败、反射矩阵拒绝。
- 检测器：模型缺失、加载失败保留根因、无 KPS 模型拒绝、无人脸、单脸结构、
  多脸不丢弃、非法关键点、score 数量不匹配、非法阈值。
- Pipeline：单脸、PIL/路径输入、无脸、多脸默认拒绝、`largest`、
  `highest_score`、非法策略、模型缺失、非法图像类型/形状；输出送入
  `build_transform` 后为 `[3,112,112] float32 [-1,1]`。
- 真实模型（需权重+样例）：单脸、无脸、多脸策略。

合成测试只验证几何与接口契约，不代表真实人脸检测精度。

### 9.3 本次结果

见 `docs/reports/stage-c2-face-detection-alignment-report.md` 的测试数量表。

---

## 10. 已知限制

- 真实模型测试默认 skip；未提交任何权重或人脸图片，需要本地提供路径。
- `buffalo_sc` 中的 `w600k_mbf.onnx` 是识别模型，C2 不使用。
- 训练数据 `faces_webface_112x112` 本身已预对齐；C2 的检测/对齐仅用于系统
  推理入口，**没有**用它重新处理训练集。
- SCRFD 检测阈值/输入尺寸可配置；默认值只定义在 `face_pipeline/detector.py`，
  其他模块导入，避免多处硬编码。
- 模型仅限非商业研究用途，详见 §3.1 与报告。
