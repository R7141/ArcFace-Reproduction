# 人脸识别 GUI 使用文档（阶段 C5）

本文件说明如何在本机启动 ArcFace 人脸识别 GUI，配置模型与特征库，执行单图识别、
1:1 验证、1:N 检索和身份/样本管理。

> GUI 框架：Python 标准库 **Tkinter 8.6**（ttk）。
> 新增依赖：**无**。
> 当前已验证环境：Windows + Python 3.13.18 + CPU。

---

## 1. 依赖与安装

GUI 使用 Python 标准库 Tkinter，不需要额外 `pip install`。运行前确认已有：

```bash
pip install -r requirements.txt
pip install -r requirements-face.txt
```

- `requirements.txt`：torch / torchvision / numpy / pillow / scipy / sklearn /
  PyYAML / tqdm。
- `requirements-face.txt`：onnxruntime / opencv-python（C2 检测器）。
- Tkinter 随 Python 安装；本机 `tkinter.TkVersion == 8.6`。

检查 Tkinter：

```bash
python -c "import tkinter; print(tkinter.TkVersion)"
```

---

## 2. 启动

在仓库根目录：

```bash
python -m app
```

可选 JSON 配置预填：

```bash
python -m app --config local_models/gui_config.json
```

查看帮助：

```bash
python -m app --help
```

Windows PowerShell 示例：

```powershell
cd A:\桌面\ArcFace-Reproduction
python -m app
```

> 首次启动不会自动扫描目录、不会自动加载模型、不会自动识别任何图片。

### 2.1 后台任务与安全关闭

- GUI 使用**单一持久后台 worker 线程**串行执行所有业务调用：
  初始化、检测/特征提取、1:1、1:N、身份列表/创建/注册，以及关闭 Controller。
- `SQLiteFeatureStore` 的创建、读写和关闭都在同一个 worker 线程内完成；
  SQLite 保持默认 `check_same_thread=True`，没有跨线程共享连接。
- 业务任务执行期间按钮禁用，避免并发推理或并发写库。
- 关闭窗口时：
  - 若没有任务运行，立即请求 worker 关闭 Controller 与数据库；
  - 若任务正在运行，会等待当前任务结束，再在 worker 线程内关闭资源；
  - 关闭期间禁止新任务，状态栏显示“正在安全关闭...”；
  - worker 退出后才销毁窗口；
  - 用户取消退出时，应用继续正常工作。
- Tk 控件和对话框只在 Tk 主线程操作；worker 只执行 controller 调用并通过结果
  队列回传。

---

## 3. 配置

### 3.1 系统配置页

| 配置项 | 说明 |
|---|---|
| Checkpoint 路径 | 项目 v2 `.pt` 文件；必须是 `head_type=arcface` |
| SCRFD ONNX 路径 | C2 五关键点检测模型，例如 `det_500m.onnx` |
| SQLite 特征库路径 | 用户指定；不存在时自动初始化 |
| 设备 | `cpu`（已验证）；`cuda` / `cuda:N`（需 CUDA 可用） |

点击 **初始化 / 重新加载** 后：

- 加载 `FaceRecognizer`（C3）与 `SQLiteFeatureStore`（C3）；
- 显示 Checkpoint 摘要：format version、epoch、global_step、SHA 前缀、
  embedding dim、extractor version、device；
- 成功后其他页面的操作按钮才会启用。

### 3.2 可选 JSON 配置

```json
{
  "checkpoint_path": "local_models/last.pt",
  "detector_path": "local_models/det_500m.onnx",
  "database_path": "local_models/features.db",
  "device": "cpu"
}
```

JSON 只保存路径和设备，不保存照片、embedding 或模型权重内容。路径需由用户按本机
实际位置填写。

---

## 4. 单图识别

1. 打开 **单图识别** 页。
2. 点击 **浏览...** 选择一张图片（JPG/PNG/BMP/WebP）。
3. 原图预览显示后，点击 **检测并提取特征**。
4. 结果展示：
   - 检测状态、det_score、bbox；
   - 112×112 对齐图预览；
   - embedding 维度与 L2 norm；
   - Checkpoint 指纹前缀、format version、extractor version。

无人脸、多张人脸、图片损坏、检测器/模型错误都会弹出明确提示。

---

## 5. 1:1 人脸验证

1. 打开 **1:1 验证** 页。
2. 分别选择图片 A、图片 B。
3. 输入阈值。**阈值必填**，例如 `0.42` 只是示例，不是推荐值。
4. 点击 **执行 1:1 验证**。
5. 查看：
   - `similarity`；
   - `threshold`；
   - 匹配 / 不匹配；
   - Checkpoint / format / extractor 摘要。

判定规则为 `similarity >= threshold`。无脸、多脸、坏图、模型协议不一致都会明确
提示，不会伪装成“不匹配”。

> 相似度是余弦分数，不是概率，也不等于真实部署认证结论。

---

## 6. 1:N 身份检索

1. 打开 **1:N 检索** 页。
2. 选择查询图片。
3. 设置 Top-K（默认 5）和阈值（必填）。
4. 可选勾选 **跳过不兼容特征**。
5. 点击 **执行 1:N 检索**。

结果：

- `status`：`matched` / `unknown` / `no_compatible_features`；
- 总特征数、兼容特征数、跳过数量；
- 候选身份排名、identity_id、姓名、相似度、样本数；
- `best_match` 仅在达到阈值时显示；
- 跳过原因显示在“跳过原因”区域。

阈值以下只显示候选，不会标记为已识别。

---

## 7. 特征库

打开 **特征库** 页：

- **刷新身份列表**：显示 identity_id、姓名、样本数。
- **新建身份**：输入姓名后点击“创建身份”。
- **注册人脸样本**：
  1. 在身份列表选中一个身份；
  2. 选择图片；
  3. 点击“登记到选中身份”；
  4. 成功后会刷新样本数。

注册会调用 C3 `FaceRecognizer` 提取 512 维特征，并通过
`SQLiteFeatureStore.add_feature()` 写入数据库。C5 **不提供删除身份/样本**，也不
提供数据库文件编辑入口；如需删除，请使用受控脚本并先备份。

---

## 8. 常见错误与排查

| 提示 | 可能原因 | 处理 |
|---|---|---|
| Checkpoint 不存在或不是文件 | 路径错误 | 检查 `.pt` 路径 |
| 检测器模型加载失败 | ONNX 路径错误或模型不是 KPS | 使用 `det_500m.onnx` 等 KPS 模型 |
| 模型契约不满足 / Checkpoint 加载失败 | 非 v2 或 `head_type != arcface` | 使用正式 ArcFace v2 Checkpoint |
| 设备不可用 | 请求 cuda 但 CUDA 不可用 | 改用 `cpu` |
| 未检测到人脸 | 图片无人脸/过小/遮挡 | 更换图片 |
| 检测到多张人脸 | 图片含多人 | 使用单人照片 |
| 模型或特征协议不兼容 | 特征库来自不同 Checkpoint/extractor | 使用同一模型重新登记 |
| 特征库操作失败 | 路径无权限、数据库被占用、schema 不兼容 | 检查路径/权限/关闭其他连接 |
| 图片无法解码 | 文件损坏或格式不支持 | 换 JPG/PNG/BMP |
| 阈值/参数无效 | 空值、NaN、越界、Top-K 非正整数 | 输入合法数值 |

详细堆栈写入 `logs/gui.log`；日志不包含照片内容或完整 embedding。

---

## 9. CPU / GPU 支持

- 本机为 CPU 环境，已真实验证：模型加载、检测对齐、特征提取、1:1、1:N、
  注册与检索。
- 代码支持 `cuda` / `cuda:N`，但本机 `torch.cuda.is_available()` 为 `False`，
  未实机验证 CUDA 路径；请求 CUDA 不可用会明确报错，不会静默回退 CPU。
- 没有对 GPU 性能或显存占用做 C5 承诺。

---

## 10. 隐私说明

- GUI 不访问网络，不上传图片、embedding 或数据库。
- 预览图片只在内存中显示；C5 不保存原始照片或裁剪图。
- 只有用户显式点击“登记到选中身份”才会写入 SQLite 特征。
- SQLite 数据库保存的是 512 维特征和必要元数据，属于敏感生物识别数据；
  请放在受控本地目录，限制访问权限，不上传 Git/网盘/公共仓库。
- 日志文件 `logs/gui.log` 只记录异常摘要/堆栈，不含照片内容或完整 embedding。
- C5 不提供删除或数据库文件编辑入口。

---

## 11. 当前限制

- 不提供摄像头、视频流、批量目录识别。
- 不提供删除身份/样本界面。
- 不提供阈值实验校准；阈值由用户按场景自行设置。
- 1:N 为本地 SQLite 线性扫描，适合小规模特征库。
- GUI 为单进程桌面演示，不承诺多用户并发。
- CUDA 路径未实机验证。
