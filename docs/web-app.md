# ArcFace-Reproduction 本地 Web 系统使用文档

> 阶段：C5（R2 后端、R3 前端、R4 集成、R5 演示数据）
> 形态：本机 / 可信局域网浏览器访问的本地 Web 应用
> 推理：CPU（ONNX Runtime CPUExecutionProvider + PyTorch CPU）
> 旧 Tkinter GUI 已在 R4 移除；请使用 `python -m app.api` 或启动脚本。

---

## 1. 架构

```text
浏览器（Vue 3 + TypeScript + Element Plus + Vue Router）
   |
   | HTTP / JSON / multipart
   v
FastAPI（/api）
   |
   | 单线程服务执行器
   v
RecognitionController（现有 C5 服务层）
   |
   +--> C2 SCRFD 检测 + 五点对齐
   +--> C3 ArcFace 512 维特征 + SQLite 特征库
   +--> C4 1:1 验证 / 1:N 搜索
```

- 前端只调用 API，不直接访问模型、SQLite 或执行推理。
- 所有业务调用在同一个 service thread 串行执行，SQLite 保持
  `check_same_thread=True`。
- 正式训练 Checkpoint、C2/C3/C4 核心算法未修改。

---

## 2. 环境与依赖

已验证：

- Windows 11
- Python 3.13.18（Miniconda `arcface-a`）
- Node.js 24 / npm 11
- CPU 推理，无 CUDA

安装：

```powershell
# 在已激活的 conda 环境中
pip install -r requirements.txt
pip install -r requirements-face.txt
pip install -r requirements-web.txt
```

`requirements-web.txt` 内容：

```text
fastapi>=0.115,<1
uvicorn>=0.30,<1
pydantic>=2.7,<3
python-multipart>=0.0.9
httpx>=0.27,<1
```

前端依赖（Vue / Element Plus / Vite）在 `web/package.json`，通过 npm 安装。

---

## 3. 配置模型与数据库

支持两种方式。

### 3.1 环境变量

```powershell
$env:ARCFACE_CHECKPOINT = "D:\path\to\last.pt"
$env:ARCFACE_SCRFD_MODEL = "D:\path\to\det_500m.onnx"
$env:ARCFACE_DATABASE = "D:\path\to\features.db"
$env:ARCFACE_DEVICE = "cpu"
```

可选：

| 变量 | 说明 |
|---|---|
| `ARCFACE_WEB_CONFIG` | JSON 配置文件路径（优先于上面三个路径） |
| `ARCFACE_WEB_MAX_UPLOAD_MB` | 最大上传 MiB，默认 10 |
| `ARCFACE_WEB_TEMP_DIR` | 上传临时目录 |
| `ARCFACE_WEB_CORS_ORIGINS` | 开发模式允许的前端来源，逗号分隔 |
| `ARCFACE_WEB_MODE` | `local` / `lan` |
| `ARCFACE_WEB_TOKEN` | LAN 模式访问令牌（必需） |

### 3.2 JSON 配置

```json
{
  "checkpoint_path": "D:/path/to/last.pt",
  "detector_path": "D:/path/to/det_500m.onnx",
  "database_path": "D:/path/to/features.db",
  "device": "cpu"
}
```

```powershell
$env:ARCFACE_WEB_CONFIG = "D:\path\to\web_config.json"
```

路径必须由用户按本机实际情况填写；仓库不包含模型或数据库。

---

## 4. 构建前端

```powershell
.\scripts\build_web.ps1
```

脚本执行 `npm ci`（或 `npm install`）和 `npm run build`，输出 `web/dist`。
`web/node_modules/` 与 `web/dist/` 已被 `.gitignore` 忽略。

手动等价命令：

```powershell
cd web
npm install
npm run build
```

---

## 5. 本机模式启动

```powershell
.\scripts\start_web.ps1
```

默认监听 `127.0.0.1:8000`，浏览器访问：

```text
http://127.0.0.1:8000
```

手动启动：

```powershell
$env:ARCFACE_WEB_MODE = "local"
python -m app.api --host 127.0.0.1 --port 8000
```

本机模式不要求访问令牌；仅本机可访问。

---

## 6. 局域网模式启动

仅在可信私人网络使用。

```powershell
.\scripts\start_web_lan.ps1
```

脚本会：

1. 设置 `ARCFACE_WEB_MODE=lan`；
2. 若未设置 `ARCFACE_WEB_TOKEN`，生成一次性随机令牌并只在控制台显示；
3. 检测本机 IPv4 地址；
4. 显示访问地址 `http://<局域网IP>:8000`；
5. 显示安全警告与防火墙提示；
6. 绑定 `0.0.0.0:8000`。

浏览器访问后，在“设置”页填写访问令牌；除 `/api/health` 外的 API 需要
`Authorization: Bearer <token>` 或 `X-API-Token`。`/demo-data/*` 演示图片在
LAN 模式下也需要同一令牌；前端会通过带令牌的 `fetch` 获取 Blob 后预览。

安全要求：

- 只用于可信私人网络；
- 不要做路由器端口转发；
- 不要把服务暴露到公网；
- 令牌不写入应用日志；
- 防火墙按需开放 TCP 8000，脚本不会自动以管理员权限修改防火墙。

---

## 7. 开发模式（可选）

后端：

```powershell
$env:ARCFACE_WEB_MODE = "local"
python -m app.api --host 127.0.0.1 --port 8000
```

前端 Vite：

```powershell
cd web
npm run dev
```

Vite 默认 `http://127.0.0.1:5173`，`/api` 与 `/demo-data` 代理到 8000。
生产模式由 FastAPI 直接托管 `web/dist`。

---

## 8. 页面

| 路由 | 功能 |
|---|---|
| `/` | 系统概览：服务、模型、数据库、身份数、特征数、模式、访问地址 |
| `/verify` | 两张图片 1:1 验证，阈值由设置页统一配置 |
| `/search` | 1:N 候选搜索，服务端先过滤 ≥0.5，再按相似度降序返回最多前 20 个 |
| `/settings` | 识别参数、身份管理（注册/删除）、系统信息、LAN 令牌 |

C7 后 `/detect`、`/identities`、`/demo` 不再出现在主导航；旧地址仅重定向到 `/` 或
`/settings`。人脸检测已整合进身份注册流程，演示数据 API/图片仍保留但不再有前端入口。

API 文档：

```text
http://127.0.0.1:8000/docs
```

---

## 9. 演示数据

目录：

```text
demo_data/
  manifest.example.json
  README.md
  identities/person_a|b|c/
  unknown/person_d/
```

按 `manifest.example.json` 的相对路径放置授权照片；真实照片默认不提交 Git
（`.gitignore` 已忽略图片）。也可以复制为 `manifest.json` 自定义。

未知身份不会自动注册；注册必须在页面中明确输入 `identity_id` 并确认。

---

## 10. 隐私与安全

- 图片通过浏览器上传到本机 FastAPI；不使用第三方云服务。
- 后端不保存原图；上传临时文件处理结束即删除。
- 只有用户显式“注册”才写入 SQLite 特征库；不存照片。
- 特征向量属于敏感生物识别数据，请限制数据库和备份访问权限。
- 日志不包含完整 embedding 或图片内容。
- 局域网模式必须使用令牌；不要在公共网络演示。
- 前端令牌保存在浏览器 localStorage；公共电脑使用后请清除。

---

## 11. 常见问题

| 现象 | 处理 |
|---|---|
| 页面显示“前端尚未构建” | 先运行 `.\scripts\build_web.ps1` |
| 模型/数据库未就绪 | 检查 `ARCFACE_CHECKPOINT`、`ARCFACE_SCRFD_MODEL`、`ARCFACE_DATABASE` 或 `ARCFACE_WEB_CONFIG` |
| 请求 401 | LAN 模式在“设置”页填写令牌 |
| 图片过大 | 默认 10 MiB，可调整 `ARCFACE_WEB_MAX_UPLOAD_MB` |
| 未检测到人脸/多张人脸 | 使用单人、清晰、无遮挡照片 |
| 模型不兼容 | 使用与特征库相同的 Checkpoint/extractor |
| 数据库被占用 | 关闭其他连接；服务单进程使用 SQLite |
| 其他设备无法访问 LAN | 检查 IP、防火墙 TCP 8000、是否同一网段 |

---

## 12. 当前限制

- 未实现重复注册检查（R2 未修改特征库核心；后续可增加策略）。
- 不提供删除身份/样本界面。
- 未实现摄像头、视频流、批量目录识别。
- C7 的 1:1 阈值由设置页持久化配置，默认 `0.966501`；该值来自 LFW 十折逐折阈值的算术平均，
  不是独立校准的生产部署阈值。1:N 的 `0.5` 只是候选展示下限，不是身份确认阈值。
- 1:N 为本地 SQLite 线性扫描，适合小规模特征库。
- CUDA 路径未实机验证；默认 CPU。
- 前端使用完整 Element Plus 引入，生产包较大；后续可做按需引入。

---

## 13. 测试

```powershell
# C5-R2 后端
python -m unittest tests.test_web_service tests.test_web_api tests.test_web_api_real

# 静态托管与演示数据
python -m unittest tests.test_web_static tests.test_web_demo

# 回归
python -m unittest discover -s tests -p "test_*.py"
```

真实模型测试需要：

```powershell
$env:ARCFACE_C3_CHECKPOINT = "<last.pt>"
$env:ARCFACE_SCRFD_MODEL = "<det_500m.onnx>"
$env:ARCFACE_C3_FACE_SAMPLE = "<授权样例图片>"
```
