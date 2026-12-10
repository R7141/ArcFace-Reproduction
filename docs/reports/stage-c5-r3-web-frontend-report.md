# 阶段 C5-R3 报告：Vue 3 Web 前端

> 分支：`main`
> 基线：C5-R2 后端完成、未提交
> 状态：前端页面、API 对接、构建与浏览器验证完成；**未 commit / push / merge**。
> 真实图片仅用于本地临时验证，未提交仓库。

---

## 1. 目标与技术栈

实现浏览器端 ArcFace-Reproduction 界面，调用 C5-R2 FastAPI：

| 项 | 值 |
|---|---|
| 框架 | Vue 3.5 |
| 语言 | TypeScript 5.7 |
| 构建 | Vite 7 |
| UI | Element Plus 2.9 |
| 路由 | Vue Router 4.5 |
| 后端 | `/api`（FastAPI） |
| 状态管理 | 组件本地状态（无需额外 store） |

前端不直接访问模型、SQLite 或执行任何推理。

---

## 2. 新增文件

```text
web/package.json
web/package-lock.json
web/tsconfig.json
web/tsconfig.node.json
web/vite.config.ts
web/index.html

web/src/env.d.ts
web/src/main.ts
web/src/App.vue
web/src/router.ts
web/src/api.ts
web/src/types.ts
web/src/style.css
web/src/components/ImagePicker.vue

web/src/views/HomeView.vue
web/src/views/DetectView.vue
web/src/views/IdentitiesView.vue
web/src/views/VerifyView.vue
web/src/views/SearchView.vue
web/src/views/DemoView.vue
web/src/views/SettingsView.vue
```

`web/node_modules/` 与 `web/dist/` 已加入 `.gitignore`，不提交构建产物。

---

## 3. 页面与 API 对接

| 页面 | 路由 | 使用 API |
|---|---|---|
| 首页 | `/` | `/api/health`、`/api/system/info`、`/api/feature-store/stats` |
| 人脸检测 | `/detect` | `/api/images/analyze` |
| 身份管理 | `/identities` | `/api/identities`、`/api/identities/{id}/register` |
| 1:1 验证 | `/verify` | `/api/recognition/verify` |
| 1:N 搜索 | `/search` | `/api/recognition/search` |
| 演示数据 | `/demo` | `/api/demo/manifest`、`/demo-data/*`、检测/验证/搜索/注册 API |
| 设置 | `/settings` | `/api/health`、`/api/system/info` |

主要交互：

- 文件选择 / 拖拽上传、图片预览、移除。
- 检测结果展示对齐图、bbox、五点、embedding 维度/norm、Checkpoint 前缀。
- 1:1 阈值必填，显示相似度/阈值/匹配/协议摘要。
- 1:N Top-K、阈值、跳过不兼容开关、候选表、unknown/no_compatible、耗时。
- 身份列表、样本数、新建身份、选择身份注册样本。
- 演示数据按身份分组；缺图显示占位；未知身份标注；注册需手动输入
  `identity_id` 确认。
- 设置页可保存/清除 LAN 访问令牌到 localStorage。

图片 Object URL 在替换/移除/组件卸载时释放；不把图片写入 localStorage。

---

## 4. 认证与安全

- API 客户端自动附加 `Authorization: Bearer <token>`（若已保存）。
- 401 时提示在“设置”页填写 LAN 令牌。
- 前端不持有模型路径或数据库路径；仅通过 API 操作。
- 不上传图片到第三方；请求只发往当前同源 `/api`。

---

## 5. 构建与类型检查

```bash
cd web
npm install
npm run typecheck
npm run build
```

结果：

```text
vue-tsc --noEmit      # 通过
vite build            # 通过
```

构建产物 `web/dist` 由 R4 的 FastAPI 静态托管。主 JS 包约 1.04 MB
（gzip ≈344 KB），Vite 提示 chunk 较大；不影响功能，后续可按需引入 Element Plus。

---

## 6. 浏览器 E2E 验证

使用真实 C5-R2 服务、真实 Checkpoint、`det_500m.onnx` 和临时 SQLite
（包含一个 astronaut 特征）执行页面操作。

### 6.1 首页

```text
服务状态：运行中
模型：已加载，维度 512
数据库：已连接
注册身份：1，特征数：1（注册后 2）
模式：local
访问地址：http://127.0.0.1:8770
```

### 6.2 人脸检测

通过页面文件上传（临时 `astronaut.png`）：

```text
det_score = 0.8000
bbox = 180.1, 60.2, 271.6, 179.7
embedding_dim = 512
L2 norm = 1.000000
Checkpoint = 1fa3aa18754f
```

对齐图、五点表格正常显示。

### 6.3 1:1 验证

两张相同 astronaut 图片，阈值 `0.99`：

```text
结果：匹配
similarity = 1.000000
threshold = 0.990000
Checkpoint = 1fa3aa18754f
```

### 6.4 1:N 搜索

同一 astronaut 查询，Top-K=5，阈值 0.99：

```text
status = matched
最佳候选 = demo-real (44fc714f...)
score = 1.000000
兼容特征 1/1，跳过 0
耗时 ≈194.4 ms
```

### 6.5 身份管理

- 列表显示 `demo-real` 与样本数。
- 通过页面选择身份、上传图片、注册成功：
  `已登记样本：3243ea41...，维度 512，norm=1.0000`，样本数从 1 更新为 2。
- 新建身份表单已渲染；API 创建已由后端测试覆盖。

### 6.6 演示数据

- 显示 Person A/B/C 与 Unknown D，各 3 张占位。
- 未放置图片时显示“图片未放置”，不报错。
- 未知身份使用“未知身份”标签；不会自动注册。
- 检测/搜索/设为 A/B/注册按钮均渲染。

### 6.7 设置

- 模式、服务/模型/数据库、设备、维度、上传上限、访问地址、Checkpoint 指纹、
  extractor 均显示。
- LAN 令牌输入、保存到本机、清除按钮可用。
- OpenAPI 文档链接存在。

### 6.8 1366×768 / 1920×1080

通过同源 iframe 固定视口验证：

```text
iframe innerWidth/innerHeight = 1366/768   # 页面布局正常，无横向滚动
iframe innerWidth/innerHeight = 1920/1080  # 页面居中，卡片/表格正常
```

截图已留存于本地浏览器导出目录，未提交仓库。

### 6.9 控制台

测试页面（首页、检测、验证等）未发现未处理前端异常；HTTP API 均返回 200。

---

## 7. 修复记录

浏览器验证发现：`ImagePicker` 子组件通过 `@change="fileA = $event"` 直接赋值
模板 ref 时，父组件状态可能不更新，导致验证/搜索/注册按钮保持禁用。已改为
显式方法 `setFileA` / `setFileB` / `setFile` / `setRegisterFile`，重新
`vue-tsc`、`vite build` 并在浏览器复测通过。

---

## 8. 已知限制

- 演示图片未提交仓库，页面默认显示占位；需按 `demo_data/README.md` 放入授权图片。
- 未实现重复注册检查（后端 R2 已记录）。
- 未实现删除身份/样本。
- 前端未引入自动化 E2E 框架；本次使用内置浏览器手动/脚本化验证。
- 完整 Element Plus 引入导致主包较大。
- 1:N 为本地 SQLite 线性扫描，适合小规模数据。

---

## 9. Git 状态

R3 文件均未提交；`web/dist`、`web/node_modules` 被忽略；`.vscode/` 未修改。
**未 commit / push / merge。**

**结论：C5-R3 前端完成，可进入 R4（已完成集成）；等待最终验收。**
