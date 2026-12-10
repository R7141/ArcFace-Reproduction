# Stage C6-C2 报告：本地业务功能演示

> 分支：`main`
> HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`（未 commit）
> 日期：2026-12-10
> 服务：`http://127.0.0.1:8000`，local 模式，CPU
> 最终结论：**PASS**（业务演示完成；C6-B 已知跨身份误接受仍然存在，已如实记录）

---

## 1. 演示环境

| 项目 | 值 |
|---|---|
| 操作系统 | Windows 11，Build `10.0.26300` |
| CPU | Intel Core Ultra 7 155H，16 核 / 22 线程 |
| RAM | 31.5 GB |
| Python | `3.13.18`（`arcface-a`） |
| PyTorch | `2.15.0+cpu` |
| ONNX Runtime | `1.32.0` |
| 推理设备 | CPU |
| 后端 | FastAPI + Uvicorn |
| 前端 | Vue 3 + TypeScript + Vite，FastAPI 托管 `web/dist` |
| 数据库 | `%LOCALAPPDATA%/ArcFace-Reproduction/c6-c-demo.sqlite3` |

模型：

- ArcFace：`<ARCFACE_FORMAL_RUN>/checkpoints/last.pt`
- SCRFD：`local_models/det_500m.onnx`
- Checkpoint SHA-256：`1fa3aa18754f009c6be042839225b010ff4161d10ecb8d26803f9884e1b8166d`
- SCRFD SHA-256：`5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a`

---

## 2. 数据库与注册结果

### 2.1 数据库

| 项目 | 值 |
|---|---|
| 路径 | `%LOCALAPPDATA%/ArcFace-Reproduction/c6-c-demo.sqlite3` |
| 注册前大小 / SHA | `24,576` B / `e25e5871…e812c` |
| 注册后大小 / SHA | `65,536` B / `15587feaecbed0e4eab7d87a03157424fb5b52c3bfb1eab5da17e5cbcde4f59c` |
| 重启后大小 / SHA | `65,536` B / `15587fea…f59c`（不变） |
| Schema version | `1` |
| `integrity_check` | `ok` |
| 外键检查 | 无违规 |

### 2.2 身份与样本

通过 `/identities` 页面注册 5 个身份，每个使用 2 张注册图：

| 身份 | 身份 ID | 样本数 |
|---|---|---:|
| Demo Person 001 | `2cb21a934ae8491a9a9eafbfd3756e97` | 2 |
| Demo Person 002 | `d767d9ed19c34492b4f5919028e3c6d8` | 2 |
| Demo Person 003 | `da191cd083df416fb925e11b4cf1aa55` | 2 |
| Demo Person 004 | `01c960b52e95448a9bf6c9ec8363eeae` | 2 |
| Demo Person 005 | `ed89c56cdf134e3cb47a101d1ac632f9` | 2 |

- 注册身份总数：`5`
- 注册特征总数：`10`
- 每条特征：`512` 维、有限、L2 norm `1.0`
- 每个 BLOB：`2048` bytes（512 × float32）
- 数据库统计：`5` 个身份 / `10` 条特征

注册完整性：

- 只使用每人的 `register_01.jpg`、`register_02.jpg`，未使用 `query.jpg`。
- 将 10 条 DB 特征与 15 张已知图片重新提取的特征比对，10/10 最佳匹配均落在对应身份的 `register_01/02`，余弦约 `1.0`；未发现 query 被误注册。
- 未发生重复注册或数据库写入失败。

> 说明：C5 上传层将文件保存为临时文件名，因此 `source_label` 为 `arcface_web_*.jpg`；身份关联由 `identity_id` 正确建立，不影响匹配。

---

## 3. 1:1 人脸验证

阈值：`0.966501`（诊断性，未调整）。

### 3.1 正样本（query vs 对应 register_01）

| 身份 | similarity | is_match | API 耗时 |
|---|---:|---|---:|
| Demo Person 001 | 0.972106 | True | 0.7294 s |
| Demo Person 002 | 0.973639 | True | 1.1647 s |
| Demo Person 003 | 0.991368 | True | 1.2446 s |
| Demo Person 004 | 0.987006 | True | 1.2958 s |
| Demo Person 005 | 0.981916 | True | 1.3120 s |

**正样本：5/5 通过。**

### 3.2 负样本（不同身份）

| 查询 | 注册图 | similarity | is_match | 结果 |
|---|---|---:|---|---|
| Demo Person 001 query | Demo Person 002 register_01 | 0.942005 | False | 正确拒绝 |
| Demo Person 002 query | Demo Person 003 register_01 | **0.983289** | **True** | **误接受** |
| Demo Person 003 query | Demo Person 004 register_01 | 0.960031 | False | 正确拒绝 |
| Demo Person 004 query | Demo Person 005 register_01 | 0.962109 | False | 正确拒绝 |
| Demo Person 005 query | Demo Person 001 register_01 | 0.965637 | False | 正确拒绝 |

**负样本：4/5 正确拒绝，1 次误接受。**

页面复核：

- `/verify` 页面实测 3 组正样本：001（0.972106）、003（0.991368）、005（0.981916），均显示“匹配”。
- 页面实测 3 组负样本：001→002（0.942005，不匹配）、002→003（0.983289，**匹配/误接受**）、004→005（0.962109，不匹配）。
- 误接受页面已截图：`05_verify_false_accept.jpeg`。
- 未修改阈值、图片或判定逻辑。

---

## 4. 1:N 人脸搜索

Top-K = 5，阈值 `0.966501`。

### 4.1 已知身份 query

| 查询 | status | 正确身份排名 | 最佳身份 | 最佳分数 | Top-5 分数 |
|---|---|---|---:|---|---|
| Demo Person 001 | matched | 1 | Demo Person 001 | 0.986717 | 0.986717, 0.956106, 0.954050, 0.948451, 0.946192 |
| Demo Person 002 | matched | 1 | Demo Person 002 | 0.994632 | 0.994632, 0.983289, 0.970742, 0.960906, 0.957150 |
| Demo Person 003 | matched | 1 | Demo Person 003 | 0.994283 | 0.994283, 0.980527, 0.966275, 0.962222, 0.957435 |
| Demo Person 004 | matched | 1 | Demo Person 004 | 0.987006 | 0.987006, 0.972218, 0.968154, 0.963156, 0.956001 |
| Demo Person 005 | matched | 1 | Demo Person 005 | 0.991454 | 0.991454, 0.969162, 0.965637, 0.962416, 0.955189 |

**已知身份：5/5 正确身份排名第 1。**

页面复核：

- `/search` 页面实测 3 张已知 query（001、003、005），均显示“已匹配”，正确身份排名第 1。
- 截图：`06_search_known.jpeg`。

### 4.2 未知身份 query（6 张，未注册）

| 未知图片 | status | 最高分 | 最佳匹配 |
|---|---|---:|---|
| person_006/query_01.jpg | unknown | 0.959225 | null |
| person_006/query_02.jpg | unknown | 0.962392 | null |
| person_006/query_03.jpg | unknown | 0.947189 | null |
| person_007/query_01.jpg | unknown | 0.962323 | null |
| person_007/query_02.jpg | unknown | 0.963079 | null |
| person_007/query_03.jpg | unknown | **0.965585** | null |

**未知身份：6/6 返回 `unknown`，无未知身份被强行匹配为已知身份。**

页面复核：6 张未知图片均显示“未知身份”，最高分 `0.965585`，距阈值仅 `0.000916`。截图：`02_search_unknown.jpeg`。

---

## 5. Demo 与设置页面

### 5.1 `/demo`

- 5 个已知身份：`Demo Person 001` ～ `Demo Person 005`。
- 1 个未知身份组：6 张图。
- 图片总数：21 张。
- 无 LFW 原始姓名。
- 图片正常加载，浏览器控制台无错误。
- 截图：`04_demo.jpeg`。

### 5.2 `/settings`

- 运行模式：`local`
- 服务状态：运行中
- 模型：已加载
- 数据库：已连接
- 设备：`cpu`
- 特征维度：`512`
- 访问地址：`http://127.0.0.1:8000`
- Checkpoint 指纹：`1fa3aa18754f`
- Extractor：`c3-v1`
- LAN Token 输入框为空，未保存任何 Token；页面未显示正式数据库路径。
- 截图：`03_settings.jpeg`。

---

## 6. 重启与持久化

### 6.1 操作

1. 记录重启前身份/特征和 3 个 query 的搜索结果。
2. 正常关闭服务（Ctrl+Break / lifespan）。
3. 确认端口 8000 不再监听。
4. 使用同一 `ARCFACE_DATABASE` 路径重新启动。
5. 记录重启后数据与搜索结果。
6. 执行 SQLite 完整性/外键检查。

### 6.2 结果

| 项目 | 重启前 | 重启后 | 结果 |
|---|---:|---:|---|
| 身份数量 | 5 | 5 | 一致 |
| 特征数量 | 10 | 10 | 一致 |
| 身份 ID 集合 | 5 个 | 5 个 | 完全一致 |
| 身份名称 | Demo Person 001..005 | 同前 | 一致 |
| 特征 ID 集合 | 10 个 | 10 个 | 完全一致 |
| 特征 BLOB 哈希集合 | 10 个 | 10 个 | 完全一致 |
| `integrity_check` | `ok` | `ok` | 通过 |
| 外键检查 | 无违规 | 无违规 | 通过 |
| 服务启动 | — | `6.884 s` | 正常 |
| 服务关闭 | `0.572 s` | — | 正常 |

搜索对比：

| 查询 | 重启前 | 重启后 | 分数差 |
|---|---|---|---:|
| Demo Person 001 query | matched / Demo Person 001 / 0.986717 | 同前 | 0.0 |
| Demo Person 002 query | matched / Demo Person 002 / 0.994632 | 同前 | 0.0 |
| person_006/query_01 | unknown / null | 同前 | — |

数据库 SHA-256 重启前后均为 `15587fea…f59c`；文件大小均为 `65,536` B。

---

## 7. CPU 性能记录

| 项目 | 结果 |
|---|---:|
| C6-C 数据库初始化 | `0.0095 s` |
| 首次服务启动到健康 | `6.9 s` |
| 重启服务启动到健康 | `6.884 s` |
| 模型单独加载 | `0.9334 s` |
| 健康检查（3 次） | `2.5–2.8 ms`，均值 `2.7 ms` |
| 首页 HTTP 响应 | `91.4 ms` |
| `/api/images/analyze`（3 图） | `0.5473–0.6663 s`，均值 `0.6193 s` |
| 1:1 正样本 API | `0.7294–1.3120 s`，均值 `1.1493 s` |
| 1:1 负样本 API | `1.2412–1.2866 s`，均值 `1.2675 s` |
| 1:N 已知搜索 API | `0.6277–0.6844 s`，均值 `0.6445 s` |
| 1:N 未知搜索 API | `0.6248–0.7128 s`，均值 `0.6621 s` |
| 页面 1:N 搜索显示耗时 | `283.4–359.0 ms` |
| 服务 RSS（注册后/重启后） | `约 511.8 MB / 511.7 MB` |

均为本机 CPU 单次演示记录，不是 GPU 性能或正式基准。

---

## 8. 页面操作与截图

截图目录：

```text
<TEMP>/opencode/c6-c/screenshots/
```

| 文件 | 内容 |
|---|---|
| `01_identities.jpeg` | 身份列表：5 个 Demo Person，每行样本数 2 |
| `02_search_unknown.jpeg` | 未知身份搜索：`unknown`，最高分 0.965585 |
| `03_settings.jpeg` | 设置页：local、CPU、512 维、数据库已连接 |
| `04_demo.jpeg` | Demo 页：5 个匿名身份 + 未知组，共 21 张图 |
| `05_verify_false_accept.jpeg` | 1:1 误接受：0.983289 > 0.966501 |
| `06_search_known.jpeg` | 已知身份搜索：Demo Person 001 排名第 1，0.986717 |

截图未包含 Token、正式数据库路径或原始 LFW 姓名。

---

## 9. 问题清单

1. **已知模型限制**：`Demo Person 002 query` vs `Demo Person 003 register_01` 相似度 `0.983289`，高于阈值 `0.966501`，1:1 负样本出现 1 次误接受。该结果与 C6-B 一致，未隐藏、未改阈值。
2. 未知身份最高分 `0.965585` 距阈值仅 `0.000916`，拒识边界较窄。
3. 浏览器自动化在“创建”按钮上出现一次坐标点击失败；改用 DOM click 后成功，未产生重复身份或额外数据。
4. C5 上传层使用临时文件名作为 `source_label`，不影响身份关联，但降低按原始文件名追溯的便利性。
5. 未发现服务启动、数据库写入、搜索、UI 阻断性错误。

---

## 10. 保护检查

| 文件/对象 | 结果 |
|---|---|
| Git 写操作 | 无 |
| 分支 / HEAD | `main` / `7aa27301…`，未变 |
| 正式 Checkpoint | SHA-256 `1fa3aa18…b8166d`，未变 |
| SCRFD ONNX | SHA-256 `5e4447f5…b8ea3a`，未变 |
| `demo_data/manifest.json` | SHA-256 `4ef64a3b…77b38c`，未变 |
| `manifest.example.json` | SHA-256 `4472a9a0…61dff`，未变 |
| C6-A 21 张图片 | 21/21 SHA-256 未变 |
| `.vscode/settings.json` | SHA-256 `b48be4a0…89850cb`，未变 |
| C6-B 原始数据库 | SHA-256 `c924d8dd…b74c7`，未变 |
| C6-C 数据库 | 仅注册 5 身份/10 特征；未删除、未重建 |
| 正式数据库 | 未打开、未修改 |
| 业务代码/配置/前端 | 未修改 |

---

## 11. 最终结论

**PASS**（C6-C2 业务演示完成）。

- 5 个身份、10 条注册特征成功；数据库 5/10，integrity/外键检查通过。
- 1:1 正样本 5/5；负样本 4/5，1 次误接受已如实记录。
- 1:N 已知身份 5/5 排名第 1；6/6 未知图片返回 `unknown`。
- Demo 页面 21 张图片、5 个匿名身份 + 1 个未知组；设置页显示 local/CPU/512 维。
- 重启前后身份/特征/搜索分数一致，数据库持久化正常。
- 服务当前仍运行在 `http://127.0.0.1:8000`，未进入 C6-C3，未执行 Git 写操作。

**等待成员 A 验收 C6-C2。**
