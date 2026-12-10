# Stage C7-R2 报告：Web 页面布局与 1:N 搜索优化

> 分支：`main`
> HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`（未 commit）
> 日期：2026-12-10
> 性质：导航布局 + 1:N 页面布局 + candidates Top-20 规则
> 最终结论：**PASS**

---

## 1. 修改文件清单

| 文件 | 修改内容 |
|---|---|
| `web/src/App.vue` | `el-menu` 增加 `:ellipsis="false"`，保证四个入口不折叠进“更多”菜单 |
| `web/src/style.css` | `.app-header` 改为三列 grid（品牌左、导航中、右占位）；`.nav` 使用 `max-content` 居中；增加 1100/900px 响应式；新增 1:N 页面布局样式 |
| `web/src/views/SearchView.vue` | 移除右侧“搜索设置”大卡片；查询卡 + 说明/按钮 + 全宽结果；说明改为前 20 个 |
| `web/src/types.ts` | `CandidateSearchData` 增加 `max_candidates` |
| `app/services/face_service.py` | 新增 `MAX_CANDIDATE_RESULTS=20`；候选先过滤 ≥0.5，再按现有降序取前 20 |
| `app/api/routes/recognition.py` | candidates 响应增加 `max_candidates` |
| `README.md`、`docs/web-app.md` | 1:N 说明同步为“≥0.5、最多前 20” |
| `docs/reports/stage-c7-r2-readonly-audit-report.md` | 本阶段只读审查 |
| 本报告 | 新增最终报告 |

未修改：

- ArcFace/SCRFD 模型、训练/评估结果、数据库 Schema。
- 身份注册、1:1 验证、1:N 特征提取/相似度算法。
- 旧 `/api/recognition/search` 接口。
- 任何数据库、演示图片、manifest、`.vscode/settings.json`。

---

## 2. 导航栏整改结果

### 2.1 布局方式

- `.app-header` 由 flex 改为 grid：

```css
grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr);
```

- 品牌放在第 1 列左侧。
- 四个导航入口放在第 2 列（auto），`justify-self:center`，整体居中。
- 第 3 列作为等宽占位，使中间列相对视口居中，而不是相对“品牌后的剩余空间”左对齐。
- `.nav` 使用 `width:max-content`，并关闭 Element Plus 的 overflow ellipsis（`:ellipsis="false"`），确保四个入口全部显示。

### 2.2 四页面验证

在浏览器 `1000px` 视口、内容宽度 `985px` 下：

| 页面 | 导航项 | 子菜单折叠 | 导航中心 | 内容中心 | 激活项 |
|---|---|---:|---:|---:|---|
| `/` | 4 | 0 | 492.5 | 492.5 | 首页 |
| `/verify` | 4 | 0 | 492.5 | 492.5 | 1:1 人脸验证 |
| `/search` | 4 | 0 | 492.5 | 492.5 | 1:N 身份搜索 |
| `/settings` | 4 | 0 | 492.5 | 492.5 | 设置 |

四页位置一致；激活背景/文字/底部线由原 `el-menu` 主题保留。

### 2.3 窄屏验证

使用同源 iframe 模拟 `796px` 内容宽度：

- 导航四项全部显示，无 `el-sub-menu` 折叠。
- 品牌与导航上下排列（品牌 bottom `55`，导航 top `57`），无重叠。
- 导航中心 `398`，内容中心 `398`。
- 菜单项无裁切；入口间距由 12/8px 响应式 padding 缩小。

---

## 3. 1:N 页面整改结果

### 3.1 布局

已移除右侧独立的“搜索设置”大卡片。最终结构：

```text
1:N 身份搜索
查询图片卡片（全宽/居中，最大 760px）
说明文字 + 执行搜索按钮（同一行/窄屏换行）
搜索结果卡片（全宽）
```

浏览器实测（1000px 视口）：

- 查询卡宽度 `760`，高度 `519.5`。
- 说明/按钮区域宽度 `760`，高度 `32`。
- 结果区宽度 `929`，使用页面可用宽度。
- 页面无横向溢出（`body.scrollWidth` 985，内容宽 985）。
- 页面仅有两个卡片标题：“查询图片”“搜索结果”；没有“搜索设置”。

### 3.2 查询图片

- 复用现有 `ImagePicker.vue`：上传、格式/大小提示、预览、移除均保留。
- 图片预览仍由 `max-height:320px` 限制，不会按原图尺寸撑破布局。
- 未改变上传接口、格式白名单或 10 MiB 限制。

### 3.3 搜索按钮与状态

- 按钮在查询卡下方，主按钮样式。
- 无图片时禁用；搜索中 loading；完成后恢复。
- 搜索函数在 `loading` 时直接返回，防止重复点击。
- 失败显示 `el-alert` 错误。
- 未上传：显示“尚未执行搜索”。
- 有结果：显示展示下限、最多展示、候选数、兼容特征、耗时、表格。
- 无结果：显示“未找到相似度不低于 0.5 的候选身份。”
- 结果说明：仅展示 ≥0.5 前 20；排名第一不代表身份确认。

### 3.4 控件检查

- 页面没有 Top-K 输入框/滑块。
- 页面没有相似度阈值输入框。
- 仅有图片文件输入控件（`input[type=file]`）。

---

## 4. Top-20 搜索规则

### 4.1 实际服务端顺序

```text
全部已有身份候选
  -> 相似度 >= 0.5 过滤
  -> 按相似度降序排序（由现有 FaceSearcher 完成）
  -> 取前 20
  -> 返回前端
```

实现位置：`WebFaceService.search_candidates`，在过滤后执行：

```python
matches = tuple(match for match in result.matches if match.score >= min_score)
matches = matches[:MAX_CANDIDATE_RESULTS]   # 20
```

`MAX_CANDIDATE_RESULTS = 20`，不修改 `FaceSearcher` 相似度算法或旧 `/api/recognition/search`。

### 4.2 数量边界测试

使用模拟候选集合（保持降序）：

| 符合条件数量 | 返回数量 |
|---:|---:|
| 0 | 0 |
| 1 | 1 |
| 10 | 10 |
| 20 | 20 |
| 21 | 20 |
| 50 | 20 |
| 100 | 20 |

### 4.3 相似度边界

模拟分数 `0.8, 0.5, 0.499, 0.0`：

```text
返回：0.8、0.5
过滤：0.499、0.0
```

先过滤，后截 20；不是先取 20 再过滤。

### 4.4 实际 API

C6-C 数据库当前只有 5 个身份，实际 candidates 响应：

```json
{
  "display_min_score": 0.5,
  "max_candidates": 20,
  "matches": [5 个降序候选]
}
```

实际查询 `Demo Person 001` 返回 5 个候选，最高 `0.986717`，均为 ≥0.5，顺序与原有相似度排序一致。

---

## 5. 测试结果

| 测试 | 结果 |
|---|---|
| `python -m pytest -q --ignore=tests/test_web_demo.py` | **623 passed, 24 skipped, 213 subtests passed** |
| `pytest tests/test_web_api_real.py`（真实模型环境） | **1 passed** |
| `pytest tests/test_web_demo.py` | **6 passed, 1 failed**（既有 `test_manifest_api` fixture 问题） |
| `npm run typecheck` | PASS |
| `npm run build` | PASS（1632 modules；大 chunk 警告） |
| candidates Top-20 数量边界 | PASS（0/1/10/20/21/50/100） |
| 0.5 边界 | PASS（0.8/0.5 保留，0.499/0.0 过滤） |
| 导航四页居中 | PASS（四页中心均为 492.5/内容中心 492.5） |
| 窄屏 796px | PASS（四项不折叠、不重叠、居中） |
| 1:N 页面布局 | PASS（无搜索设置卡、无 Top-K/阈值、结果全宽） |
| 浏览器候选搜索 | PASS（5 个候选，降序，≥0.5，显示最多 20） |

`test_manifest_api` 失败原因与 C6-A 以来相同：测试硬编码期望 `manifest.example.json`，本地存在 `demo_data/manifest.json`；本阶段按任务要求**未修改测试或 manifest**。

---

## 6. 数据安全检查

| 对象 | 状态 |
|---|---|
| C6-C 数据库 | 仍为 5 身份/10 特征；SHA-256 `15587fea…f59c`；`integrity_check=ok`；无外键违规 |
| C6-B 原始数据库 | SHA-256 `c924d8dd…b74c7`，未变 |
| 正式数据库 | 未打开/未修改 |
| 正式 Checkpoint | SHA-256 `1fa3aa18…b8166d`，未变 |
| SCRFD | SHA-256 `5e4447f5…b8ea3a`，未变 |
| `demo_data/manifest.json` | SHA-256 `4ef64a3b…77b38c`，未变 |
| `manifest.example.json` | SHA-256 `4472a9a0…61dff`，未变 |
| C6-A 21 张图片 | 21/21 SHA-256 未变 |
| `.vscode/settings.json` | SHA-256 `b48be4a0…89850cb`，未变 |
| 测试数据库 | 使用系统临时目录；未写入 C6-C/C6-B/正式库 |

C7-R2 的浏览器/API 测试只对 C6-C 做只读查询；没有注册、删除或修改 C6-C 数据。

---

## 7. Git 状态

- 当前分支：`main`
- 修改前 HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`
- 修改后 HEAD：同一 HEAD（未 commit）
- 未执行 `git add / commit / push / merge / reset / clean`。
- `git diff --check` 退出码 `0`（仅有 LF/CRLF 提示）。
- C7-R2 修改/新增：

```text
web/src/App.vue
web/src/style.css
web/src/views/SearchView.vue
web/src/types.ts
app/services/face_service.py
app/api/routes/recognition.py
README.md
docs/web-app.md
docs/reports/stage-c7-r2-readonly-audit-report.md
docs/reports/stage-c7-r2-web-layout-search-optimization-report.md
```

工作区仍保留 C5/C6/C7 的未提交修改和未跟踪文件；未清理、未覆盖。

---

## 8. 遗留问题

1. **既有模型识别限制不变**：跨身份误接受、unknown 边界窄、0.966501 非生产校准阈值等仍存在；C7-R2 只改展示/排序规则。
2. **C6-C 只有 5 个身份**：实际 API 无法演示 21/50/100 个候选；已使用模拟候选集合验证数量边界。
3. **`test_web_demo.py` 既有 fixture 失败**：按任务要求未修改测试或 manifest。
4. **旧视图源码保留**：`DetectView.vue`、`IdentitiesView.vue`、`DemoView.vue` 不路由/不打包，但文件仍在。
5. **Top-20 截断在前端不可见**：前端显示 `最多展示：20 个`，实际数据由后端保证；如数据库后续增长，前端无需再改。

---

## 9. 结论

**C7-R2 PASS。**

- 四个导航入口整体水平居中，四个页面位置一致，激活高亮保留；796px 窄屏下不折叠、不重叠。
- 1:N 页面取消独立搜索设置大卡片，查询、说明、按钮、结果改为上下结构，结果全宽。
- 前端无 Top-K、阈值控件；保留 0.5 展示下限。
- 后端 candidates 先过滤 `>=0.5`、保持降序、再取前 20；实际 API 返回 `max_candidates=20`。
- 旧 `/api/recognition/search` 保留；C7 业务功能未回归。
- 保护文件和数据库未破坏；未执行 Git 写操作。

等待成员 A 验收；不自行 commit/push/merge。
