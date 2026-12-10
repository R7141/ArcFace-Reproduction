# Stage C7-R2 只读审查报告：导航与 1:N 页面优化

> 分支：`main`
> HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`
> 审查性质：只读；本报告生成前未修改 C7-R2 代码
> 日期：2026-12-10

---

## 1. 当前导航组件及布局

- 导航组件：`web/src/App.vue`，四项：首页、1:1 人脸验证、1:N 身份搜索、设置。
- 样式：`web/src/style.css` 中 `.app-header`、`.brand`、`.nav`。
- 当前结构：

```html
<el-header class="app-header">
  <div class="brand">ArcFace / Reproduction · Local Web</div>
  <el-menu class="nav">四项...</el-menu>
</el-header>
```

当前 CSS：

```css
.app-header {
  display: flex;
  align-items: center;
  gap: 28px;
  padding: 0 28px;
}
.brand { min-width: 220px; }
.nav { flex: 1; border-bottom: none; }
```

因此导航是“品牌后的剩余宽度内的左对齐菜单”，不是视口整体居中。`flex: 1` 让菜单占据剩余宽度，但菜单项本身从左排列。

当前页面高亮由 Element Plus `el-menu` 的 `default-active` 控制，背景/文字/底部线保持默认主题样式。

---

## 2. 当前 1:N 页面结构

文件：`web/src/views/SearchView.vue`。

当前布局：

```html
<el-row :gutter="18">
  <el-col :span="10">查询图片卡片（ImagePicker）</el-col>
  <el-col :span="14">搜索设置卡片（规则说明 + 执行搜索）</el-col>
</el-row>
<el-card>搜索结果</el-card>
```

问题：

- 右侧“搜索设置”只有少量文字和一个按钮，却占 14/24 宽度，产生大量空白。
- 左右比例不协调，视觉重心偏左。
- 结果区域在下方，但顶部双卡片高度由图片/说明决定，留白明显。
- 当前没有独立 Top-K/阈值控件（C7 已移除），但仍保留“搜索设置”大卡片。

现有 `ImagePicker.vue` 已支持上传、预览、移除、格式/大小提示，可直接复用。

---

## 3. 当前 candidates 接口

`POST /api/recognition/candidates`：

- 文件：`app/api/routes/recognition.py`。
- 调用 `WebFaceService.search_candidates(path, min_score=0.5)`。
- 服务层：`app/services/face_service.py`：
  - `identities = self.list_identities()`
  - `top_k = max(1, len(identities))`
  - 调用现有 `search(..., threshold=0.5)`
  - 过滤 `score >= 0.5`
  - 返回 `matches`、`display_min_score`、total/compatible/checkpoint 等。
- 现有 `FaceSearcher.search_image` 已按分数降序、按身份取最高分，但只返回 `top_k`；当前用身份数量作为 top_k，因此能获取全部身份候选。

## 4. 当前 0.5 过滤与数量限制

- 服务端已过滤 `score >= 0.5`。
- **没有最多 20 个的限制**；当前返回所有 >=0.5 的身份候选。
- 顺序由 `FaceSearcher` 排序后过滤，保持降序。
- 前端 `SearchView` 直接渲染全部 `matches`，无 `slice`。

需要新增：在服务端“过滤 >=0.5 后、返回前”截取前 20 个；不能先截 20 再过滤。

---

## 5. 计划修改文件

### 前端

- `web/src/App.vue`：导航结构改为可整体居中的 grid/flex 结构。
- `web/src/style.css`：`.app-header` 改 grid 三列（左品牌、中导航、右占位），`.nav` 居中；增加窄屏媒体查询。
- `web/src/views/SearchView.vue`：取消左右双卡片，改为查询卡 + 说明/按钮 + 全宽结果区。
- `web/src/types.ts`：`CandidateSearchData` 增加 `max_candidates`（如果后端返回）。
- `web/src/api.ts`：无需改请求路径；仅类型/显示适配。

### 后端

- `app/services/face_service.py`：在 0.5 过滤后截取前 20；返回 `max_candidates`。
- `app/api/routes/recognition.py`：`candidates` 响应增加 `max_candidates`。
- 不修改 `FaceSearcher` 的算法、不改变旧 `/api/recognition/search`。

### 文档

- `docs/reports/stage-c7-r2-readonly-audit-report.md`（本文件）
- `docs/reports/stage-c7-r2-web-layout-search-optimization-report.md`（最终报告）

---

## 6. 是否需要修改后端

需要，但只改 candidates 的返回数量规则：

```text
全部身份候选
  -> score >= 0.5 过滤
  -> 已有降序排序
  -> 取前 20
  -> 返回
```

旧 `/api/recognition/search` 保持原契约不变；新的 Top-20 规则只作用于 `/api/recognition/candidates`。

---

## 7. 兼容性与风险

| 风险 | 处理 |
|---|---|
| 导航居中破坏激活高亮 | 保留 `el-menu` 的 `default-active`；只改外层布局 |
| 窄屏导航裁切/重叠 | 增加媒体查询，缩小菜单项 padding；必要时品牌与导航上下排列 |
| 1:N 页面结果过多横向溢出 | 结果表格/列表使用全宽容器，`overflow-x:auto` 表格 |
| 先截 20 再过滤 | 后端先过滤 >=0.5，再取前 20；用边界测试验证 |
| 旧搜索 API 受影响 | 不修改 `/api/recognition/search`；只改 candidates |
| 旧 C7 修改未提交 | 不执行 checkout/reset/clean；只顺序修改目标文件 |

---

## 8. 最小修改方案

1. `.app-header` 使用 `grid-template-columns: minmax(0,1fr) auto minmax(0,1fr)`，品牌靠左、导航在中列居中；窄屏媒体查询改为上下结构。
2. 1:N 页面去掉右侧 14 列卡片；查询卡全宽/居中，说明和按钮紧随其后，结果卡全宽在下方。
3. 服务层在 `matches` 过滤后 `[:20]`，并返回 `max_candidates=20`；前端显示“前 20 个”说明。
4. 用临时模拟候选集合测试 0/1/10/20/21/50/100 与 0.5/0.499 边界。
5. 构建前端、运行相关测试、更新报告；不触碰模型/数据库/演示数据/旧 API。

---

**审查结论：改动范围小且兼容；进入实施阶段。**
