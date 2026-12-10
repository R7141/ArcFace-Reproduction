# 阶段 C5-R5 报告：演示数据组织

> 分支：`main`
> 状态：演示数据目录、清单、后端 API、前端页面与测试完成；**未 commit / push / merge**。
> 真实照片未提交仓库。

---

## 1. 目标

建立合法、可重复使用的本地演示数据组织方式：

- 3 个已注册身份，每个 3 张图片；
- 1 个未知身份，3 张图片；
- 清单示例、README、路径校验；
- 未知身份不自动注册；
- 真实图片默认不提交 Git。

---

## 2. 目录结构

```text
demo_data/
  manifest.example.json
  README.md
  identities/
    person_a/.gitkeep
    person_b/.gitkeep
    person_c/.gitkeep
  unknown/
    person_d/.gitkeep
```

未包含实际图片。`.gitignore` 已忽略：

```text
demo_data/**/*.jpg
demo_data/**/*.jpeg
demo_data/**/*.png
demo_data/**/*.bmp
demo_data/**/*.webp
```

用户按 `manifest.example.json` 的相对路径放入自己拥有/授权的照片即可。
`manifest.json` 可选，优先于 `manifest.example.json`。

清单示例：

```json
{
  "identities": [
    {"id": "person_a", "name": "Person A", "images": ["identities/person_a/a1.jpg", "..."]}
  ],
  "unknown": {"id": "person_d", "name": "Unknown D", "images": ["unknown/person_d/d1.jpg", "..."]}
}
```

---

## 3. 后端接口

新增 `app/api/routes/demo.py`：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/demo/manifest` | 读取 `manifest.json` 或 `manifest.example.json`，返回分组和图片 URL |
| GET | `/demo-data/{path}` | 提供 `demo_data` 内图片，仅允许图片后缀 |

安全：

- 拒绝绝对路径、`..`、路径穿越、非图片后缀；
- 只允许 `demo_data` 根目录内文件；
- manifest API 在 LAN 模式下受 Bearer 令牌保护；
- **R6 起** `/demo-data/*` 与 `/api/demo/manifest` 一样受 LAN Token 认证保护；
  前端通过带 `Authorization` 的 `fetch` 获取 Blob，再生成 Object URL 预览，
  不再使用裸 `<img src>` 直接访问受保护图片；
- 演示图片在本机模式无需 Token；LAN 模式必须携带 Bearer / X-API-Token；
- 未知身份不会被后端自动注册。

---

## 4. 前端演示页面

`/demo`：

- 按身份分组显示 Person A/B/C 与 Unknown D；
- 图片缺失时显示“图片未放置”占位；
- 每张图支持：检测、搜索、设为 A、设为 B、注册；
- A/B 选择后执行 1:1 验证；
- 注册必须手动输入 `identity_id` 并确认；
- 未知身份带“未知身份”标签，不自动加入已知身份。

---

## 5. 测试

新增 `tests/test_web_demo.py`：

```bash
python -m unittest tests.test_web_demo
```

结果：`7 tests, OK`（R6 后增加 LAN 图片认证测试）。

覆盖：

- manifest 示例结构：3 个身份 × 3 张 + 未知 3 张；
- 相对路径不含 `..`、不是绝对路径；
- `/api/demo/manifest` 返回 `source=manifest.example.json` 与 `/demo-data/...` URL；
- 缺失图片 404 `DEMO_IMAGE_NOT_FOUND`；
- 路径穿越请求 404；
- 非图片格式 404；
- 临时真实 PNG 放入 `demo_data` 后可通过 `/demo-data/<name>` 提供并返回
  `image/png`，测试后清理；
- LAN 模式 manifest/图片无 Token/错误 Token -> 401，正确 Token -> 200；
- 本机模式无 Token 图片 -> 200。

静态托管测试 `tests/test_web_static.py` 覆盖前端路由与 API 优先级。
浏览器验证 `/demo` 页面显示 4 个分组、每张图占位和操作按钮。

---

## 6. 隐私与授权

- 仓库不包含任何真实演示照片。
- 只使用自己拥有或获得明确授权的照片。
- 演示图片不通过网络上传到第三方；仅由本机/可信局域网 Web 服务读取。
- 未知身份不自动注册；用户必须显式确认。
- 数据库保存的是 512 维特征，不是照片。

---

## 7. 已知限制

- 真实演示图片需用户本地放置；仓库默认只有占位。
- 未实现自动重复图片检测/批量注册；需人工检查。
- 未实现删除身份/样本。
- 演示页面每张图单独操作，不提供批量导入。

---

## 8. Git 状态

`demo_data/` 的 README、manifest、`.gitkeep` 为新增未提交文件；真实图片被忽略；
`.vscode/` 未修改、未提交。**未 commit / push / merge。**
