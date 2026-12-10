# 演示数据目录（Stage C5-R5）

本目录用于组织本地演示图片。**真实照片默认不提交 Git**；仓库只提交清单示例、
说明文件和空的 `.gitkeep` 目录。

## 目录结构

```text
demo_data/
  manifest.example.json
  manifest.json              # 可选：本地复制并修改，不提交
  README.md
  identities/
    person_a/  a1.jpg a2.jpg a3.jpg
    person_b/  b1.jpg b2.jpg b3.jpg
    person_c/  c1.jpg c2.jpg c3.jpg
  unknown/
    person_d/  d1.jpg d2.jpg d3.jpg
```

## 使用步骤

1. 准备 3 个已登记身份、每个身份 3 张授权照片；准备 1 个未知身份 2～3 张照片。
2. 按 `manifest.example.json` 的相对路径把图片放入对应目录。
3. 如需自定义文件名/分组，复制为 `manifest.json` 并修改；Web 后端优先读取
   `manifest.json`，否则读取 `manifest.example.json`。
4. 启动 Web 后打开 `/demo` 页面查看。

支持 JPG / JPEG / PNG / BMP / WebP。路径必须是 `demo_data/` 内的相对路径，
不允许 `../`、绝对路径或路径穿越。

## 隐私与授权

- 只使用自己拥有或已获得明确授权的照片。
- 不要把真实照片、身份数据库或 embedding 提交到 Git/网盘/公共仓库。
- `.gitignore` 已忽略 `demo_data/**/*.jpg|jpeg|png|bmp|webp`。
- 未知身份不会自动注册；注册必须在页面中明确确认并输入 `identity_id`。
- 演示图片通过本机 Web 服务提供，不上传到第三方网络。

## 重复图片

请在放入图片前自行检查重复；C5-R5 不自动批量注册，也不会静默把未知身份加入
已知身份库。

## C6-A LFW 演示集（本地）

本机已准备一套 LFW 演示数据，清单为 `demo_data/manifest.json`（已被
`.gitignore` 忽略，不提交 Git）：

- `known/person_001..005/`：5 个已知身份，每个包含
  `register_01.jpg`、`register_02.jpg`、`query.jpg`。
- `unknown/person_006..007/`：2 个未知身份，每个包含
  `query_01.jpg`、`query_02.jpg`、`query_03.jpg`。
- `manifest.json` 保持 C5 的 `identities` + 单个 `unknown` 契约；
  `unknown.images` 共 6 张，`unknown_identities` 仅作为兼容扩展描述，
  C5 后端/前端不会读取该字段。
- 21 张图片均为 250×250 RGB 的 LFW 原图；来源、筛选、SHA-256 与
  逐图检测/对齐结果见
  `docs/reports/stage-c6-a-lfw-demo-dataset-report.md`。
- 未知身份不会被自动注册；演示时仍需在页面中明确确认。
