# Stage C7-R1 报告：Manifest API 测试隔离修复

> 分支：`main`
> HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`（未 commit）
> 日期：2026-12-10
> 性质：仅测试隔离修复；生产 API 未修改
> 最终结论：**PASS**

---

## 1. 问题原因

`tests/test_web_demo.py::DemoManifestTest::test_manifest_api` 失败原因：

- 测试硬编码期望 `source="manifest.example.json"` 和 3 个身份。
- 真实 Manifest API 的选择优先级是：

```text
demo_data/manifest.json 优先
  -> 不存在时才使用 demo_data/manifest.example.json
```

- 当前本机存在 C6-A 的 `demo_data/manifest.json`（5 个匿名身份），所以 API 正确返回
  `source="manifest.json"` 和 5 个身份。
- 测试没有创建临时 Manifest，也没有替换 API 的 `_DEMO_ROOT`，因此测试结果受开发者本机演示文件影响。

这是测试隔离问题，不是生产 API 行为错误。

---

## 2. 修改文件

| 文件 | 修改 |
|---|---|
| `tests/test_web_demo.py` | `test_manifest_api` 使用临时目录中自建的 `manifest.json`，并在测试作用域内 patch `app.api.routes.demo._DEMO_ROOT` |
| `docs/reports/stage-c7-r1-readonly-audit-report.md` | 新增只读审查报告 |
| `docs/reports/stage-c7-r1-manifest-test-isolation-report.md` | 本报告 |

未修改：

- `app/api/routes/demo.py` 的生产 Manifest 选择逻辑；
- `demo_data/manifest.json`、`manifest.example.json`、演示图片；
- C6-C/C6-B/正式数据库；
- 模型、Checkpoint、SCRFD、C7/C7-R2 业务代码；
- 其他测试。

---

## 3. 隔离方案

`test_manifest_api` 内部：

1. 使用 `tempfile.TemporaryDirectory()` 创建临时目录。
2. 在临时目录写入测试专属 `manifest.json`（3 个 Temp 身份 + 1 个 Temp unknown）。
3. 使用 `unittest.mock.patch.object(demo_route, "_DEMO_ROOT", root)` 让 API 在该测试作用域内读取临时目录。
4. 通过 `TestClient` 请求 `/api/demo/manifest`。
5. 断言：
   - HTTP 200；
   - `source == "manifest.json"`；
   - 3 个身份；
   - 身份名称来自临时 Manifest（`Temp A/B/C`）；
   - unknown 组 3 张图片；
   - 第一张图片 path/name 来自临时 Manifest（`temp/a1.jpg` / `a1.jpg`）。
6. 退出 `with` 后自动清理临时目录，`_DEMO_ROOT` 自动恢复。

生产 API 仍优先 `demo_data/manifest.json`，不存在时才使用 example；测试仅替换模块常量，不改变运行时行为。

---

## 4. 测试结果

### 4.1 目标测试

```bash
python -m pytest -q tests/test_web_demo.py
```

```text
7 passed, 0 failed, 1 warning
```

### 4.2 完整回归

```bash
python -m pytest -q
```

```text
630 passed, 24 skipped, 4 warnings, 213 subtests passed
0 failed
```

24 个 skip 是既有的环境/模型/GPU 条件跳过，不是本阶段失败。

### 4.3 C7-R2 功能回归

- 本次只改测试文件，未改前端、后端 API、Manifest 选择逻辑或 C7-R2 candidates/Top-20 代码。
- 完整 pytest 通过，C7/C7-R2 相关后端行为未回归。
- C7-R2 的前端构建产物未被本阶段修改。

---

## 5. 数据安全检查

| 对象 | 状态 |
|---|---|
| `demo_data/manifest.json` | SHA-256 `4ef64a3b…77b38c`，未变 |
| `demo_data/manifest.example.json` | SHA-256 `4472a9a0…61dff`，未变 |
| C6-A 21 张演示图片 | 21/21 SHA-256 未变 |
| C6-C 演示数据库 | 5 身份/10 特征；SHA-256 `15587fea…f59c`；`integrity_check=ok` |
| C6-B 原始数据库 | SHA-256 `c924d8dd…b74c7`，未变 |
| 正式数据库 | 未打开/未修改 |
| 正式 Checkpoint | SHA-256 `1fa3aa18…b8166d`，未变 |
| SCRFD | SHA-256 `5e4447f5…b8ea3a`，未变 |
| `.vscode/settings.json` | SHA-256 `b48be4a0…89850cb`，未变 |

测试 Manifest 只存在于临时目录，测试结束自动删除；没有写入项目 `demo_data/`。

---

## 6. Git 状态

- 当前分支：`main`
- 修改前 HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`
- 修改后 HEAD：同一 HEAD（未 commit）
- 未执行 `git add / commit / push / merge / reset / clean`。
- 未切换分支，未清理/覆盖 C7、C7-R2 现有未提交修改。
- `git diff --check` 退出码 `0`（仅有 LF/CRLF 提示）。
- 本阶段新增：
  - `docs/reports/stage-c7-r1-readonly-audit-report.md`
  - `docs/reports/stage-c7-r1-manifest-test-isolation-report.md`
- 本阶段修改：
  - `tests/test_web_demo.py`（当前工作区中该文件本身为未跟踪 C5 测试文件）

---

## 7. 遗留问题

1. `test_manifest_example_is_valid` 仍直接验证 `demo_data/manifest.example.json` 的结构；这是示例文件的独立校验，不读取 API 当前选择，不会因本地 `manifest.json` 存在而失败。
2. `test_existing_demo_image_is_served` 仍使用项目 `demo_data` 的临时图片测试静态路由；它不使用 Manifest API，不受本问题影响。
3. C7-R2 的 `test_web_demo` 历史报告仍记录当时的 6/1 状态；本报告为最新结果，已修复为 7/0。
4. 本次没有新增生产代码或配置；若未来需要多个并行 Manifest 测试，建议复用同样的临时目录 + `_DEMO_ROOT` patch 模式。

---

## 8. 结论

**C7-R1 PASS。**

- `test_manifest_api` 已使用测试专属临时 Manifest，不再依赖本机 `demo_data/manifest.json`。
- 目标测试 7/7 通过；完整 pytest 630 passed、0 failed、24 skipped。
- 生产 Manifest API 行为未改变；C7/C7-R2 功能未回归。
- 演示数据、数据库、模型和保护文件均未变化；未执行 Git 写操作。

等待成员 A 验收；不自行 commit/push/merge。
