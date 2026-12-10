# Stage C7-R1 只读审查报告：Manifest API 测试隔离

> 分支：`main`
> HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`
> 审查性质：只读；本报告生成前未修改测试或生产代码
> 日期：2026-12-10

---

## 1. 失败测试的具体原因

`tests/test_web_demo.py` 当前：

```text
6 passed, 1 failed
FAILED tests/test_web_demo.py::DemoManifestTest::test_manifest_api
AssertionError: 'manifest.json' != 'manifest.example.json'
```

测试逻辑：

```python
MANIFEST = DEMO_ROOT / "manifest.example.json"

with TestClient(self.app) as client:
    response = client.get("/api/demo/manifest")
    data = response.json()["data"]
    self.assertEqual(data["source"], "manifest.example.json")
    self.assertEqual(len(data["identities"]), 3)
```

但 API 真实查找顺序是：

```python
_MANIFEST_CANDIDATES = ("manifest.json", "manifest.example.json")
path = next(
    (_DEMO_ROOT / name for name in _MANIFEST_CANDIDATES
     if (_DEMO_ROOT / name).is_file()),
    None,
)
```

当前本机存在 `demo_data/manifest.json`（C6-A 匿名演示清单，5 个已知身份），
因此 API 正确地优先返回 `manifest.json`；测试仍硬编码期望 `manifest.example.json` 和 3 个身份，
所以失败。这是测试隔离问题，不是 API 业务错误。

---

## 2. Manifest API 的真实文件选择逻辑

文件：`app/api/routes/demo.py`。

```python
_DEMO_ROOT = Path(__file__).resolve().parents[3] / "demo_data"
_MANIFEST_CANDIDATES = ("manifest.json", "manifest.example.json")

def _load_manifest():
    path = next(
        (_DEMO_ROOT / name for name in _MANIFEST_CANDIDATES
         if (_DEMO_ROOT / name).is_file()),
        None,
    )
    ...
```

- 真实应用：优先 `demo_data/manifest.json`，不存在才使用 `manifest.example.json`。
- `source` 字段直接返回实际文件 `path.name`。
- `_DEMO_ROOT` 是模块级常量，没有环境变量/配置注入接口。
- 路径安全检查 `_safe_path` 也使用 `_DEMO_ROOT`。

---

## 3. 测试为什么受到本地文件影响

- `test_manifest_api` 通过 `create_app` 使用真实 `demo_data` 目录；
- 测试没有创建临时 Manifest，也没有替换 `_DEMO_ROOT`；
- 本机 C6-A 的 `demo_data/manifest.json` 存在，导致 API 返回 5 个身份、`source=manifest.json`；
- 测试断言硬编码 3 个身份和 `manifest.example.json`。

因此测试结果取决于开发者本机是否存在本地演示清单，隔离不足。

---

## 4. 需要修改的文件

| 文件 | 修改 |
|---|---|
| `tests/test_web_demo.py` | 仅在 `test_manifest_api` 中创建临时目录/临时 `manifest.json`，并 patch `app.api.routes.demo._DEMO_ROOT` 指向临时目录；断言临时清单内容 |
| `docs/reports/stage-c7-r1-manifest-test-isolation-report.md` | 新增最终报告 |

不需要修改：

- `app/api/routes/demo.py` 的文件选择优先级；
- `demo_data/manifest.json`、`manifest.example.json`、演示图片；
- 数据库、模型、C7/C7-R2 功能。

---

## 5. 最小修复方案

在测试内部：

```python
import tempfile
from unittest.mock import patch
from app.api.routes import demo as demo_route

with tempfile.TemporaryDirectory() as holder:
    root = Path(holder)
    (root / "manifest.json").write_text(json.dumps(temp_manifest))
    with patch.object(demo_route, "_DEMO_ROOT", root):
        with TestClient(self.app) as client:
            response = client.get("/api/demo/manifest")
            ...
```

- 临时目录由测试创建，测试结束自动清理。
- 临时 Manifest 内容由测试定义（3 个身份 + unknown）。
- 断言 `source="manifest.json"`、身份数量、名称、图片名均来自临时文件。
- 生产 API 行为不变；只替换测试内的模块常量。
- 不需要新增依赖或配置系统。

---

## 6. 其他受影响测试

- `test_manifest_example_is_valid`：直接读取 `manifest.example.json` 校验示例结构，不依赖 API 当前选择；可保留。
- `test_existing_demo_image_is_served`：使用项目真实 `demo_data` 临时 PNG 测试静态图片路由；不使用 Manifest API，不受影响。
- `DemoAuthTest`：LAN Token/图片路由；不使用 Manifest API，不受影响。
- C7/C7-R2 的其他测试不读取 Manifest API，不受影响。

---

## 7. 兼容性风险

| 风险 | 处理 |
|---|---|
| patch 模块常量影响并行测试 | 使用 `with patch.object(...)` 局部作用域，退出即恢复 |
| 临时 Manifest 没有真实图片 | Manifest API 只检查路径字符串，不要求图片存在；测试只验证 Manifest 响应 |
| 改变生产选择优先级 | 不修改 `demo.py`；生产仍优先 `manifest.json` |
| 影响图片路由 | 仅 patch `_DEMO_ROOT` 在 Manifest 测试作用域内；图片测试不在该作用域 |

---

**审查结论：只需修改 `test_manifest_api` 的测试隔离，生产代码无需变更。**
