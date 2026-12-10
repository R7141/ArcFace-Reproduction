# 阶段 C6-A 报告：LFW 演示数据集准备

> 分支：`main`
> HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`（未 commit）
> 状态：C6-A 完成；总体结论 **PARTIAL**（数据集可用，但 LFW 获取路径偏离指定方法，见 §2、§10）。
> 未执行 `git add / commit / push / merge / reset / clean`；未进入 C6-B。

---

## 1. 目标与范围

本阶段只准备一套可复现的 LFW 演示数据，供 C5 Web `/demo` 页面使用：

- 5 个已知身份，每个 3 张：`register_01.jpg`、`register_02.jpg`、`query.jpg`。
- 2 个未知身份，每个 3 张：`query_01.jpg`、`query_02.jpg`、`query_03.jpg`。
- 合计 7 个互不相同的身份、21 张图片。
- 已知身份的 `query.jpg` 不参与注册；未知身份不注册。
- 21 张图片都必须可解码、只包含一张可用人脸、返回 5 个关键点，并成功对齐为
  112×112 RGB。
- 生成 C5 兼容的 `manifest.json`，并记录逐图 SHA-256 与来源身份映射。
- 只做到 C6-A，停止等待成员 A 复验。

---

## 2. 数据来源

### 2.1 指定来源及其不可用情况

按要求优先使用 `sklearn.datasets.fetch_lfw_people` 的原始文件路径（`filenames`），
而不是裁剪数组。实际尝试结果：

```text
fetch_lfw_people(
    data_home=<temp>/lfw_sklearn,
    funneled=False,
    color=True,
    resize=None,
    min_faces_per_person=3,
    download_if_missing=True,
)
-> sklearn ... HTTPError: HTTP Error 403: Forbidden
```

- 官方 figshare 下载地址 `https://ndownloader.figshare.com/files/5976018`
  （以及元数据 `5976012`、`5976009`、`5976006`）均返回 **HTTP 403**。
- 官方 UMass 地址 `https://vis-www.cs.umass.edu/lfw/lfw.tgz` 在本机
  **DNS 无法解析**。
- `https://huggingface.co/api/datasets?search=lfw` 连接失败。
- 尝试过 HTTP/HTTPS、浏览器 UA、Referer、HTTP/1.1，figshare 均为 403；
  不是本项目代码或阈值问题。

### 2.2 实际采用的原始 LFW 镜像

在官方源不可达的情况下，使用公开 GitHub 镜像中的原始 LFW JPEG 子集：

| 项目 | 值 |
|---|---|
| 仓库 | `coderbee/lfw-classification` |
| 文件 | `lfw-20.tar.gz` |
| 获取方式 | GitHub API blob（`Accept: application/vnd.github.raw`） |
| Blob SHA | `b8412a7f164769de0803b5008a2795f147d25842` |
| 归档大小 | `10,053,753` bytes（约 9.6 MiB） |
| 归档 SHA-256 | `b2a2144e5213e53735fad597192fca267c6de27106362abdc0e64b04f5e90ecf` |
| 内容 | 62 个身份 × 20 张 = 1,240 张 JPEG；`train` 15 张/人，`valid` 5 张/人 |
| 图片规格 | 250×250，RGB，JPEG |
| 本机缓存 | `<TEMP>/opencode/lfw_mirror/lfw20/lfw-20/`（仓库外） |

归档解压后为 `lfw-20/train/<identity>/` 与 `lfw-20/valid/<identity>/`；
本阶段只从 `train` 划分选择图片。使用前已确认这些是 LFW 原始 250×250 JPEG，
不是 LFWcrop 的 64×64 裁剪图。
另外实际测试过 LFWcrop 64×64 镜像：SCRFD 对 3 张样本全部返回
`NoFaceDetectedError`，因此明确排除，未用于演示集。

> 说明：镜像仓库本身未声明 license；LFW 原数据集仅用于本地研究/演示。
> 本阶段不提交、不再分发原始图片，也不把图片上传到第三方服务。

---

## 3. 身份选择

### 3.1 已知身份（5 个）

从镜像的 `train` 划分中选择检测/对齐稳定的身份；每个身份前两张作为注册图，
第三张作为查询图。查询图未用于注册。

| 本地 ID | 来源身份 | register_01 | register_02 | query |
|---|---|---|---|---|
| `person_001` | `Colin_Powell` | `Colin_Powell_0001.jpg` | `Colin_Powell_0002.jpg` | `Colin_Powell_0003.jpg` |
| `person_002` | `Donald_Rumsfeld` | `Donald_Rumsfeld_0001.jpg` | `Donald_Rumsfeld_0002.jpg` | `Donald_Rumsfeld_0003.jpg` |
| `person_003` | `George_W_Bush` | `George_W_Bush_0001.jpg` | `George_W_Bush_0002.jpg` | `George_W_Bush_0003.jpg` |
| `person_004` | `Gerhard_Schroeder` | `Gerhard_Schroeder_0001.jpg` | `Gerhard_Schroeder_0002.jpg` | `Gerhard_Schroeder_0003.jpg` |
| `person_005` | `Tony_Blair` | `Tony_Blair_0002.jpg` | `Tony_Blair_0003.jpg` | `Tony_Blair_0004.jpg` |

### 3.2 未知身份（2 个）

| 本地 ID | 来源身份 | query_01 | query_02 | query_03 |
|---|---|---|---|---|
| `person_006` | `Alejandro_Toledo` | `Alejandro_Toledo_0001.jpg` | `Alejandro_Toledo_0002.jpg` | `Alejandro_Toledo_0004.jpg` |
| `person_007` | `Alvaro_Uribe` | `Alvaro_Uribe_0001.jpg` | `Alvaro_Uribe_0002.jpg` | `Alvaro_Uribe_0003.jpg` |

### 3.3 排除与唯一性

- `Tony_Blair_0001.jpg`、`Alejandro_Toledo_0003.jpg` 在预检中检测到 2 张人脸，
  `face_selection='single'` 抛出 `MultipleFacesDetectedError`，因此未选用。
- 7 个来源身份互不相同；5 个已知身份之间、2 个未知身份之间、已知与未知之间
  均无重叠。
- 每个已知身份的 `register_01/02` 与 `query.jpg` 的源文件、SHA-256 均不同。
- 所有 21 个目标路径互不重复；所有 21 个 SHA-256 互不重复。

---

## 4. 目录结构

```text
demo_data/
  manifest.json                         # C6-A 本地清单（已 gitignore，不提交）
  manifest.example.json                 # C5 示例，保持原样
  README.md                             # 已补充 C6-A 本地布局说明
  known/
    person_001/
      register_01.jpg  register_02.jpg  query.jpg
    person_002/
      register_01.jpg  register_02.jpg  query.jpg
    person_003/
      register_01.jpg  register_02.jpg  query.jpg
    person_004/
      register_01.jpg  register_02.jpg  query.jpg
    person_005/
      register_01.jpg  register_02.jpg  query.jpg
  unknown/
    person_006/
      query_01.jpg  query_02.jpg  query_03.jpg
    person_007/
      query_01.jpg  query_02.jpg  query_03.jpg
  identities/person_a..c/.gitkeep       # C5 遗留空占位目录，保留
  unknown/person_d/.gitkeep             # C5 遗留空占位目录，保留
```

`demo_data/` 当前约 232 KiB，其中已知 5×3 张约 148 KiB，未知 2×3 张约 68 KiB。
所有图片均不进入 Git。

---

## 5. 质量检查

使用项目现有 C2/SCRFD 管线，不修改阈值、不修改 C2/C3/C4/C5 核心逻辑：

```python
FaceAlignmentPipeline(
    "local_models/det_500m.onnx",
    providers=["CPUExecutionProvider"],
)
result = pipeline.process(path, face_selection="single")
```

逐图检查结果：

- 21/21 张成功解码；源图均为 **250×250、RGB、JPEG**。
- 21/21 张均只检测到一张可用人脸（`face_selection="single"` 未抛异常）。
- 21/21 张均返回 **5 个关键点**，形状 `(5, 2)`、`float32`、全部有限。
- 21/21 张均成功对齐为 **112×112 RGB**。
- 检测分数范围：`0.7751` ～ `0.8581`，均值 `0.8226`。
- 21 个 SHA-256 全部唯一；未发现重复图片或重复引用。

逐图结果：

| 目标文件 | 角色 | 来源身份 | 源文件 | 检测分数 | SHA-256（前 16 位） |
|---|---|---|---|---:|---|
| `known/person_001/register_01.jpg` | register | Colin_Powell | `Colin_Powell_0001.jpg` | 0.8169 | `a4eda3cd7f4be607` |
| `known/person_001/register_02.jpg` | register | Colin_Powell | `Colin_Powell_0002.jpg` | 0.8223 | `d6b1518b016e3669` |
| `known/person_001/query.jpg` | query | Colin_Powell | `Colin_Powell_0003.jpg` | 0.8410 | `09472e75a852a441` |
| `known/person_002/register_01.jpg` | register | Donald_Rumsfeld | `Donald_Rumsfeld_0001.jpg` | 0.8151 | `45326f51ce66add9` |
| `known/person_002/register_02.jpg` | register | Donald_Rumsfeld | `Donald_Rumsfeld_0002.jpg` | 0.8025 | `f36d89331c9ac3ad` |
| `known/person_002/query.jpg` | query | Donald_Rumsfeld | `Donald_Rumsfeld_0003.jpg` | 0.8376 | `be6cf25612877dfc` |
| `known/person_003/register_01.jpg` | register | George_W_Bush | `George_W_Bush_0001.jpg` | 0.8201 | `4f19991979a6138e` |
| `known/person_003/register_02.jpg` | register | George_W_Bush | `George_W_Bush_0002.jpg` | 0.8342 | `6ff1a77e676637ae` |
| `known/person_003/query.jpg` | query | George_W_Bush | `George_W_Bush_0003.jpg` | 0.7989 | `8f6eb3092fe09fd4` |
| `known/person_004/register_01.jpg` | register | Gerhard_Schroeder | `Gerhard_Schroeder_0001.jpg` | 0.7751 | `f41ceafcb78d2faf` |
| `known/person_004/register_02.jpg` | register | Gerhard_Schroeder | `Gerhard_Schroeder_0002.jpg` | 0.8069 | `9c953a504ce46739` |
| `known/person_004/query.jpg` | query | Gerhard_Schroeder | `Gerhard_Schroeder_0003.jpg` | 0.8123 | `9473462156421dc8` |
| `known/person_005/register_01.jpg` | register | Tony_Blair | `Tony_Blair_0002.jpg` | 0.8392 | `8bb252a3eb33752d` |
| `known/person_005/register_02.jpg` | register | Tony_Blair | `Tony_Blair_0003.jpg` | 0.8124 | `7699ec17e34bf6f9` |
| `known/person_005/query.jpg` | query | Tony_Blair | `Tony_Blair_0004.jpg` | 0.8200 | `e9ecae786850c50c` |
| `unknown/person_006/query_01.jpg` | query | Alejandro_Toledo | `Alejandro_Toledo_0001.jpg` | 0.8556 | `b0a3432811271404` |
| `unknown/person_006/query_02.jpg` | query | Alejandro_Toledo | `Alejandro_Toledo_0002.jpg` | 0.8581 | `4dc2bbd9db606a7c` |
| `unknown/person_006/query_03.jpg` | query | Alejandro_Toledo | `Alejandro_Toledo_0004.jpg` | 0.8510 | `133c3dee8bae4745` |
| `unknown/person_007/query_01.jpg` | query | Alvaro_Uribe | `Alvaro_Uribe_0001.jpg` | 0.7972 | `e0a4ae12b2c2ebc6` |
| `unknown/person_007/query_02.jpg` | query | Alvaro_Uribe | `Alvaro_Uribe_0002.jpg` | 0.8413 | `c37cd73e7eaa7328` |
| `unknown/person_007/query_03.jpg` | query | Alvaro_Uribe | `Alvaro_Uribe_0003.jpg` | 0.8163 | `4d86fb5a8e28b16f` |

---

## 6. Manifest 与 C5 兼容性

### 6.1 结构

`demo_data/manifest.json` 保持 C5 契约：

```json
{
  "identities": [
    {
      "id": "person_001",
      "name": "Colin Powell",
      "images": [
        "known/person_001/register_01.jpg",
        "known/person_001/register_02.jpg",
        "known/person_001/query.jpg"
      ]
    }
  ],
  "unknown": {
    "id": "unknown_group",
    "name": "Unknown identities (2)",
    "images": [
      "unknown/person_006/query_01.jpg",
      "unknown/person_006/query_02.jpg",
      "unknown/person_006/query_03.jpg",
      "unknown/person_007/query_01.jpg",
      "unknown/person_007/query_02.jpg",
      "unknown/person_007/query_03.jpg"
    ]
  },
  "unknown_identities": [
    {
      "id": "person_006",
      "name": "Unknown person 1",
      "directory": "unknown/person_006",
      "image_count": 3
    },
    {
      "id": "person_007",
      "name": "Unknown person 2",
      "directory": "unknown/person_007",
      "image_count": 3
    }
  ]
}
```

说明：

- C5 后端只读取 `identities` 和单个 `unknown`；`unknown_identities` 是兼容扩展字段，
  仅用于记录两个未知身份，不包含重复图片路径，C5 后端/前端不会读取。
- 因为 C5 契约只有一个 `unknown` 组，两个未知身份的实际图片都放在
  `unknown.images`（共 6 张），并在目录上分为 `person_006`、`person_007`。
  这样既保持 C5 页面可展示，又不会把未知身份放进 `identities` 注册组。
- `manifest.example.json` 未被覆盖，保持 C5 原有示例。

### 6.2 Manifest 校验

校验脚本按后端同样的规则检查：

- `identities` 是列表，包含 5 个组；每组 3 张。
- `unknown.images` 是列表，包含 6 张。
- 所有路径均为 `demo_data/` 内的相对路径；无 `../`、无绝对路径、无外部 URL。
- 后缀均在 `.jpg/.jpeg/.png/.bmp/.webp` 白名单内。
- 21 个路径全部存在，21 个路径互不重复。
- 21 个 SHA-256 互不重复。
- `unknown_identities` 的 `directory` 均存在，`image_count` 均为 3；
  目录名不出现在图片路径列表中，因此没有重复引用。

结果：**PASS**。

HTTP 层验证（TestClient）：

```text
local  GET /api/demo/manifest -> 200, source=manifest.json, identities=5, unknown.images=6
local  GET /demo-data/known/person_001/register_01.jpg -> 200, image/jpeg, 7821 bytes
local  GET /demo-data/unknown/person_006/query_01.jpg -> 200, image/jpeg, 9044 bytes

LAN    GET /api/demo/manifest 无 Token -> 401
LAN    GET /api/demo/manifest Bearer -> 200
LAN    GET /demo-data/known/person_001/register_01.jpg 无 Token -> 401
LAN    GET /demo-data/known/person_001/register_01.jpg Bearer -> 200
```

C5 的 LAN 认证行为未被修改。

### 6.3 C5 专项测试的已知隔离问题

`tests/test_web_demo.py::DemoManifestTest::test_manifest_api` 硬编码了
`source == "manifest.example.json"`、`len(identities) == 3`，因此在本地
`manifest.json` 存在时会出现 **1 个失败**：

```text
tests/test_web_demo.py: 1 failed, 6 passed
AssertionError: 'manifest.json' != 'manifest.example.json'
```

将本地 `manifest.json` 临时改名后：

```text
tests/test_web_demo.py: 7 passed
```

扩展到 C5 Web 专项（`test_web_api.py`、`test_web_demo.py`、`test_web_service.py`、
`test_web_static.py`、`test_web_not_ready.py`）：

```text
有本地 manifest.json：1 failed, 45 passed, 7 subtests passed
无本地 manifest.json：46 passed, 7 subtests passed
```

这是 C5 测试对示例清单的隔离假设，不是 C6-A manifest 格式错误，也不是后端
路由错误。本阶段**没有修改** `tests/test_web_demo.py` 或任何 C5 代码；由于
`manifest.json` 已被 `.gitignore` 忽略，默认 CI/无本地清单环境仍是 46/46 通过。
若成员 A 要求“本地清单存在时也全绿”，建议在后续单独修复该测试，使其读取
当前生效清单而不是硬编码 `manifest.example.json`。

---

## 7. SHA-256 逐图记录

以下为完整 SHA-256（每行“哈希 + 相对路径”），可用于复核图片未被替换：

```text
a4eda3cd7f4be607e8dbe048c1447f8de5b025e5ca4dce7977d44186bb499584  known/person_001/register_01.jpg
d6b1518b016e3669cf8ddb16ddb62eed59e5e970bdd3f2f6328df31e96c14107  known/person_001/register_02.jpg
09472e75a852a441dd9bf0775bb18729b68cde5c95072af671367250d3ad4c41  known/person_001/query.jpg
45326f51ce66add911cea082f470f3c51d4f2b9660622cd113b9b30f63628618  known/person_002/register_01.jpg
f36d89331c9ac3ad313d9167c8c63ce3ef0c5d5c555faca3075cb814722100c8  known/person_002/register_02.jpg
be6cf25612877dfc13264339e2c7616a856d04c6c6ba83b7218fe1537e7772ff  known/person_002/query.jpg
4f19991979a6138e73fa0a75a34bcab30eaea46d3670a7047a1451c1b178e91f  known/person_003/register_01.jpg
6ff1a77e676637ae94117f1a67755fae126b0891f5d13e3cf675b8757e930a94  known/person_003/register_02.jpg
8f6eb3092fe09fd4593d446989dadea47bc4f2951566dc90193d655d93952983  known/person_003/query.jpg
f41ceafcb78d2faf147fbdd07976e9adc1aa404342c993ab5bf643a43362ecf3  known/person_004/register_01.jpg
9c953a504ce4673971b69a96c412fdeb5b80fbb9b17f3d1587cd2e8d4470e20c  known/person_004/register_02.jpg
9473462156421dc81bf4fc85c6a8199dea36ab03f2005d26daafe96b83f0362c  known/person_004/query.jpg
8bb252a3eb33752d87de3387cf942af6ff7efa4f12f4b0e7b7f3a64061a84575  known/person_005/register_01.jpg
7699ec17e34bf6f9c2808b5ff5d67fa4362ecee8b7f27d440190a2aa798c8cdd  known/person_005/register_02.jpg
e9ecae786850c50c80c1a3556da84b5457a5e9af1680154c657b4eb25c41a1f5  known/person_005/query.jpg
b0a343281127140433301aa11265a23301aa03e59229b98a88dbf3d882a386f7  unknown/person_006/query_01.jpg
4dc2bbd9db606a7cfd6fd8b34302eead9e0c2b2fd6f18213c0a3c35615347049  unknown/person_006/query_02.jpg
133c3dee8bae47453a48311bb9f2074686d772c7893c2b1625ab8ae60c8cee85  unknown/person_006/query_03.jpg
e0a4ae12b2c2ebc66c06040fba3de64c12d7e88cbf3647e173bbe24e1eb956d7  unknown/person_007/query_01.jpg
c37cd73e7eaa732886b431b76c41c8d0c83fcbcf59d657a19352db8c2af4cd87  unknown/person_007/query_02.jpg
4d86fb5a8e28b16fc6be6819d2290c97aa8f13ef964041cd329985dd715d9308  unknown/person_007/query_03.jpg
```

完整来源映射、关键点坐标、分数与源文件字段另存于仓库外：

```text
<TEMP>/opencode/c6a_lfw_mapping.json
```

该文件不提交 Git；本报告中的表格已包含复核所需的来源身份与哈希。

> 注意：本报告是本地复验记录，包含 LFW 公开身份名称。若要把报告公开发布，
> 建议先移除“来源身份”列或改成匿名 ID，避免把“本地文件 ↔ 身份”的映射表
> 与演示图片一起传播。

---

## 8. 验证与测试汇总

| 验证项 | 结果 |
|---|---|
| 21 张图片解码 | PASS（21/21） |
| 每图一张可用人脸 | PASS（21/21） |
| 每图 5 个关键点 | PASS（21/21，`(5, 2)`） |
| 对齐为 112×112 RGB | PASS（21/21） |
| 源图 250×250 RGB JPEG | PASS（21/21） |
| 7 个身份互不重叠 | PASS |
| 已知 query 未用于注册 | PASS（源文件与哈希均不同） |
| Manifest 路径安全/存在性/唯一性 | PASS（21 个路径，0 重复） |
| C5 后端 manifest 解析 | PASS（5 个已知组 + 6 张 unknown） |
| 本机模式 manifest/图片 HTTP | PASS（200） |
| LAN 模式 Token 认证 | PASS（无 Token 401；有 Token 200） |
| C5 专项测试（有本地 manifest） | 6 passed / 1 known fixture failure |
| C5 专项测试（临时移走本地 manifest） | 7 passed |
| C5 Web 专项（有本地 manifest） | 45 passed / 1 known fixture failure |
| C5 Web 专项（临时移走本地 manifest） | 46 passed |
| 未修改 C2/C3/C4/C5 核心逻辑 | PASS |
| 未修改 models/训练/数据库/deploy/.vscode | PASS |
| 未执行 Git 写操作 | PASS |

本阶段没有执行“注册/验证/搜索”业务流程，因为那会写入 SQLite 数据库，不属于
C6-A 的数据准备范围；未知身份不注册由 manifest 结构保证（只出现在 `unknown`，
不出现在 `identities`）。

---

## 9. Git 状态与改动边界

- 当前分支：`main`。
- HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`，与本阶段开始时相同。
- 未执行任何 `git add / commit / push / merge / reset / clean`。
- 工作区仍保留 C5-R2～R7 的未提交变更；C6-A 只叠加演示数据、README 说明、
  `.gitignore` 的本地清单忽略规则和本报告。

C6-A 新增/修改：

```text
demo_data/known/person_001..005/             # 15 张已知身份图片（本地，忽略）
demo_data/unknown/person_006..007/           # 6 张未知身份图片（本地，忽略）
demo_data/manifest.json                      # 本地清单（忽略，不提交）
demo_data/README.md                          # 补充 C6-A 布局说明
.gitignore                                   # 新增 demo_data/manifest.json 忽略规则（3 行）
docs/reports/stage-c6-a-lfw-demo-dataset-report.md
```

未修改：

- `models/`、训练/检查点/`data/`、SQLite schema/数据库。
- C2/C3/C4/C5 核心逻辑；`app/api/routes/demo.py`、`DemoView.vue`、`api.ts` 均未改。
- `deploy/local/`、`docker-compose.override.yml`、`.vscode/settings.json`。
- `demo_data/manifest.example.json` 保持原样。

`git status --short` 中 `demo_data/` 仍显示为未跟踪目录；图片和
`manifest.json` 已被 `.gitignore` 忽略，不会出现在普通 `git status` 中。
`git diff --check` 退出码为 0，仅有 Git 的 LF/CRLF 提示，无空白错误。

---

## 10. 结论与总体状态

### 10.1 分项结论

| 要求 | 结果 |
|---|---|
| 5 已知 + 2 未知，每个 3 张，共 21 张 | PASS |
| 已知 2 注册 + 1 查询；未知 3 查询；未知不注册 | PASS |
| 7 个身份互不相同；查询不复用注册图 | PASS |
| 原始 LFW 文件，非裁剪数组 | PASS（250×250 原始 JPEG） |
| 通过 `sklearn.datasets.fetch_lfw_people` 获取 | **FAIL**（官方 figshare/UMass 不可达，改用镜像） |
| 复用现有 SCRFD/C2 检测与对齐，不改阈值 | PASS |
| 每图可解码、单脸、5 关键点、112×112 RGB | PASS |
| C5 兼容 manifest、路径安全、无重复引用 | PASS |
| 逐图 SHA-256 与来源身份映射 | PASS |
| 不提交原始图片/映射表 | PASS（本地忽略；映射在仓库外） |
| 不修改禁用目录/C2–C5 核心逻辑 | PASS |
| 报告 | PASS |

### 10.2 总体判定

**PARTIAL。**

原因：数据集本身完整可用，21 张图片全部通过检测/对齐/关键点/路径/哈希校验，
manifest 与 C5 契约兼容；唯一未满足的是“必须通过
`sklearn.datasets.fetch_lfw_people` 从官方源获取”这一获取路径要求。官方
figshare 在本机返回 403，UMass DNS 不可达，因此使用了公开 GitHub 镜像中的
原始 250×250 LFW JPEG。该替代不改变图片的原始性，但需要成员 A 明确接受或
提供可访问的官方 `lfw.tgz`/sklearn 缓存后重跑。

### 10.3 待成员 A 决策

1. 接受当前 GitHub 镜像子集作为 C6-A 演示数据；或
2. 提供可访问的官方 `lfw.tgz`（或已下载的 sklearn 缓存），在 C6-A 范围内
   重新执行同一选择/校验流程；或
3. 要求同时修复 `tests/test_web_demo.py` 的清单隔离假设（建议单独小改动，
   不混入 C6-A 数据准备）。

在成员 A 确认前，不进入 C6-B，不开始注册/验证业务演示。

---

## 11. 停止状态

C6-A 已完成并停止：

- 21 张 LFW 演示图片已落盘，全部通过现有 SCRFD/对齐预检。
- `demo_data/manifest.json` 已生成并通过 C5 后端解析。
- 报告、哈希、来源映射、Git 状态已记录。
- **未 commit / push / merge；未进入 C6-B。**
