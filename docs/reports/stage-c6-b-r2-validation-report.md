# Stage C6-B-R2 报告：演示数据匿名化与补充验证

> 分支：`main`
> HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`（未 commit）
> 日期：2026-12-10
> 性质：数据匿名化 + 只读补充验证 + 报告措辞修正
> 最终结论：**R2_COMPLETE**

---

## 1. 执行环境

| 项目 | 值 |
|---|---|
| 操作系统 | Windows 11，Build `10.0.26300` |
| CPU | Intel Core Ultra 7 155H，16 核 / 22 线程 |
| RAM | 31.5 GB |
| Python | `3.13.18`（`arcface-a`） |
| PyTorch | `2.15.0+cpu` |
| ONNX Runtime | `1.32.0` |
| CUDA | 不可用 |
| 推理设备 | CPU |

本阶段未安装依赖，未修改模型，未重新训练，未重新运行六个正式验证集。

---

## 2. Git 分支、HEAD 与工作区状态

```text
branch: main
HEAD:   7aa27301fb3cb637787d3b5698d3cdf7c6d99a27
```

执行前工作区已包含 C5-R2～R7、C6-A、C6-B、C6-B-R1 的未提交变更；本阶段未清理、未覆盖、未切换分支。

- 未执行 `git add / commit / push / merge / reset / clean`。
- `demo_data/` 整体仍为未跟踪目录；其图片和 `manifest.json` 仍被 `.gitignore` 忽略。
- 本阶段只允许新增/修改 R2 报告、`demo_data/manifest.json` 的 5 个名称字段，以及 C6-B 报告的阈值措辞。

最终检查：

```text
git status --short  -> 仍显示原有 C5/C6 未提交项；R2 报告为新增未跟踪文件
git diff --stat     -> 仅原有 C5 tracked 变更
git diff --check    -> 退出码 0（仅 LF/CRLF 提示）
```

未执行 Git 写操作。

---

## 3. 修改文件清单

| 文件 | 修改前 SHA-256 | 修改后 SHA-256 | 修改内容 |
|---|---|---|---|
| `demo_data/manifest.json` | `4571700ebc33668fdc563592efd94dffd1e4caaff5ea6f9da2e31b62fd87fe6e` | `4ef64a3b72af88f3c8b4eba05682984c9474fce1d52874e5dc9cad22f477b38c` | 仅 5 个已知身份 `name` 字段匿名化 |
| `docs/reports/stage-c6-b-e2e-test-report.md` | `c076a28216c9aa9cc05bb010ca7727104a432c363fb29be667344f00faf16eae` | `782cf96936f457e1c9e8d4defbd7e2572434bf7136f9b016ae4b5da68548c312` | 仅阈值来源/适用性措辞 |
| `docs/reports/stage-c6-b-r2-validation-report.md` | 不存在 | 本文件 | 新增 R2 报告 |

未修改：

- C6-A 的 21 张图片；
- `demo_data/manifest.example.json`；
- `demo_data/README.md`；
- C2/C3/C4/C5 代码、前端、测试、配置；
- 正式 Checkpoint、SCRFD、六个正式验证集及评估结果；
- 正式 SQLite 数据库、C6-B 原始独立数据库；
- `deploy/local/`、`docker-compose.override.yml`、`.vscode/settings.json`。

---

## 4. Manifest 匿名化前后对比

### 4.1 映射

| 身份 ID | 修改前 | 修改后 |
|---|---|---|
| `person_001` | 原 LFW 姓名（已移除） | `Demo Person 001` |
| `person_002` | 原 LFW 姓名（已移除） | `Demo Person 002` |
| `person_003` | 原 LFW 姓名（已移除） | `Demo Person 003` |
| `person_004` | 原 LFW 姓名（已移除） | `Demo Person 004` |
| `person_005` | 原 LFW 姓名（已移除） | `Demo Person 005` |

本报告不重复列出被移除的原始姓名；C6-A 的本地映射仅供内部复核，不应与演示图片一起公开发布。

### 4.2 结构一致性验证

修改使用精确字段替换，只改 5 个 `identities[].name`。验证结果：

- JSON 可正常解析。
- 5 个已知身份名称均为 `Demo Person 001..005`。
- 5 个身份 ID 完全不变：`person_001` ～ `person_005`。
- 15 个已知图片路径完全不变，注册图/query 对应关系不变。
- `unknown` 组内容完全不变（6 张图）。
- `unknown_identities` 扩展字段完全不变。
- 21 张图片 SHA-256 与 C6-A 记录完全一致（21/21）。
- 将当前 manifest 的 5 个新名称逆映射回原名称后，重建文本 SHA-256 为 `4571700e...`，与修改前 SHA-256 完全一致，证明除 5 个 `name` 外没有其他字节变化。

当前 manifest 大小 `1,871` bytes（修改前 `1,863` bytes）。

---

## 5. API 匿名化验证

使用正式 C5 Web 服务、本机回环地址和 C6-B 独立数据库的安全副本，只读请求：

```text
GET /api/demo/manifest
```

结果：

| 项目 | 结果 |
|---|---|
| HTTP 状态 | `200` |
| 已知身份名称 | `Demo Person 001` ～ `Demo Person 005` |
| 原始 LFW 姓名是否出现 | 否 |
| 未知身份图片数 | `6` |
| 未知身份组是否正常 | 是 |
| 服务模式 | `local`，`127.0.0.1:8000` |

API 未修改；匿名化完全由 manifest 数据层生效。

---

## 6. 前端匿名化验证

打开真实 `/demo` 页面（服务使用同一安全副本、只读）：

| 项目 | 结果 |
|---|---|
| 已知身份分组 | 5 组，均显示 `Demo Person 001..005` |
| 未知身份分组 | 1 组，标签“未知身份”，6 张图 |
| 总分组数 | 6 |
| 总图片数 | 21 |
| 页面是否出现原始 LFW 姓名 | 否 |
| 浏览器控制台错误 | 无 |
| 图片是否正常显示 | 是（21 张均加载成功） |

前端代码未修改。

---

## 7. 105 对样本完整结果

### 7.1 统计口径

- 5 个已知身份 × 每个 3 张图（`register_01`、`register_02`、`query`）= 15 张图。
- 15 张图全部两两比较：`C(15,2)=105` 对。
- 同身份：5 × `C(3,2)` = 15 对。
- 跨身份：`C(5,2) × 3 × 3` = 90 对。
- 阈值：`0.966501`（诊断性使用，不是部署校准值）。
- 决策：`score >= 0.966501` 记为 `match`，否则为 `reject`。

### 7.2 分布统计

| 集合 | 对数 | 平均 | 最小 | 最大 | 中位数 | 25% | 75% | 通过 | 拒绝 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 同身份 | 15 | 0.984034 | 0.965514 | 0.996852 | 0.986912 | 0.976919 | 0.991411 | 14 | 1 |
| 跨身份 | 90 | 0.961427 | 0.941192 | 0.983289 | 0.962166 | 0.954335 | 0.967999 | 28 | 62 |

> 这 105 对是演示集的诊断性组合，不是独立同分布的正式验证集，不能等同于模型六集评估，也不能直接等同于 1:N 系统性能。

复现性：本阶段重新提取 15 张图并重算 105 对，与 R1 的 `r1_distributions.json` 逐对比较，105/105 匹配，最大绝对分数差 `0.0`、平均绝对分数差 `0.0`。R2 计算脚本仅位于系统临时目录，只读图片/模型，不写数据库。R1 结果文件 SHA-256 为 `701869387987eee0d604f31d4e4f2716ad7f61ec2d6a60d91f0ae784655b48c9`。

### 7.3 同身份低于阈值的样本

| A | B | score | 决策 |
|---|---|---:|---|
| `person_004/register_02.jpg` | `person_004/query.jpg` | 0.965514 | reject |

### 7.4 跨身份高于/等于阈值的样本

共 28 对，完整列表：

| A | B | score | 决策 |
|---|---|---:|---|
| `person_001/register_01.jpg` | `person_002/register_02.jpg` | 0.971038 | match |
| `person_001/register_01.jpg` | `person_002/query.jpg` | 0.970742 | match |
| `person_001/register_01.jpg` | `person_003/register_01.jpg` | 0.971826 | match |
| `person_001/register_01.jpg` | `person_003/register_02.jpg` | 0.973007 | match |
| `person_001/register_01.jpg` | `person_004/register_01.jpg` | 0.977134 | match |
| `person_001/register_01.jpg` | `person_004/register_02.jpg` | 0.977778 | match |
| `person_001/register_02.jpg` | `person_004/register_01.jpg` | 0.971422 | match |
| `person_001/register_02.jpg` | `person_004/register_02.jpg` | 0.967534 | match |
| `person_002/register_01.jpg` | `person_003/register_01.jpg` | 0.970650 | match |
| `person_002/register_01.jpg` | `person_003/register_02.jpg` | 0.974169 | match |
| `person_002/register_01.jpg` | `person_003/query.jpg` | 0.980527 | match |
| `person_002/register_02.jpg` | `person_003/register_01.jpg` | 0.982092 | match |
| `person_002/register_02.jpg` | `person_003/register_02.jpg` | 0.979075 | match |
| `person_002/register_02.jpg` | `person_003/query.jpg` | 0.974719 | match |
| `person_002/register_02.jpg` | `person_004/register_01.jpg` | 0.969118 | match |
| `person_002/register_02.jpg` | `person_004/query.jpg` | 0.972218 | match |
| `person_002/register_02.jpg` | `person_005/register_02.jpg` | 0.967458 | match |
| `person_002/query.jpg` | `person_003/register_01.jpg` | 0.983289 | match |
| `person_002/query.jpg` | `person_003/register_02.jpg` | 0.978471 | match |
| `person_002/query.jpg` | `person_003/query.jpg` | 0.976719 | match |
| `person_003/register_01.jpg` | `person_004/register_02.jpg` | 0.967211 | match |
| `person_003/register_02.jpg` | `person_004/register_01.jpg` | 0.966839 | match |
| `person_003/register_02.jpg` | `person_004/register_02.jpg` | 0.975347 | match |
| `person_004/register_01.jpg` | `person_005/register_01.jpg` | 0.971277 | match |
| `person_004/register_01.jpg` | `person_005/register_02.jpg` | 0.969907 | match |
| `person_004/register_01.jpg` | `person_005/query.jpg` | 0.969162 | match |
| `person_004/register_02.jpg` | `person_005/query.jpg` | 0.966577 | match |
| `person_004/query.jpg` | `person_005/register_02.jpg` | 0.968154 | match |

### 7.5 完整 105 对（同身份 15 对）

| A | B | score | 决策 |
|---|---|---:|---|
| `person_001/register_01.jpg` | `person_001/register_02.jpg` | 0.987211 | match |
| `person_001/register_01.jpg` | `person_001/query.jpg` | 0.972106 | match |
| `person_001/register_02.jpg` | `person_001/query.jpg` | 0.986717 | match |
| `person_002/register_01.jpg` | `person_002/register_02.jpg` | 0.970708 | match |
| `person_002/register_01.jpg` | `person_002/query.jpg` | 0.973639 | match |
| `person_002/register_02.jpg` | `person_002/query.jpg` | 0.994632 | match |
| `person_003/register_01.jpg` | `person_003/register_02.jpg` | 0.996852 | match |
| `person_003/register_01.jpg` | `person_003/query.jpg` | 0.991368 | match |
| `person_003/register_02.jpg` | `person_003/query.jpg` | 0.994283 | match |
| `person_004/register_01.jpg` | `person_004/register_02.jpg` | 0.986912 | match |
| `person_004/register_01.jpg` | `person_004/query.jpg` | 0.987006 | match |
| `person_004/register_02.jpg` | `person_004/query.jpg` | 0.965514 | reject |
| `person_005/register_01.jpg` | `person_005/register_02.jpg` | 0.980198 | match |
| `person_005/register_01.jpg` | `person_005/query.jpg` | 0.981916 | match |
| `person_005/register_02.jpg` | `person_005/query.jpg` | 0.991454 | match |

### 7.6 完整 105 对（跨身份 90 对）

| A | B | score | 决策 |
|---|---|---:|---|
| `person_001/register_01.jpg` | `person_002/register_01.jpg` | 0.956863 | reject |
| `person_001/register_01.jpg` | `person_002/register_02.jpg` | 0.971038 | match |
| `person_001/register_01.jpg` | `person_002/query.jpg` | 0.970742 | match |
| `person_001/register_01.jpg` | `person_003/register_01.jpg` | 0.971826 | match |
| `person_001/register_01.jpg` | `person_003/register_02.jpg` | 0.973007 | match |
| `person_001/register_01.jpg` | `person_003/query.jpg` | 0.961364 | reject |
| `person_001/register_01.jpg` | `person_004/register_01.jpg` | 0.977134 | match |
| `person_001/register_01.jpg` | `person_004/register_02.jpg` | 0.977778 | match |
| `person_001/register_01.jpg` | `person_004/query.jpg` | 0.956001 | reject |
| `person_001/register_01.jpg` | `person_005/register_01.jpg` | 0.964737 | reject |
| `person_001/register_01.jpg` | `person_005/register_02.jpg` | 0.956363 | reject |
| `person_001/register_01.jpg` | `person_005/query.jpg` | 0.965637 | reject |
| `person_001/register_02.jpg` | `person_002/register_01.jpg` | 0.946284 | reject |
| `person_001/register_02.jpg` | `person_002/register_02.jpg` | 0.964981 | reject |
| `person_001/register_02.jpg` | `person_002/query.jpg` | 0.966397 | reject |
| `person_001/register_02.jpg` | `person_003/register_01.jpg` | 0.963845 | reject |
| `person_001/register_02.jpg` | `person_003/register_02.jpg` | 0.964920 | reject |
| `person_001/register_02.jpg` | `person_003/query.jpg` | 0.962222 | reject |
| `person_001/register_02.jpg` | `person_004/register_01.jpg` | 0.971422 | match |
| `person_001/register_02.jpg` | `person_004/register_02.jpg` | 0.967534 | match |
| `person_001/register_02.jpg` | `person_004/query.jpg` | 0.955929 | reject |
| `person_001/register_02.jpg` | `person_005/register_01.jpg` | 0.964088 | reject |
| `person_001/register_02.jpg` | `person_005/register_02.jpg` | 0.945887 | reject |
| `person_001/register_02.jpg` | `person_005/query.jpg` | 0.961506 | reject |
| `person_001/query.jpg` | `person_002/register_01.jpg` | 0.942005 | reject |
| `person_001/query.jpg` | `person_002/register_02.jpg` | 0.946193 | reject |
| `person_001/query.jpg` | `person_002/query.jpg` | 0.945498 | reject |
| `person_001/query.jpg` | `person_003/register_01.jpg` | 0.946462 | reject |
| `person_001/query.jpg` | `person_003/register_02.jpg` | 0.948451 | reject |
| `person_001/query.jpg` | `person_003/query.jpg` | 0.951411 | reject |
| `person_001/query.jpg` | `person_004/register_01.jpg` | 0.954050 | reject |
| `person_001/query.jpg` | `person_004/register_02.jpg` | 0.950076 | reject |
| `person_001/query.jpg` | `person_004/query.jpg` | 0.941192 | reject |
| `person_001/query.jpg` | `person_005/register_01.jpg` | 0.956106 | reject |
| `person_001/query.jpg` | `person_005/register_02.jpg` | 0.946858 | reject |
| `person_001/query.jpg` | `person_005/query.jpg` | 0.958853 | reject |
| `person_002/register_01.jpg` | `person_003/register_01.jpg` | 0.970650 | match |
| `person_002/register_01.jpg` | `person_003/register_02.jpg` | 0.974169 | match |
| `person_002/register_01.jpg` | `person_003/query.jpg` | 0.980527 | match |
| `person_002/register_01.jpg` | `person_004/register_01.jpg` | 0.951388 | reject |
| `person_002/register_01.jpg` | `person_004/register_02.jpg` | 0.963188 | reject |
| `person_002/register_01.jpg` | `person_004/query.jpg` | 0.941993 | reject |
| `person_002/register_01.jpg` | `person_005/register_01.jpg` | 0.945594 | reject |
| `person_002/register_01.jpg` | `person_005/register_02.jpg` | 0.965807 | reject |
| `person_002/register_01.jpg` | `person_005/query.jpg` | 0.959768 | reject |
| `person_002/register_02.jpg` | `person_003/register_01.jpg` | 0.982092 | match |
| `person_002/register_02.jpg` | `person_003/register_02.jpg` | 0.979075 | match |
| `person_002/register_02.jpg` | `person_003/query.jpg` | 0.974719 | match |
| `person_002/register_02.jpg` | `person_004/register_01.jpg` | 0.969118 | match |
| `person_002/register_02.jpg` | `person_004/register_02.jpg` | 0.957216 | reject |
| `person_002/register_02.jpg` | `person_004/query.jpg` | 0.972218 | match |
| `person_002/register_02.jpg` | `person_005/register_01.jpg` | 0.965672 | reject |
| `person_002/register_02.jpg` | `person_005/register_02.jpg` | 0.967458 | match |
| `person_002/register_02.jpg` | `person_005/query.jpg` | 0.962416 | reject |
| `person_002/query.jpg` | `person_003/register_01.jpg` | 0.983289 | match |
| `person_002/query.jpg` | `person_003/register_02.jpg` | 0.978471 | match |
| `person_002/query.jpg` | `person_003/query.jpg` | 0.976719 | match |
| `person_002/query.jpg` | `person_004/register_01.jpg` | 0.960906 | reject |
| `person_002/query.jpg` | `person_004/register_02.jpg` | 0.951862 | reject |
| `person_002/query.jpg` | `person_004/query.jpg` | 0.962471 | reject |
| `person_002/query.jpg` | `person_005/register_01.jpg` | 0.957150 | reject |
| `person_002/query.jpg` | `person_005/register_02.jpg` | 0.956866 | reject |
| `person_002/query.jpg` | `person_005/query.jpg` | 0.955580 | reject |
| `person_003/register_01.jpg` | `person_004/register_01.jpg` | 0.966286 | reject |
| `person_003/register_01.jpg` | `person_004/register_02.jpg` | 0.967211 | match |
| `person_003/register_01.jpg` | `person_004/query.jpg` | 0.963156 | reject |
| `person_003/register_01.jpg` | `person_005/register_01.jpg` | 0.949241 | reject |
| `person_003/register_01.jpg` | `person_005/register_02.jpg` | 0.957702 | reject |
| `person_003/register_01.jpg` | `person_005/query.jpg` | 0.951713 | reject |
| `person_003/register_02.jpg` | `person_004/register_01.jpg` | 0.966839 | match |
| `person_003/register_02.jpg` | `person_004/register_02.jpg` | 0.975347 | match |
| `person_003/register_02.jpg` | `person_004/query.jpg` | 0.957632 | reject |
| `person_003/register_02.jpg` | `person_005/register_01.jpg` | 0.949716 | reject |
| `person_003/register_02.jpg` | `person_005/register_02.jpg` | 0.957208 | reject |
| `person_003/register_02.jpg` | `person_005/query.jpg` | 0.955189 | reject |
| `person_003/query.jpg` | `person_004/register_01.jpg` | 0.960031 | reject |
| `person_003/query.jpg` | `person_004/register_02.jpg` | 0.966275 | reject |
| `person_003/query.jpg` | `person_004/query.jpg` | 0.952455 | reject |
| `person_003/query.jpg` | `person_005/register_01.jpg` | 0.948964 | reject |
| `person_003/query.jpg` | `person_005/register_02.jpg` | 0.957435 | reject |
| `person_003/query.jpg` | `person_005/query.jpg` | 0.952323 | reject |
| `person_004/register_01.jpg` | `person_005/register_01.jpg` | 0.971277 | match |
| `person_004/register_01.jpg` | `person_005/register_02.jpg` | 0.969907 | match |
| `person_004/register_01.jpg` | `person_005/query.jpg` | 0.969162 | match |
| `person_004/register_02.jpg` | `person_005/register_01.jpg` | 0.953820 | reject |
| `person_004/register_02.jpg` | `person_005/register_02.jpg` | 0.958930 | reject |
| `person_004/register_02.jpg` | `person_005/query.jpg` | 0.966577 | match |
| `person_004/query.jpg` | `person_005/register_01.jpg` | 0.962109 | reject |
| `person_004/query.jpg` | `person_005/register_02.jpg` | 0.968154 | match |
| `person_004/query.jpg` | `person_005/query.jpg` | 0.962747 | reject |

### 7.7 边界样本（0.960–0.990）

共 60 对，完整列表：

| A | B | 关系 | score | 决策 |
|---|---|---|---:|---|
| `person_001/register_01.jpg` | `person_001/register_02.jpg` | 同身份 | 0.987211 | match |
| `person_001/register_01.jpg` | `person_001/query.jpg` | 同身份 | 0.972106 | match |
| `person_001/register_01.jpg` | `person_002/register_02.jpg` | 跨身份 | 0.971038 | match |
| `person_001/register_01.jpg` | `person_002/query.jpg` | 跨身份 | 0.970742 | match |
| `person_001/register_01.jpg` | `person_003/register_01.jpg` | 跨身份 | 0.971826 | match |
| `person_001/register_01.jpg` | `person_003/register_02.jpg` | 跨身份 | 0.973007 | match |
| `person_001/register_01.jpg` | `person_003/query.jpg` | 跨身份 | 0.961364 | reject |
| `person_001/register_01.jpg` | `person_004/register_01.jpg` | 跨身份 | 0.977134 | match |
| `person_001/register_01.jpg` | `person_004/register_02.jpg` | 跨身份 | 0.977778 | match |
| `person_001/register_01.jpg` | `person_005/register_01.jpg` | 跨身份 | 0.964737 | reject |
| `person_001/register_01.jpg` | `person_005/query.jpg` | 跨身份 | 0.965637 | reject |
| `person_001/register_02.jpg` | `person_001/query.jpg` | 同身份 | 0.986717 | match |
| `person_001/register_02.jpg` | `person_002/register_02.jpg` | 跨身份 | 0.964981 | reject |
| `person_001/register_02.jpg` | `person_002/query.jpg` | 跨身份 | 0.966397 | reject |
| `person_001/register_02.jpg` | `person_003/register_01.jpg` | 跨身份 | 0.963845 | reject |
| `person_001/register_02.jpg` | `person_003/register_02.jpg` | 跨身份 | 0.964920 | reject |
| `person_001/register_02.jpg` | `person_003/query.jpg` | 跨身份 | 0.962222 | reject |
| `person_001/register_02.jpg` | `person_004/register_01.jpg` | 跨身份 | 0.971422 | match |
| `person_001/register_02.jpg` | `person_004/register_02.jpg` | 跨身份 | 0.967534 | match |
| `person_001/register_02.jpg` | `person_005/register_01.jpg` | 跨身份 | 0.964088 | reject |
| `person_001/register_02.jpg` | `person_005/query.jpg` | 跨身份 | 0.961506 | reject |
| `person_002/register_01.jpg` | `person_002/register_02.jpg` | 同身份 | 0.970708 | match |
| `person_002/register_01.jpg` | `person_002/query.jpg` | 同身份 | 0.973639 | match |
| `person_002/register_01.jpg` | `person_003/register_01.jpg` | 跨身份 | 0.970650 | match |
| `person_002/register_01.jpg` | `person_003/register_02.jpg` | 跨身份 | 0.974169 | match |
| `person_002/register_01.jpg` | `person_003/query.jpg` | 跨身份 | 0.980527 | match |
| `person_002/register_01.jpg` | `person_004/register_02.jpg` | 跨身份 | 0.963188 | reject |
| `person_002/register_01.jpg` | `person_005/register_02.jpg` | 跨身份 | 0.965807 | reject |
| `person_002/register_02.jpg` | `person_003/register_01.jpg` | 跨身份 | 0.982092 | match |
| `person_002/register_02.jpg` | `person_003/register_02.jpg` | 跨身份 | 0.979075 | match |
| `person_002/register_02.jpg` | `person_003/query.jpg` | 跨身份 | 0.974719 | match |
| `person_002/register_02.jpg` | `person_004/register_01.jpg` | 跨身份 | 0.969118 | match |
| `person_002/register_02.jpg` | `person_004/query.jpg` | 跨身份 | 0.972218 | match |
| `person_002/register_02.jpg` | `person_005/register_01.jpg` | 跨身份 | 0.965672 | reject |
| `person_002/register_02.jpg` | `person_005/register_02.jpg` | 跨身份 | 0.967458 | match |
| `person_002/register_02.jpg` | `person_005/query.jpg` | 跨身份 | 0.962416 | reject |
| `person_002/query.jpg` | `person_003/register_01.jpg` | 跨身份 | 0.983289 | match |
| `person_002/query.jpg` | `person_003/register_02.jpg` | 跨身份 | 0.978471 | match |
| `person_002/query.jpg` | `person_003/query.jpg` | 跨身份 | 0.976719 | match |
| `person_002/query.jpg` | `person_004/register_01.jpg` | 跨身份 | 0.960906 | reject |
| `person_002/query.jpg` | `person_004/query.jpg` | 跨身份 | 0.962471 | reject |
| `person_003/register_01.jpg` | `person_004/register_01.jpg` | 跨身份 | 0.966286 | reject |
| `person_003/register_01.jpg` | `person_004/register_02.jpg` | 跨身份 | 0.967211 | match |
| `person_003/register_01.jpg` | `person_004/query.jpg` | 跨身份 | 0.963156 | reject |
| `person_003/register_02.jpg` | `person_004/register_01.jpg` | 跨身份 | 0.966839 | match |
| `person_003/register_02.jpg` | `person_004/register_02.jpg` | 跨身份 | 0.975347 | match |
| `person_003/query.jpg` | `person_004/register_01.jpg` | 跨身份 | 0.960031 | reject |
| `person_003/query.jpg` | `person_004/register_02.jpg` | 跨身份 | 0.966275 | reject |
| `person_004/register_01.jpg` | `person_004/register_02.jpg` | 同身份 | 0.986912 | match |
| `person_004/register_01.jpg` | `person_004/query.jpg` | 同身份 | 0.987006 | match |
| `person_004/register_01.jpg` | `person_005/register_01.jpg` | 跨身份 | 0.971277 | match |
| `person_004/register_01.jpg` | `person_005/register_02.jpg` | 跨身份 | 0.969907 | match |
| `person_004/register_01.jpg` | `person_005/query.jpg` | 跨身份 | 0.969162 | match |
| `person_004/register_02.jpg` | `person_004/query.jpg` | 同身份 | 0.965514 | reject |
| `person_004/register_02.jpg` | `person_005/query.jpg` | 跨身份 | 0.966577 | match |
| `person_004/query.jpg` | `person_005/register_01.jpg` | 跨身份 | 0.962109 | reject |
| `person_004/query.jpg` | `person_005/register_02.jpg` | 跨身份 | 0.968154 | match |
| `person_004/query.jpg` | `person_005/query.jpg` | 跨身份 | 0.962747 | reject |
| `person_005/register_01.jpg` | `person_005/register_02.jpg` | 同身份 | 0.980198 | match |
| `person_005/register_01.jpg` | `person_005/query.jpg` | 同身份 | 0.981916 | match |

---

## 8. 特征重复提取结果

对 5 张图片（3 张已知 + 2 张未知）各重复提取 3 次，使用同一 Checkpoint、SCRFD、对齐和归一化流程，不写数据库。

| 图片 | 类型 | 维度 | 有限 | norm 范围 | 最小重复余弦 | max abs diff | 完全相等 |
|---|---|---|---|---|---:|---:|---|
| `known/person_001/register_01.jpg` | known | 512, 512, 512 | True | 0.9999999404–0.9999999404 | 1.0000000000 | 0 | True |
| `known/person_003/query.jpg` | known | 512, 512, 512 | True | 0.9999999404–0.9999999404 | 1.0000000000 | 0 | True |
| `known/person_005/register_02.jpg` | known | 512, 512, 512 | True | 0.9999999404–0.9999999404 | 1.0000000000 | 0 | True |
| `unknown/person_006/query_01.jpg` | unknown | 512, 512, 512 | True | 0.9999998808–0.9999998808 | 1.0000000000 | 0 | True |
| `unknown/person_007/query_03.jpg` | unknown | 512, 512, 512 | True | 1.0000000000–1.0000000000 | 1.0000000000 | 0 | True |

结论：

- 5 张图片的 3 次提取结果均为 512 维、全部有限、L2 norm 约等于 1。
- 15 次提取中，同一图片的三次结果逐元素完全相等（`max_abs_diff=0.0`，`exact_equal=true`）。
- 重复提取余弦为 `0.9999999999999999` 或 `1.0`（浮点表示差异），没有观察到推理后端或随机性差异。
- 本结论仅针对本机 CPU、当前 ONNX Runtime/PyTorch 环境。

---

## 9. 重启后持久化一致性

### 9.1 数据库隔离

- 原 C6-B 独立数据库：`<TEMP>/opencode/c6-b/c6-b-demo.sqlite3`
- 本阶段安全副本：`<TEMP>/opencode/c6-b-r2/c6-b-demo-copy.sqlite3`
- 副本创建前不存在；使用 `shutil.copy2` 创建，未覆盖任何文件。
- 原始库与副本 SHA-256 均为 `c924d8ddc35a02291e5474b1a7f461a2825801a85b441e0f8dbc1e40230b74c7`。
- 本阶段只对副本启动服务并执行搜索；未调用注册、删除或写入特征接口。
- 副本在两次服务运行前后 SHA-256 不变：`c924d8dd...`。
- 原始 C6-B 数据库 SHA-256 仍为 `c924d8dd...`，未被覆盖。

### 9.2 重启前后对比

| 检查项 | 重启前 | 重启后 | 结果 |
|---|---:|---:|---|
| 身份数量 | 5 | 5 | 一致 |
| 特征数量 | 10 | 10 | 一致 |
| 身份 ID 集合 | 5 个 | 5 个 | 完全一致 |
| 身份名称 | Demo Person 001..005 | Demo Person 001..005 | 完全一致 |
| 特征 ID 集合 | 10 个 | 10 个 | 完全一致 |
| 特征维度 | 512 | 512 | 一致 |
| 特征 BLOB 哈希集合 | 10 个 | 10 个 | 完全一致 |
| `integrity_check` | `ok` | `ok` | 通过 |
| `foreign_key_check` | 无违规 | 无违规 | 通过 |
| 搜索状态 | matched / matched / unknown | 同前 | 一致 |
| 搜索分数差 | — | — | `0.0` |

### 9.3 搜索结果对比

| 查询 | 重启前状态 | 重启前最佳 | 重启前分数 | 重启后状态 | 重启后最佳 | 重启后分数 | 分数差 |
|---|---|---|---:|---|---|---:|---:|
| `known/person_001/query.jpg` | matched | Demo Person 001 | 0.986717 | matched | Demo Person 001 | 0.986717 | 0.0 |
| `known/person_002/query.jpg` | matched | Demo Person 002 | 0.994632 | matched | Demo Person 002 | 0.994632 | 0.0 |
| `unknown/person_006/query_01.jpg` | unknown | null | — | unknown | null | — | — |

### 9.4 Top-K 排名一致性

重启前后 Top-K 排名与分数完全一致；共同结果：

| 查询 | 排名 | 身份 | 分数 |
|---|---:|---|---:|
| `known/person_001/query.jpg` | 1 | Demo Person 001 | 0.986717 |
| `known/person_001/query.jpg` | 2 | Demo Person 005 | 0.956106 |
| `known/person_001/query.jpg` | 3 | Demo Person 004 | 0.954050 |
| `known/person_001/query.jpg` | 4 | Demo Person 003 | 0.948451 |
| `known/person_001/query.jpg` | 5 | Demo Person 002 | 0.946192 |
| `known/person_002/query.jpg` | 1 | Demo Person 002 | 0.994632 |
| `known/person_002/query.jpg` | 2 | Demo Person 003 | 0.983289 |
| `known/person_002/query.jpg` | 3 | Demo Person 001 | 0.970742 |
| `known/person_002/query.jpg` | 4 | Demo Person 004 | 0.960906 |
| `known/person_002/query.jpg` | 5 | Demo Person 005 | 0.957150 |
| `unknown/person_006/query_01.jpg` | 1 | Demo Person 003 | 0.959225 |
| `unknown/person_006/query_01.jpg` | 2 | Demo Person 001 | 0.958296 |
| `unknown/person_006/query_01.jpg` | 3 | Demo Person 002 | 0.954355 |
| `unknown/person_006/query_01.jpg` | 4 | Demo Person 004 | 0.953260 |
| `unknown/person_006/query_01.jpg` | 5 | Demo Person 005 | 0.950495 |

服务启动/关闭：

- 第一次启动：`7.468 s`；关闭：`0.587 s`，退出码 `0`，端口关闭。
- 重启启动：`6.098 s`；关闭：`0.573 s`，退出码 `0`，端口关闭。

---

## 10. SQLite 完整性

| 项目 | 结果 |
|---|---|
| Schema version | `1` |
| 表 | `identities`、`face_features` |
| 身份数 | 5 |
| 特征数 | 10 |
| `PRAGMA integrity_check` | `ok` |
| `PRAGMA foreign_key_check` | 无违规 |
| 副本文件大小 | 65,536 bytes |
| 副本 SHA-256 | `c924d8ddc35a02291e5474b1a7f461a2825801a85b441e0f8dbc1e40230b74c7` |
| 原始库 SHA-256 | `c924d8ddc35a02291e5474b1a7f461a2825801a85b441e0f8dbc1e40230b74c7` |

未打开或修改正式数据库。

---

## 11. 阈值适用性说明

统一表述：

> `0.966501` 是正式 LFW 十折评估中逐折阈值的算术平均值，精确均值为 `0.9665014982223511`。正式评估没有发布单一全局部署阈值。该值在 C6-B 中用于诊断性测试，但没有针对 SCRFD 重新检测和对齐的演示图片管线，以及 1:N/unknown 场景进行独立校准。

限制：

- 正式评估使用 InsightFace 预对齐 112×112 `.bin` 裁剪；
- C6-B 使用原始 LFW 250×250 图片，经 SCRFD 重新检测和五点对齐；
- 两者输入管线不同；
- 不应将该阈值视为已校准的部署阈值；
- 本阶段未调整阈值、margin、scale、归一化或相似度算法；
- 105 对统计不得称为正式模型评估结果，也不得据此重新选择部署阈值。

C6-B 报告已仅修正阈值来源/适用性措辞；原有误接受记录、性能数据和 PARTIAL 结论未改写。重建校验证明 C6-B 报告修改前 SHA-256 为 `c076a282...`，修改后为 `782cf969...`，除阈值措辞外无其他变化。

---

## 12. 当前系统能力限制

- 在诊断性阈值 `0.966501` 下，105 对中同身份 14/15 通过、跨身份 28/90 误接受；跨身份分布与同身份分布重叠。
- 主要原因是模型在当前 5 个同质化演示身份上的区分能力限制，叠加阈值未针对该管线/场景校准；不是特征、归一化、相似度或数据库关联实现错误。
- 1:N/unknown 的独立业务阈值尚未校准；当前结果只能说明该演示集上的表现。
- 演示集规模小、身份同质化，不能代表正式部署的总体性能。
- C6-A 数据来源为 GitHub LFW 镜像子集，不是官方 figshare/UMass 直接下载；该限制仍在。
- R2 不把“仍存在误接受”视为 R2 失败；R2 的目标是完成匿名化和补充验证。

---

## 13. 未完成事项

- 未进行正式部署阈值校准（R2 明确禁止用这 105 对重新选部署阈值）。
- 未进行 1:N/unknown 的独立校准。
- 未修改模型、训练流程、C2–C5 代码或前端。
- 未重新运行六个正式验证集。
- 未进入 C6-C。
- 未删除任何困难样本或替换演示图片。

---

## 14. 保护文件检查

| 文件 | 结果 |
|---|---|
| C6-A 21 张图片 | 21/21 SHA-256 不变 |
| `demo_data/manifest.example.json` | SHA-256 `4472a9a01cfb5d4b57b177b5a4e244a19f2b4d6706cd765816f7367f65061dff`，未变 |
| 正式 Checkpoint | SHA-256 `1fa3aa18754f009c6be042839225b010ff4161d10ecb8d26803f9884e1b8166d`，未变 |
| SCRFD ONNX | SHA-256 `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a`，未变 |
| `.vscode/settings.json` | SHA-256 `b48be4a0808834c155006634c1f3e4c32f577ce9e52b30ee608372c4d89850cb`，未变 |
| C6-B 原始测试库 | SHA-256 `c924d8dd...`，未变 |
| C6-B 安全副本 | SHA-256 `c924d8dd...`，测试前后未变 |
| 正式数据库 | 未发现/未打开/未修改 |
| C2–C5 代码 | 未修改 |

Git 写操作：无。

---

## 15. 证据文件

| 文件 | SHA-256 |
|---|---|
| R2 105 对结果 `.../c6-b-r2/r2_105_pairs.json` | `5effc34f54d7a7d61c9562fb895e6afa2e7c0011fe629dfab7180da71306e226` |
| R2 重复提取结果 `.../c6-b-r2/r2_determinism.json` | `2e17fff53355b8dbbcecf992490937ffb5828bec06c8d6fc6dd8bd34643730f2` |
| R2 持久化结果 `.../c6-b-r2/r2_persistence.json` | `f875c1c5cff9908dcfc3d8a89e9cfa982e878db97c44ce9ad1fe8bf13596c713` |
| C6-B 原始结果 `.../c6-b/c6b_results.json` | `9a55be717b91ad81a424d09d93d9312e8be718521eadf6085dfe8616e0c1ab47` |
| R1 分布结果 `.../c6-b/r1_distributions.json` | `701869387987eee0d604f31d4e4f2716ad7f61ec2d6a60d91f0ae784655b48c9` |

---

## 16. 最终结论

**R2_COMPLETE。**

- 5 个已知身份名称已匿名化；ID、图片路径、注册/query 对应关系、unknown 组和 `unknown_identities` 均保持不变。
- `/api/demo/manifest` 返回 200，名称为 `Demo Person 001..005`，不再出现原始 LFW 姓名。
- `/demo` 页面显示 5 个匿名已知身份 + 1 个未知身份组，共 21 张图片，无原始姓名、无控制台错误。
- 105 对完整结果已记录；同身份 14/15 通过、跨身份 28/90 在诊断阈值下误接受；未删除困难样本，未调整阈值。
- 5 张图片 × 3 次重复提取：512 维、有限、norm≈1、逐元素完全一致。
- 重启前后 5 身份/10 特征、身份 ID、特征 ID、特征 BLOB 哈希、搜索状态和分数完全一致；SQLite 完整性通过；原 C6-B 数据库未被覆盖。
- C6-B 报告的阈值措辞已修正；误判记录、性能数据和 PARTIAL 结论未改写。
- 未执行 Git 写操作；未进入 C6-C。

**R2 完成，等待成员 A 验收。**
