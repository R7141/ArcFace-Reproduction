# Stage C6-B-R1 报告：真实模型误判专项只读诊断

> 分支：`main`
> HEAD：`7aa27301fb3cb637787d3b5698d3cdf7c6d99a27`（未 commit）
> 日期：2026-12-10
> 性质：只读诊断；未修改代码、模型、数据、数据库、manifest 或配置
> 最终结论：**DIAGNOSIS_COMPLETE**

---

## 1. 执行环境与 Git 状态

### 1.1 环境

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

### 1.2 Git

```text
branch: main
HEAD:   7aa27301fb3cb637787d3b5698d3cdf7c6d99a27
```

工作区仍保留 C5-R2～R7、C6-A、C6-B 的未提交变更；本阶段未清理、未覆盖。

### 1.3 关键文件与证据

| 文件 | 大小 | SHA-256 |
|---|---:|---|
| `<ARCFACE_FORMAL_RUN>/checkpoints/last.pt` | 135,175,819 B | `1fa3aa18754f009c6be042839225b010ff4161d10ecb8d26803f9884e1b8166d` |
| `<ARCFACE_FORMAL_RUN>/evaluation/summary.json` | 10,467 B | `4b183d6221fd2fdc5fcd6beef63289ba9f630f43a97d85dd3cf20028a4cca68d` |
| `<ARCFACE_FORMAL_RUN>/evaluation/lfw.json` | 3,867 B | `db3341be3ecfac76e586bd6e8bcd1a17715467bcaaa859cc8472ded62628dd4e` |
| `local_models/det_500m.onnx` | 2,524,817 B | `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a` |
| `demo_data/manifest.json` | 1,863 B | `4571700ebc33668fdc563592efd94dffd1e4caaff5ea6f9da2e31b62fd87fe6e` |
| `docs/reports/stage-c6-a-lfw-demo-dataset-report.md` | 21,187 B | `3946ac27fffcabcc9231cf8645b70b3ca846717ab17fe509960edaf733a547a8` |
| `docs/reports/stage-c6-b-e2e-test-report.md` | 17,233 B | `c076a28216c9aa9cc05bb010ca7727104a432c363fb29be667344f00faf16eae` |
| C6-B 独立测试库 `<TEMP>/opencode/c6-b/c6-b-demo.sqlite3` | 65,536 B | `c924d8ddc35a02291e5474b1a7f461a2825801a85b441e0f8dbc1e40230b74c7` |
| C6-B 原始结果 `.../c6b_results.json` | 102,584 B | `9a55be717b91ad81a424d09d93d9312e8be718521eadf6085dfe8616e0c1ab47` |
| C6-B 扩展结果 `.../pairwise_metrics.json` | 13,998 B | `ba141bd4f6131624edac2f7fcd8618add2faa967928ef65b13ce457502777a02` |
| R1 分布结果 `.../r1_distributions.json` | 36,262 B | `701869387987eee0d604f31d4e4f2716ad7f61ec2d6a60d91f0ae784655b48c9` |

C6-B 测试库路径、大小、`user_version=1`、5 个身份、10 条特征均与 C6-B 报告一致；本阶段只读连接，未写入。

### 1.4 关键代码哈希

| 文件 | SHA-256 |
|---|---|
| `inference/recognizer.py` | `10b02643f0841648990e7385ae29b1469f77a6ffb6570224ab6ec80f34644092` |
| `data_pipeline/preprocessing.py` | `50957a8be9ede17ed98456c19506fdec9b84ce5d1e6c696d7cdc63c583013a3c` |
| `recognition/similarity.py` | `1d2e04ff22b291b83553151585e89b771a8a3b67f52c73544f4ab3bbbdc3f2a3` |
| `recognition/verifier.py` | `498adf8eb177e6b93eac130758fa169dcdc8ef964118d20d5fe5dacaba66424f` |
| `recognition/searcher.py` | `80fff03afcb33f8f0b217a696875f87b5e13ca95fa0651ffe9a0856110e2765d` |
| `feature_store/sqlite_store.py` | `17ab84d855f3483ad37a69d6713bae5b4c7d1ade06edafc7520e22c43a07cb65` |
| `app/controller.py` | `55fec52bcc5edb35ea32ca56c90c7e74f06040e9e7b77a4e088f51eba1e6469a` |
| `app/api/routes/recognition.py` | `26ce98fecad4a4e6f5ccbfcff3bcf0faf98f4bb8570b1e44341e39b556c1e3a9` |
| `evaluation/verification.py` | `f13a4fc78fc5b85fdb8244b4993caef4612f88ce4cde426618ecb86984753f5d` |
| `evaluation/metrics.py` | `89c4870aa75d49fdc520ad9d0c3429e04b53c5b6bab91ae5729a9421940252d1` |

---

## 2. 只读范围与保护文件

本阶段只执行了：

- 读取 Git 状态、报告、manifest、模型/评估 JSON、代码；
- 以只读 URI 打开 C6-B 独立 SQLite；
- 在系统临时目录生成诊断 JSON；
- 读取演示图片并做目视/哈希/像素/embedding 复核。

未修改：

- `models/`、Checkpoint、ONNX、训练配置/数据、六个验证集；
- C2/C3/C4/C5 代码、Web 前端、测试；
- C6-A 的 21 张图片与 manifest；
- C6-B 独立数据库；
- 正式数据库（未发现/未打开）；
- `deploy/local/`、`docker-compose.override.yml`、`.vscode/settings.json`。

未执行任何 Git 写操作。

---

## 3. R1-A：阈值来源与使用一致性

### 3.1 结论表

| 项目 | 实际结果 | 证据文件/代码位置 | 判断 |
|---|---|---|---|
| 阈值来源 | LFW 正式 10 折评估的 **逐折阈值平均值**，不是项目固定配置 | `.../evaluation/summary.json` → `sets.lfw.fold_thresholds`；`evaluation/lfw.json` → `results["lfw.bin"].result.folds[].threshold` | 正式评估结果的后处理统计 |
| 1:1 阈值 | 调用者必须显式提供；C6-B 使用 `0.966501` | `app/api/routes/recognition.py` L25–47；`recognition/verifier.py` L38–60 | 非配置默认值 |
| 1:N 阈值 | 调用者必须显式提供；C6-B 使用同一 `0.966501` | `app/api/routes/recognition.py` L50–85；`recognition/searcher.py` L78–160 | 与 1:1 同值 |
| unknown 阈值 | 没有单独的 unknown 阈值；`status=unknown` 由同一 threshold 与最高分比较得出 | `recognition/searcher.py` L153–161 | 与 1:N 同值 |
| Checkpoint 关联 | 正式评估 `summary.json`/`lfw.json` 的 `checkpoint_sha256` 与 C6-B 相同 | `summary.json` 顶层 `checkpoint_sha256`；`lfw.json` 的 `weights` | 同一正式 Checkpoint |
| 边界比较规则 | `similarity >= threshold` | `recognition/similarity.py` L76–88；`recognition/verifier.py` L60；`recognition/searcher.py` L156 | 三处一致 |
| 浮点精度/舍入 | 阈值精确均值 `0.9665014982223511`；C6-B 使用 `0.966501`；差 `4.98e-7` | 本节计算；`r1_distributions.json` | 不影响任何已记录判定 |

### 3.2 阈值来源明细

`summary.json` 中 LFW 的 10 个逐折阈值：

```text
0.9661923050880432
0.9685091376304626
0.9661923050880432
0.9661923050880432
0.9661923050880432
0.9661923050880432
0.9661923050880432
0.9684420228004456
0.9678006172180176
0.9631093740463257
```

统计：

```text
min     = 0.9631093740463257
median  = 0.9661923050880432
mean    = 0.9665014982223511
max     = 0.9685091376304626
```

C6-B 报告使用的 `0.966501` 是该均值的 6 位小数舍入。仓库配置、`app/`、`web/` 中均没有 `0.966501` 或固定默认阈值；`0.42` 只是前端示例占位值。

### 3.3 传递链

```text
Web 页面 / API 调用
  -> POST /api/recognition/verify 或 /search（threshold 为必需 Form 字段）
  -> app/api/routes/recognition.py
  -> app/services/face_service.py（单线程服务）
  -> app/controller.py：verify(..., threshold) / search(..., threshold)
  -> recognition/verifier.py 或 recognition/searcher.py
  -> recognition/similarity.py: validate_threshold() + cosine_similarity()
  -> similarity >= threshold
```

1:1 与 1:N 都使用调用者传入的同一个阈值；1:N 的 `best_match` 和 `unknown` 也由同一个阈值决定，没有第二个 unknown 阈值。

### 3.4 与 C6-B 的关系

C6-B 使用的 `0.966501` 不是“项目当前配置值”，而是从正式 LFW 评估的逐折阈值取平均后得到的诊断用统一值。它与正式 Checkpoint 对应，但正式评估协议是：

- 对每一折，用其余 9 折选择阈值；
- 只把该折阈值应用到当前测试折；
- 每折阈值不同（0.9631–0.9685），正式评估没有发布一个全局部署阈值。

因此，**阈值来源可查明，但其性质是评估后处理统计，不是 C4/C5 的固定配置**。这属于“阈值适用性/定义”问题，不是阈值传递链不一致。

---

## 4. R1-B：特征提取与相似度实现检查

### 4.1 调用链一致性

注册：

```text
POST /api/identities/{id}/register
  -> app/api/routes/identities.py
  -> WebFaceService.register_face
  -> RecognitionController.register_face
  -> RecognitionController._extract
  -> FaceRecognizer.extract_from_image(face_selection="single")
  -> FaceAlignmentPipeline.process
  -> build_transform()
  -> FaceRecognitionModel.extract_features(normalize=True)
  -> SQLiteFeatureStore.add_feature(...)
```

查询 / 1:1 / 1:N：

```text
POST /api/recognition/verify 或 /search
  -> WebFaceService
  -> RecognitionController.verify / search
  -> FaceVerifier.verify_images 或 FaceSearcher.search_image
  -> FaceRecognizer.extract_from_image(face_selection="single")
  -> 同一 FaceAlignmentPipeline + build_transform
  -> FaceRecognitionModel.extract_features(normalize=True)
  -> cosine_similarity()
```

注册和查询使用同一个 `FaceRecognizer` 类、同一检测器、同一对齐器、同一 transform、同一 `extract_features(normalize=True)`。

### 4.2 逐项检查

| 检查项 | 结果 | 证据 |
|---|---|---|
| RGB/BGR 一致性 | 一致，统一 RGB | `face_pipeline/_image.py` L12–36；`FaceAlignmentPipeline.process` L122；`FaceRecognizer` L119–136 |
| 输入尺寸 | 统一 112×112 | `data_pipeline/preprocessing.py` L33–46；`FaceRecognizer` L134 |
| 归一化 | 统一 `(x-0.5)/0.5`，均值/标准差 0.5 | `preprocessing.py` L33–46 |
| L2 归一化 | 只在 `extract_features(normalize=True)` 执行一次；DB 只校验不重复归一化 | `FaceRecognitionModel.extract_features` L157–168；`FaceRecognizer` L434–436；`sqlite_store.py` L464–486 |
| 重复/漏归一化 | 未发现 | 上述代码；DB BLOB norm=`1.0` |
| 特征维度 | 始终 512 | `FaceRecognizer` L45/L149；DB `embedding_dim=512` |
| NaN/Inf | 无 | DB 10/10 `finite=True` |
| 相似度定义 | 余弦相似度（float64 点积/范数） | `recognition/similarity.py` L44–76 |
| 广播/精度问题 | 未发现；float32 存储、float64 计算 | `sqlite_store.py` L538；`similarity.py` L25–41 |
| 身份 ID/特征 ID 关联 | 正确 | DB 外键检查 0 违规；10/10 特征均指向存在的身份 |
| 1:1 比较的两条特征 | 1:1 API 直接提取上传的两张图片；未误用数据库单条特征 | `recognition/verifier.py` L46–56 |

### 4.3 独立一致性证据

- DB 10 个 BLOB 均 `2048` bytes，解码 `512` 个 float32，norm 均为 `1.0`。
- 对 10 个 BLOB 与对应源图重新提取的特征做余弦比对：**10/10 = 1.000000**，说明注册特征与源图一致，未发生上传错配。
- C6-B 误接受分数 `0.983288555` 与直接重算 `0.983288527` 差约 `2.9e-8`；API 与底层实现一致。
- 1:1 与 1:N 的分数均由同一组 512 维归一化向量和同一余弦函数产生。

**判断：未发现特征提取、归一化、相似度或数据库关联的实现错误。**

---

## 5. R1-C：演示样本误判专项检查

### 5.1 文件和映射完整性

| 检查项 | 结果 |
|---|---|
| manifest 路径与实际文件 | 21/21 一致 |
| 21 张图片 SHA-256 | 21 个唯一值 |
| 21 个源文件 | 21 个唯一源文件 |
| 同一图片被不同身份引用 | 未发现 |
| 已知 query 被用于注册 | 未发现（注册/查询路径交集 0，哈希交集 0） |
| 每个已知身份的 3 张图 | C6-A 映射记录为同一来源身份 |
| 每个未知身份的 3 张图 | C6-A 映射记录为同一来源身份 |
| manifest 身份 ID / 目录 / 图片 | 21 个路径均与 C6-A 映射一致 |
| 文件名/目录/身份 ID 错配 | 未发现 |

> 注意：C6-A 的图片来自 GitHub LFW 镜像子集，不是官方 figshare/UMass 直接下载；C6-A 报告已记录该限制。本诊断不把它描述为官方渠道。

### 5.2 重点误判样本表

| 样本对 | 实际身份关系 | 相似度 | 阈值 | 结果 | 可能原因 | 证据 |
|---|---|---:|---:|---|---|---|
| Demo Person 002 query vs Demo Person 003 register_01 | 不同身份（C6-A 源映射不同；目视为不同人物） | `0.983289` | `0.966501` | 误接受 | 模型在该小规模同质演示集上的跨身份相似度偏高；非重复图、非错配 | 源 SHA 不同；像素相关 `0.362`；aHash 距离 `14`；目视不同人 |
| Demo Person 004 query vs Demo Person 004 register_02 | 同一身份 | `0.965514` | `0.966501` | 低于阈值（扩展正样本未通过） | 同人不同姿态/背景/构图，embedding 向边界偏移 | 源 SHA 不同；像素相关 `0.128`；目视同一人 |
| Demo Person 001 query vs Demo Person 002 register_01 | 不同身份 | `0.942005` | `0.966501` | 正确拒绝 | 对照样本 | 源 SHA 不同；像素相关 `0.321` |

目视复核确认：

- `Demo Person 002 query` 与 `Demo Person 003 register_01` 是不同人物（前者戴眼镜、蓝色背景；后者短发、星条背景），不是同一图片的变体。
- `Demo Person 004 query` 与 `register_02` 是同一人物在不同姿态/背景下的照片，低分可由姿态与构图差异解释。

### 5.3 相似度分布

对 5 个身份 × 3 张图（15 张已知图片）做全部两两比较：

| 集合 | 对数 | 最小 | 25% | 中位数 | 75% | 最大 | 均值 | 标准差 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 同身份（15 对） | 15 | 0.965514 | 0.976919 | 0.986912 | 0.991411 | 0.996852 | 0.984034 | 0.009363 |
| 跨身份（90 对） | 90 | 0.941192 | 0.954335 | 0.962166 | 0.967999 | 0.983289 | 0.961427 | 0.010061 |

在 `0.966501` 下：

```text
同身份通过：14/15
同身份低于阈值：1/15
跨身份正确拒绝：62/90
跨身份误接受：28/90
```

C6-B 的特定子集：

```text
query vs 两张注册图（50 对）：
  同身份通过 9/10
  跨身份误接受 9/40

注册图 × 注册图（跨身份 80 对）：
  误接受 36/80
```

这说明：**跨身份分布的上四分位数（0.9680）已经高于阈值，且跨身份最大值 0.9833 与同身份低值 0.9655 发生重叠**。不是单一图片重复造成的局部异常。

### 5.4 阈值边界分析（仅诊断，不调参）

- 要拒绝 `0.983289` 的误接受，阈值必须大于 `0.983289`。
- 但 5 个必测正样本 `query vs register_01` 中，`0.972106`、`0.973639`、`0.981916` 会被同一阈值拒绝；即为了拒绝该误接受，至少 3/5 必测正样本会失败。
- 在 105 对已知图片上，诊断性最优阈值约为 `0.985003`，最好也只有 `99/105 = 94.29%`，仍有 6 个错误；该数字只是观察，不是可用于部署的校准值，且是在同一批数据上选的，存在泄漏。
- 因此：**不是“把阈值从 0.966501 改成某个正式值”就能解决**；同身份与跨身份分布本身重叠。

### 5.5 C6-B 记录是否可靠

- 直接重算的 embedding 与 C6-B 分数一致（差约 `2.9e-8`）。
- 注册特征与源图 10/10 余弦 `1.0`。
- DB 5 个身份、10 个特征、外键 0 违规、`integrity_check=ok`。
- 重启前后身份/特征/搜索分数一致。
- 未发现 C6-B 记录或测试过程错误；C6-B 报告把 `0.966501` 称为“正式 LFW 10 折平均阈值”，措辞应更精确地写成“LFW 逐折阈值的后处理平均值”，但不是结果记录错误。

---

## 6. R1-D：六个正式验证集结果一致性核对

只读取现有结果，未重新运行六个验证集。

| 检查项 | 结果 |
|---|---|
| 正式评估 Checkpoint | `last.pt`，SHA-256 `1fa3aa18…b8166d`，与 C6-B 相同 |
| 特征维度 | 512 |
| 特征归一化 | L2，`extract_features(normalize=True)` |
| 相似度 | 余弦/单位向量点积 |
| `0.966501` 是否来自正式评估 | 是 LFW 10 折逐折阈值的均值；但 `summary.json` 没有名为 `threshold_mean` 的字段，C6-B 计算并四舍五入 |
| 六个验证集是否同一阈值 | 否；每集独立 10 折，每折用其余 9 折选阈值；每集阈值范围不同 |
| 阈值是否明确适用于 1:N/unknown | 否；B5 是 1:1 验证协议，未校准 1:N 或 unknown |
| 正式评估图像管线 | `.bin` 为 InsightFace 预对齐 112×112 裁剪；不含 SCRFD 五点对齐 |
| C6-B 图像管线 | 原始 LFW 250×250 → SCRFD 检测 → 五点对齐 → 112×112 |
| 现有报告是否说明跨域限制 | 是：B5 报告明确“跨域部署时需重新校准”；C4/C5 文档明确“没有实验校准的通用阈值，0.42 只是示例” |

关键差异：

- 正式评估的 `0.966501` 是从 **预对齐 LFW 裁剪** 的逐折阈值统计而来；
- C6-B 使用 **SCRFD 重新对齐的原始 LFW 图片**；
- 因此该阈值不能直接视为 C6-B 图像管线的校准阈值，更不能直接视为 1:N/unknown 的业务阈值。
- 但误接受 `0.983289` 高于所有 LFW 逐折阈值（最大 `0.968509`），所以“换一个正式折阈值”也不能拒绝它；这进一步指向模型/数据重叠，而不是简单的阈值来源错误。

正式结果：

```text
LFW 95.02% (std 1.05%)
AgeDB-30 79.13%
CFP-FF 94.89%
CFP-FP 86.53%
CALFW 78.37%
CPLFW 76.78%
六集平均 85.12%
```

---

## 7. R1-E：Demo 身份名称暴露风险

### 7.1 实际暴露链

| 检查项 | 结果 | 证据 |
|---|---|---|
| `demo_data/manifest.json` 是否含 LFW 原始姓名 | **是**：5 个 `identities[].name` 为原始 LFW 姓名 | `demo_data/manifest.json` L5/L14/L23/L32/L41 |
| 后端 manifest API 是否原样返回 | **是**：`_build_group` 直接使用 `name` | `app/api/routes/demo.py` L63–88、L91–107 |
| 前端 `/demo` 是否直接展示 | **是**：模板渲染 `{{ group.name }}` | `web/src/views/DemoView.vue` L204–208 |
| 其他 API 是否泄露 | 未发现；`/api/identities` 使用 C6-B 创建的 `Demo Person 001..005` | C6-B 结果；`app/api/routes/identities.py` |
| 日志是否泄露 | C6-B 服务日志未出现 LFW 姓名 | `.../service_run1.log`、`service_run2.log` |
| 错误消息是否泄露 | 未发现；错误消息为通用业务错误 | `app/api/errors.py` |
| 数据库是否泄露 | `source_label` 为 `arcface_web_*.jpg` 临时名，不是 LFW 姓名 | C6-B DB 只读检查 |
| 是否存在“仅前端隐藏但后端仍暴露” | 不适用；前端没有隐藏，后端 manifest API 直接返回姓名 | 上述代码 |

### 7.2 结论与最小修复建议

**确认存在暴露**：`/api/demo/manifest` 和 `/demo` 页面会显示 C6-A manifest 中的原始 LFW 姓名。业务身份库本身使用的是 `Demo Person 001..005`，没有把 LFW 姓名写入注册身份。

最小修复建议（本阶段不执行）：

1. 只改演示数据边界的 `demo_data/manifest.json` 中 5 个 `identities[].name`，映射为：
   - `Demo Person 001` ～ `Demo Person 005`
2. 保留现有 `id`、目录、图片路径和文件不变；
3. 后端/前端无需改代码，manifest API 会自然返回匿名展示名；
4. C6-A 诊断报告/本地映射表包含原始姓名，建议不要与演示图片一起公开发布。

这是数据层最小改动，不需要修改 C5 业务代码。

---

## 8. R1-F：C6-B-R2 建议（不执行）

### 8.1 建议补充的测试

1. **同身份全组合**：每个身份 3 张图两两比较（15 对），记录分数分布、最低分、是否低于阈值。
2. **跨身份全组合**：5 个身份 × 3 张图两两比较（90 对），记录误接受、分数分位数；不要只测 5 对。
3. **注册图之间的交叉比较**：10 张注册图内部同/跨身份比较，区分“注册质量”与“查询质量”。
4. **query 与非本身份注册图**：保留当前 40 对，并记录每对分数和排名。
5. **阈值边界样本**：单独分析 `0.960–0.990` 区间的样本，记录同/跨身份标签；不根据结果重新挑选图片。
6. **1:1 vs 1:N 差异**：同一 query 分别做 1:1 和 1:N，比较排序/阈值行为，确认 1:N 多重比较的影响。
7. **重复提取确定性**：同一图片重复提取 3 次，确认 embedding 稳定（应完全一致或极小浮点差）。
8. **重启/重载一致性**：重启后重新提取并比较，确认 DB 向量与源图一致（C6-B 已做一次）。

### 8.2 分类建议

| 类别 | 建议 |
|---|---|
| 实现错误修复 | 目前未发现实现错误；R2 先做确定性/一致性复核，不要先改算法 |
| 阈值适用性 | 明确区分 1:1 LFW 评估阈值、1:N 业务阈值、unknown 拒识阈值；如需业务阈值，必须在独立校准集上确定，并记录 FAR/FRR；不得用同一批测试数据调参后宣称通过 |
| 演示数据局限 | 当前 5 个身份同质化较高（年龄、性别、着装、背景接近）；建议 C6-C 使用更多样化的演示身份，但不能删除本次失败样本或只挑容易样本 |
| 模型区分能力局限 | 正式 LFW 95.02% 已说明约 5% 的 pair 错误是模型当前水平；在小规模同质集上误接受更高，应作为模型/数据限制记录，而不是通过改阈值掩盖 |

### 8.3 不应做的事

- 不删除 9/40 中的失败样本；
- 不替换 C6-A 图片以“修好”结果；
- 不在同一 105 对数据上选阈值后宣称泛化通过；
- 不修改 margin/scale/归一化/相似度来让演示通过；
- 不把 C6-B 的 PARTIAL 改写为 PASS。

---

## 9. 未能确认 / 残余不确定性

1. **人物身份的独立法证确认**：本报告依据 C6-A 源映射、文件哈希、目视复核和像素统计；没有做独立的人脸身份法证或第三方人工标注。目视复核已确认关键误接受对为不同人物、低正样本对为同一人物，但这不是身份数据库级证明。
2. **六个验证集未重跑**：按任务禁止，只读取现有 JSON/报告；正式评估的 `.bin` 原始文件未在本阶段重新加载。
3. **“样本视觉相似”与“模型区分能力”无法完全分离**：两者共同导致分布重叠；但可以确认不是重复图、不是路径/ID 错配、不是特征实现错误。
4. **C6-A 数据来源**：C6-A 使用 GitHub LFW 镜像子集，非官方 figshare/UMass 直接下载；该限制已在 C6-A 报告记录，本阶段不改变其身份标签的来源说明。
5. **C6-B 临时结果文件**：`c6b_results.json`、`pairwise_metrics.json`、`r1_distributions.json` 位于仓库外临时目录；本报告引用了其哈希，未复制进仓库。

---

## 10. 最终结论

**DIAGNOSIS_COMPLETE。**

证据链结论：

1. **阈值来源已查明**：`0.966501` 是正式 LFW 10 折逐折阈值（0.9631–0.9685）的均值 `0.966501498` 的 6 位舍入；它不是项目固定配置，不是 C4/C5 默认值，也不是 1:N/unknown 的校准阈值。1:1、1:N、unknown 在代码中共享调用者阈值，边界统一为 `>=`，舍入未改变任何已记录判定。
2. **特征/相似度实现未发现错误**：注册与查询使用同一 RGB/112×112/`(x-0.5)/0.5`/L2 归一化/余弦流程；DB 10/10 BLOB 与源图特征余弦 `1.0`；API 分数与直接重算一致；无 NaN/Inf、无维度/归一化错误。
3. **误判不是图片重复或身份错配**：21 个哈希/源文件唯一；query 未用于注册；关键误接受对字节不同、源映射不同、目视不同人；低正样本对为同一人不同姿态。高相似度不能解释为重复图。
4. **9/40 误接受的主要原因是模型在当前小规模同质演示集上的区分能力局限，叠加阈值适用性问题**：跨身份分布（均值 0.9614，75% 0.9680，最大 0.9833）与同身份分布（均值 0.9840，最小 0.9655）重叠；拒绝 0.9833 会同时拒绝 3/5 必测正样本。即使诊断性最优阈值也只有 99/105，不能干净分离。
5. **C6-B 测试记录与数据库持久化可信**：重算一致、注册特征与源图一致、重启前后一致；C6-B 的 PARTIAL 结论成立。
6. **Demo 身份名称确实暴露**：manifest 原始姓名 → 后端 manifest API → `/demo` 页面均可见；业务身份库使用匿名 `Demo Person 001..005`；其他 API/日志未发现姓名泄露。最小修复是只把 manifest 的 `name` 改为匿名展示名，保留 ID/目录/图片。

本阶段只读诊断完成；**不进入 C6-B-R2，不进入 C6-C，不执行 Git 写操作**。
