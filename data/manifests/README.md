# data/manifests

该目录存放由 `scripts/build_casia_manifest.py` 生成的**小型清单文件**，
不包含任何人脸图像。

| 文件 | 说明 |
|---|---|
| `class_to_idx.json` | 身份 → 连续整数标签，键按码点升序 |
| `casia_train.csv` | `path,identity,label`，路径相对数据集根 |
| `casia_val.csv` | 可选，按身份内图片划分的监控集 |
| `corrupt_files.csv` | 可选，无法解码的图片及异常信息 |
| `inventory.json` | 统计信息与 `class_to_idx` 的 SHA-256 |

生成方式：

```bash
python scripts/build_casia_manifest.py \
    --raw data/raw/casia-webface \
    --out-dir data/manifests \
    --val-image-ratio 0.05
```

注意事项：

- 真实数据的原始图片与处理后图片**不得**提交到本目录或仓库任何位置；
- 重复构建会校验 `class_to_idx.json` 是否与当前数据一致；若身份增删导致映射变化，
  构建会拒绝覆盖并提示使用新的输出目录或实验目录；
- 当前仓库中没有真实数据的清单，只有本说明文件；
- 清单格式与校验方法见 `docs/data-pipeline.md`。
