# 数据库版本索引

## dataset_001_optimization_clean

- 用途：第一次优化训练的干净基准数据集，也是后续 Roboflow 增强的种子数据。
- 来源：`zy.v4-origin.yolov8`，89 张未经过数据增强的 640×640 图片及分割标签。
- 划分：train 58、valid 13、test 18。
- 规则：只允许增强 train；valid 和 test 禁止增强。
- 可比性：test 完整保留 Roboflow v4 原测试集，以便和第一次基线模型公平比较。
- 复现信息：`manifest.csv`、`split_summary.json` 和随机种子 42。

## dataset_002_roboflow_augmented

- 用途：复现 train_001 至 train_003。
- 内容：Roboflow v3 YOLOv8-seg 导出的 584 张图片和 584 个标签。
- 原有划分：train 550、valid 16、test 18。
- 来源结构：训练集 550 张来自 55 个来源组的多次增强。
- 注意：不得把这个版本再次上传 Roboflow 做二次增强。

## dataset_000_legacy_grouped_from_augmented

- 用途：仅用于保留历史追踪信息，不用于训练或再次增强。
- 内容：此前从 v3 增强版中按来源组挑出的 89 张代表图。
- 问题：其中部分训练图片已经经过增强，所以从原来的 `dataset_001` 降级归档为 `dataset_000`。

## dataset_003_optimization_augmented

- 用途：第一次优化训练的实际输入数据集。
- 来源：由 `dataset_001_optimization_clean` 在 Roboflow 生成。
- 划分：train 580、valid 13、test 18。
- 增强范围：仅 train；58 个训练来源各 10 个版本。
- 防泄漏：train/valid/test 来源零重叠，valid/test 未增强。
- 规则：不得再次增强；下一轮增强必须重新从干净的 `dataset_001` 生成。
