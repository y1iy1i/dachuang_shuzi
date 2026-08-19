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

## dataset_004_cleaned-dataset_augmented

- 预定用途：由修正后的“原始标注数据集”生成的增强训练数据，用于 train_005。
- 预期划分：train 580、valid 13、test 18；仅 train 做 10 倍增强。
- 当前审计状态：Roboflow v3 修正版导出已通过本地结构与标签审计；train 的 bubble/needle
  实例数高于旧 dataset_003，test 类别实例数为修正后的 `29/5/48/8/2`。
- 保护措施：`train_cleaned_data_01.py` 会核对配对、标签格式、坐标范围和修正版 test
  类别实例数，不符合时拒绝训练。

## dataset_005_960_augmented

- 用途：修正标签后的 960×960 训练数据，也是 train_006 和后续合成实验的真实数据基线。
- 划分：train 580、valid 13、test 18；仅 train 增强。
- 训练来源：58 个原始训练来源各 10 个版本。
- 规则：不得再次上传 Roboflow 做二次增强。

## dataset_006_bubble_synthetic_960

- 用途：针对小气泡召回不足的合成训练实验数据。
- 基础：完整复制 `dataset_005_960_augmented`，不覆盖基础版本。
- 划分：train 660、valid 13、test 18。
- 合成增量：仅 train 新增 80 张；small 40、white 20、medium 20。
- 来源：真实气泡供体与无气泡训练背景通过 OpenCV 同步图像/掩膜变换和羽化融合。
- QA：120 张候选中 101 张通过阈值检查，再按类别配额选入 80 张。
- 防泄漏：所有供体与背景仅来自 train；valid/test 与 dataset_005 字节级一致。
- 规则：合成图已经处于增强域，不得再次增强。
- 追踪：参见 `synthetic_manifest.csv`、`build_summary.json` 和
  `SYNTHETIC_DATASET.md`；图片、标签和完整 manifest 不进入 Git。
