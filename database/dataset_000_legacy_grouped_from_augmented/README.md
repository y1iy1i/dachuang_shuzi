# dataset_001_grouped_seed

用于重新上传 Roboflow 的分组种子数据集。共有 89 个独立来源组，按 63/13/13 分为 train/valid/test。

当前 Roboflow 导出无法证明 55 个训练来源组中哪张是未经增强的原始图。本数据集从每组选择类别覆盖最多、其次实例最多的一张代表图。它是可追溯代表图，不应被描述为可验证的相机原始文件。

同一来源组的全部增强版本只属于同一个新划分，避免数据泄漏。`manifest.csv` 记录代表图，`all_variants_manifest.csv` 记录全部 584 个版本。
