# dataset_003_optimization_augmented

第一次优化训练使用的 Roboflow 增强数据集，由
`dataset_001_optimization_clean` 生成。

- train：580 张，来自 58 个独立来源，每个来源 10 个版本。
- valid：13 张未增强图片。
- test：18 张未增强图片，保持第一次基线的固定测试集。
- train/valid/test 来源重叠：0。
- 图片与标签：611 对，全部配对且 YOLOv8 Segmentation 标签格式合法。

Roboflow 增强参数：

- 水平翻转概率 50%。
- 随机裁剪 0%–8%。
- 随机旋转 -15°–+15°。
- 随机亮度调整 -15%–+15%。
- 随机曝光调整 -10%–+10%。

本文件夹是第一次优化训练的实际输入数据版本。不要再次对它做离线增强；
下一轮增强必须从 `dataset_001_optimization_clean` 重新生成。
