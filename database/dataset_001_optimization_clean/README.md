# dataset_001_optimization_clean

第一次优化训练使用的干净 YOLOv8 Segmentation 数据集。来源为 Roboflow v4 origin，共 89 张未经数据增强的 640×640 图片。

- train：58 张，可用于训练时在线增强或 Roboflow 离线增强。
- valid：13 张，禁止增强。
- test：18 张，完全保留 v4 原测试集，禁止增强，也不得参与调参。
- seed：42。
- 划分原则：在原 train+valid 中重新平衡验证集；原 test 原封不动，以便和第一次基线模型进行公平比较。

如果上传 Roboflow，只能对 train 生成增强版本。下载后应另建新的数据集版本，不得覆盖本文件夹。
