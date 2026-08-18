# 训练实验索引

每次训练使用独立编号。服务器上的每个实验目录保存完整运行文件、`weights/best.pt`、`weights/last.pt`、参数和图表。

| 编号 | 文件夹 | 内容 | 数据版本 | 状态 |
|---|---|---|---|---|
| 001 | `train_001_smoke_fp32` | YOLOv8s-seg，1 epoch，AMP 关闭 | dataset_002 | 完成 |
| 002 | `train_002_smoke_amp` | YOLOv8s-seg，1 epoch，AMP 开启 | dataset_002 | 完成 |
| 003 | `train_003_yolov8s_seg_baseline` | 正式基线训练，最长 100 epoch，早停 | dataset_002 | 完成 |

新增训练时使用下一个连续编号，不覆盖旧实验。
