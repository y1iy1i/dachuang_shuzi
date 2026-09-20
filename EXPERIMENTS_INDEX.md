# 实验索引

本文件统一记录训练脚本、数据版本和单次实验的主要变量。已经完成的历史脚本保留在
项目根目录，不移动、不重命名，以保证服务器命令和实验记录可以复现。

## 规则

- 每次正式训练使用独立 `RUN_NAME`，并设置 `exist_ok=False`。
- 训练前必须检查脚本和全部参数，得到确认后才能启动。
- 训练只使用 train；早停只查看 valid；训练结束后才使用固定 test 一次。
- 公平对比必须使用相同 test、`imgsz`、置信度、NMS IoU 和评估脚本。
- 数据图片、标签、模型权重和 `labels.cache` 不提交 Git。

## 训练实验

| 编号 | 脚本 | 数据集 | 主要变量 | 状态与结论 |
|---|---|---|---|---|
| train_001 | `train.py` | dataset_002 | FP32 冒烟测试 | 已完成 |
| train_002 | `train.py` | dataset_002 | AMP 冒烟测试 | 已完成 |
| train_003 | `train.py` | dataset_002 | YOLOv8s-seg 640 基线 | 已完成；test Mask mAP50 0.800 |
| train_004 | `train_optimization_01.py` | dataset_003 | AdamW、受控增强 | 已完成 |
| train_005 | `train_cleaned_data_01.py` | dataset_004 | 修正标签，其他参数对齐 train_004 | 已完成 |
| train_006 | `train_resolution_960.py` | dataset_005 | `imgsz` 640→960，batch 16→6 | 已完成；当前真实数据 960 基线 |
| train_007 | `train_007_bubble_synthetic.py` | dataset_006 | train 中增加 80 张 QA 合成气泡图 | 已完成；固定阈值下 bubble TP 未增加、FP 增加 |
| train_008 | `train_008_mask_ratio_2.py` | dataset_005 | 仅 `mask_ratio` 4→2 | 已完成；固定阈值下 bubble TP 仍为 12/29，没有改善 |
| train_009 | `train_009_morebubble_cleaned_960.py` | dataset_007 | 增加真实样本并清洗模糊小气泡；`mask_ratio=4` | 当前业务首选；test Bubble Mask P/R/mAP50/mAP50-95 = 0.761/0.435/0.544/0.260 |
| train_010 | `train_010_morebubble_cleaned_mask_ratio_2_960.py` | dataset_007 | 与 train_009 严格对照，仅 `mask_ratio` 4→2 | 已完成；test Bubble Mask P/R/mAP50/mAP50-95 = 0.534/0.261/0.390/0.170，低于 train_009 |

## 关键公平比较

### train_006 与 train_007

评估脚本：`compare_train006_train007.py`

固定 `conf=0.10`、Mask IoU=0.50、`imgsz=960`：

| 模型 | bubble TP/FN | bubble FP | Precision | Recall |
|---|---:|---:|---:|---:|
| train_006 | 12/17 | 8 | 0.600 | 0.414 |
| train_007 | 12/17 | 11 | 0.522 | 0.414 |

train_007 没有提高固定阈值下的 bubble 检出数，而且 small 档由 4/10 降至
3/10。因此 train_008 回到 dataset_005，只验证更高分辨率的 mask 监督。

## train_008 对照条件

与 train_006 相同：

- `yolov8s-seg.pt`
- `dataset_005_960_augmented`
- `epochs=150`、`patience=40`
- `imgsz=960`、`batch=6`
- AdamW、`lr0=0.001`、余弦学习率
- seed 42、确定性训练
- Mosaic、MixUp、Copy-Paste、旋转和翻转关闭

唯一训练变量：

```text
train_006 mask_ratio=4
train_008 mask_ratio=2
```

## train_009 与 train_010

两次训练均使用 dataset_007、960 输入、batch 6、AdamW、相同随机种子和相同
增强设置。唯一变量为 `mask_ratio`：train_009 为 4，train_010 为 2。

同一 20 张 test 集的 Mask 指标：

| 模型 | Overall P | Overall R | Overall mAP50 | Overall mAP50-95 | Bubble P | Bubble R | Bubble mAP50 | Bubble mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train_009 | 0.863 | 0.818 | 0.854 | 0.482 | 0.761 | 0.435 | 0.544 | 0.260 |
| train_010 | 0.815 | 0.778 | 0.810 | 0.492 | 0.534 | 0.261 | 0.390 | 0.170 |

train_010 的 overall mAP50-95 略高，但所有 bubble 指标下降。因此当前以
bubble 召回为业务重点时，使用 train_009 的 `best.pt`。
