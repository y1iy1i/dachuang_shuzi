# train_004 / train_005 修正 test 公平对照实验

脚本：`compare_models_corrected_test.py`

## 目的

在完全相同的修正 test 上比较：

- `train_004_optimization_01_yolov8s_seg/weights/best.pt`
- `train_005_cleaned_data_yolov8s_seg/weights/best.pt`

脚本只评估，不训练、不修改权重。

## 共同条件

- 数据：`database/dataset_004_cleaned-dataset_augmented/data.yaml`
- split：`test`（18 张，固定修正标签）
- imgsz：640
- batch：16
- device：0
- workers：8
- NMS IoU：0.70
- max_det：300

## 两部分评估

### 1. 标准 Box / Mask 指标

- `conf=0.001`：用于收集完整 PR 曲线，不是部署阈值。
- 输出两个模型相同条件下的逐类 Precision、Recall、mAP50、mAP50-95。

### 2. bubble 尺寸分档

- 固定预测阈值：`conf=0.10`
- 匹配条件：预测 Mask 与真实 Mask 的 IoU ≥ 0.50
- 使用修正 test 的29个 bubble，按真实掩膜像素面积固定分档：
  - small：≤70 px，共10个，等效直径约≤9.4 px
  - medium：71–203 px，共10个，等效直径约9.5–16.1 px
  - large：≥204 px，共9个，等效直径约≥16.1 px

每个真实 bubble 使用一对一贪心匹配，两个模型使用完全相同的分档和匹配规则。

## 输出目录

`experiments/compare_train004_train005_corrected_test/`

主要文件：

- `standard_metrics_by_class.csv`
- `bubble_size_summary.csv`
- `bubble_instances.csv`
- `comparison_summary.json`
- 两个模型各自的 PR 曲线和混淆矩阵

如果输出目录已存在，脚本会拒绝运行，避免覆盖历史结果。

## 启动命令

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate cnn_env
cd /home/yi/yolov8seg
python compare_models_corrected_test.py
```

运行前需先由用户确认脚本和参数。
