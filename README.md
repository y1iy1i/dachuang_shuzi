# 注塑件 YOLOv8-seg 缺陷识别

使用 Ultralytics YOLOv8 Segmentation 识别注塑件表面缺陷，并输出缺陷类别、
实例分割轮廓和大致方位。

## 缺陷类别

- `bubble`
- `default`
- `needle`
- `snake`
- `weldline`

## 目录

- `train.py`：第一次正式基线训练。
- `train_optimization_01.py`：第一次优化训练及固定测试集评估。
- `train_cleaned_data_01.py`：修正标注增强数据的受控对比训练及固定测试集评估。
- `train_resolution_960.py`：dataset_005 的 960×960 分辨率对比训练。
- `train_007_bubble_synthetic.py`：加入 QA 合成气泡数据的严格对照训练。
- `compare_models_corrected_test.py`：train_004/005 的同测试集公平比较。
- `compare_train006_train007.py`：train_006/007 的 960 同测试集与气泡尺寸分档比较。
- `EXPERIMENTS_INDEX.md`：训练编号、数据版本、唯一变量和结论的统一索引。
- `WORKFLOW.md`：本地编写、GitHub同步、Ubuntu训练及结果归档的固定流程。
- `predict.py`：图片、视频或摄像头推理。
- `database/`：数据版本说明、划分清单和配置；实际图片、标签不上传 GitHub。
- `experiments/`：每次训练的编号、参数和结果说明。
- `review_results/`：基线训练曲线和混淆矩阵。
- `test_review/`：测试集预测与评估图。
- `tools/`：原始数据审计、分组和均衡划分工具。
- `offline_wheels/`：服务器网络不佳时使用的离线 Python 安装包。

## 环境

服务器项目目录：`/home/yi/yolov8seg`

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate cnn_env
cd /home/yi/yolov8seg
```

当前验证环境：Python 3.10、Ultralytics 8.4.112、PyTorch 2.13.0+cu132、
NVIDIA GeForce RTX 5070 Laptop GPU。

## 数据

GitHub 仓库不包含私有图片和 YOLO 分割标签。第一次优化训练期望服务器存在：

```text
/home/yi/yolov8seg/database/dataset_003_optimization_augmented/
├── train/images  # 580
├── train/labels  # 580
├── valid/images  # 13
├── valid/labels  # 13
├── test/images   # 18
├── test/labels   # 18
└── data.yaml
```

各数据版本的来源和用途见 `database/README.md`。

## 第一次优化训练

先查看 `TRAIN_OPTIMIZATION_01_REVIEW.md`，然后运行：

```bash
python train_optimization_01.py
```

结果保存在：

```text
experiments/train_004_optimization_01_yolov8s_seg/
```

训练期间只使用验证集进行早停；训练结束后脚本加载 `best.pt`，对固定测试集评估一次。

## 推理

```bash
python predict.py /path/to/image.jpg \
  --model experiments/train_004_optimization_01_yolov8s_seg/weights/best.pt
```

带实例分割轮廓、类别和置信度的结果保存到 `outputs/predict/`。

## 基线结果

第一次正式基线在固定测试集上的分割指标：

- Mask Precision：0.855
- Mask Recall：0.763
- Mask mAP50：0.800
- Mask mAP50-95：0.487

详细记录见 `experiments/train_003_yolov8s_seg_baseline/README.md`。

## 修正标注对比训练

参数和数据防误训检查见 `TRAIN_CLEANED_DATA_01_REVIEW.md`。确认
`dataset_004_cleaned-dataset_augmented` 已替换为由修正标注生成的增强导出后运行：

```bash
python train_cleaned_data_01.py
```

## 960 分辨率与合成气泡实验

`dataset_005_960_augmented` 用于 train_006。`dataset_006_bubble_synthetic_960`
只在 train 中追加 80 张 QA 合成气泡图，valid/test 与 dataset_005 完全一致。

```bash
python train_resolution_960.py
python train_007_bubble_synthetic.py
python compare_train006_train007.py
```

同一 test、`conf=0.10`、Mask IoU=0.50 下，train_006 与 train_007 均检出
12/29 个 bubble；train_007 的 bubble 误报由 8 境加到 11。因此合成数据实验没有
稳定改善小气泡召回，详细指标见
`experiments/compare_train006_train007_synthetic_test/`。

下一项单变量实验使用 `train_008_mask_ratio_2.py`：回到 dataset_005，保持
train_006 的其余参数不变，仅将 `mask_ratio` 从 4 改为 2。
