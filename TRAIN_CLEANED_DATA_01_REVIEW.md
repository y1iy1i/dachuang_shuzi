# 修正标注数据训练参数

脚本：`train_cleaned_data_01.py`

## 实验目的

- 输入数据：`database/dataset_004_cleaned-dataset_augmented/data.yaml`
- 初始权重：官方 `yolov8s-seg.pt`
- 输出目录：`experiments/train_005_cleaned_data_yolov8s_seg`
- 主要对比对象：`train_004_optimization_01_yolov8s_seg`
- 重点指标：固定测试集上的 `bubble` Mask Precision、Recall、mAP50 和 mAP50-95。

为了单独测量标注修正带来的影响，本轮保持 train_004 的模型、随机种子和训练超参数不变，
不从旧模型的 `best.pt` 继续训练。

## 训练参数

- `epochs=150`，`patience=40`
- `imgsz=640`，`batch=16`
- `optimizer=AdamW`
- `lr0=0.001`，`lrf=0.01`，余弦学习率
- `weight_decay=0.0005`，`warmup_epochs=3`
- `amp=True`，`cache=ram`，`workers=8`
- `seed=42`，`deterministic=True`
- Roboflow 已离线增强 10 倍；在线仅保留 5% 明度、2% 平移和 5% 缩放。
- 关闭旋转、翻转、Mosaic、MixUp 和 Copy-Paste，避免二次强增强。

## 数据保护检查

脚本启动前检查三个 split 的图片和标签是否一一配对、分割行格式和坐标范围，并核对修正版
固定测试集的类别实例数。如果 test 不是修正后的 `29/5/48/8/2`，脚本会终止，防止误用旧标签。

2026-08-18 本地审计已通过：train/valid/test 分别为 580/13/18，全部图片与标签配对，
全部为 640×640，无空标签、损坏图片或非法坐标；58 个训练来源各有 10 个版本，三个 split
来源零重叠。test 与修正后的原始 test 图片、标签逐文件一致。

Roboflow v3 导出的 `data.yaml` 相对路径已修正为 `train/images`、`valid/images`、
`test/images`。

## 启动命令

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate cnn_env
cd /home/yi/yolov8seg
python train_cleaned_data_01.py
```

训练只使用 valid 做早停。训练结束后，脚本加载 `best.pt`，在固定 test 上评估一次。
