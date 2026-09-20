# 960分辨率训练参数

脚本：`train_resolution_960.py`

## 实验设置

- 数据：`database/dataset_005_960_augmented/data.yaml`
- 初始权重：官方 `yolov8s-seg.pt`
- 输出：`experiments/train_006_resolution_960_yolov8s_seg`
- `epochs=150`，`patience=40`
- `imgsz=960`，`batch=6`
- `optimizer=AdamW`
- `lr0=0.001`，`lrf=0.01`，余弦学习率
- `weight_decay=0.0005`，`warmup_epochs=3`
- `amp=True`，`cache=ram`，`workers=8`
- `seed=42`，`deterministic=True`
- 保持train_005的轻量在线扰动，关闭Mosaic、MixUp和Copy-Paste。
- 训练结束后使用best.pt在固定test上评估一次，评估尺寸同为960。

相较train_005，只改变输入/数据导出尺寸640→960，并将batch从16降至6以适配显存。

脚本启动前会检查580/13/18配对、960尺寸、分割坐标、修正版test类别数量以及输出目录是否已存在。

## 启动命令

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate cnn_env
cd /home/yi/yolov8seg
python train_resolution_960.py
```

运行前必须由用户确认。
