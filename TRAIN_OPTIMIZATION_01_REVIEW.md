# 第一次优化训练参数（待确认）

脚本：`train_optimization_01.py`

## 数据与模型

- 数据：`database/dataset_003_optimization_augmented/data.yaml`
- 训练/验证/测试：580/13/18
- 初始权重：官方 `yolov8s-seg.pt`
- 不使用旧 `best.pt` 续训，避免新的验证集与旧训练数据发生泄漏。
- 输出：`experiments/train_004_optimization_01_yolov8s_seg`

## 核心参数

- `epochs=150`，`patience=40`
- `imgsz=640`
- `batch=16`：预计比第一次的 batch 8 使用更多显存；如显存不足再降为 12 或 8。
- `amp=True`
- `optimizer=AdamW`
- `lr0=0.001`，余弦学习率下降
- `cache=ram`，`workers=8`
- 随机种子 42，确定性训练

## 增强策略

Roboflow 已将每个训练来源增强为 10 个版本，因此关闭在线旋转、翻转、Mosaic、
MixUp 和 Copy-Paste，只保留 5% 明度、2% 平移和 5% 缩放的小扰动，避免同一图片
被重复施加强增强而破坏细小缺陷纹理。

## 测试规则

训练期间只看 valid。训练和早停结束后，脚本加载 `best.pt`，只在固定 test 上评估一次，
并把结果写入本次实验目录。test 不参与选择 epoch 或修改参数。
