# train_001_smoke_fp32

- 目的：验证 YOLOv8-seg、数据读取、分割标签和 RTX 5070 GPU 训练流程。
- 数据：`database/dataset_002_roboflow_augmented`
- 初始模型：`yolov8s-seg.pt`
- 参数：epochs=1、imgsz=640、batch=8、device=0、workers=4、amp=False、seed=42。
- 结果：训练、验证、权重保存均成功；GPU 显存约 4.4GB。
- 原运行目录：`runs/smoke`
