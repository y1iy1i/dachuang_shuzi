# train_002_smoke_amp

- 目的：验证自动混合精度训练，并比较显存与速度。
- 数据：`database/dataset_002_roboflow_augmented`
- 初始模型：`yolov8s-seg.pt`
- 参数：epochs=1、imgsz=640、batch=8、device=0、workers=4、amp=True、seed=42。
- 结果：AMP 检查通过；显存约 2.32GB，单轮约 6.5 秒。
- 原运行目录：`runs/smoke_amp`
