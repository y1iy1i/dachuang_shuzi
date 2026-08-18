# train_003_yolov8s_seg_baseline

- 目的：注塑件五类缺陷的首个正式 YOLOv8s-seg 基线模型。
- 类别：bubble、default、needle、snake、weldline。
- 数据：`database/dataset_002_roboflow_augmented`
- 初始模型：`yolov8s-seg.pt`
- 参数：epochs=100、imgsz=640、batch=8、device=0、workers=4、amp=True、patience=30、seed=42。
- 过程：第 18 轮因系统缺少 C 编译器中断；安装编译器后由 `last.pt` 断点续训。
- 结果：EarlyStopping 正常结束；最佳结果位于 epoch 39，使用 `weights/best.pt`。
- 验证集：Mask mAP50=0.652，Mask mAP50-95=0.450。
- 独立测试集：Mask Precision=0.855、Recall=0.763、mAP50=0.800、mAP50-95=0.487。
- 主要短板：bubble 测试 Mask Recall=0.214、mAP50=0.325。
- 原运行目录：`runs/zy_yolov8s_seg`
- 测试评估：`evaluation/test_eval`
