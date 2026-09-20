# 项目工作流

## 角色分工

- Mac 主工作区：`/Users/yi/Desktop/yolov8seg`
  - 唯一的代码编辑位置。
  - 负责 Git 提交、GitHub 推送、实验说明和模型结果归档。
- GitHub：`https://github.com/y1iy1i/dachuang_shuzi`
  - 代码、训练脚本、数据集配置、实验索引的唯一版本来源。
- Ubuntu GPU 训练机：`/home/yi/yolov8seg`
  - 只从 GitHub 拉取代码、保存私有数据集并运行训练。
  - 图片、标签、权重和完整训练输出均不提交 Git。

## 每次开始新实验

在 Mac 完成脚本、配置和实验索引修改：

```bash
cd /Users/yi/Desktop/yolov8seg
git status
git add README.md EXPERIMENTS_INDEX.md WORKFLOW.md train_*.py tools/ database/*/data.yaml
git commit -m "Add train_XXX experiment"
git push origin main
```

在 Ubuntu 确认没有本地代码修改后拉取同一提交：

```bash
cd /home/yi/yolov8seg
git status
git pull --ff-only origin main
git log -1 --oneline
```

训练前必须先检查脚本、数据版本与参数；用户确认后才运行：

```bash
conda activate cnn_env
python train_XXX.py
```

## 私有数据与训练结果

以下内容不进入 GitHub：

- `database/**/images/` 与 `database/**/labels/`
- `*.pt`、`*.pth`、`*.onnx`、`*.engine`
- `experiments/train_*/`、`runs/`
- SSH 密钥和环境变量

数据集通过 VS Code、`scp` 或 `rsync` 上传到 Ubuntu 的 `database/`。训练完成后，
下载 `best.pt`、`results.csv`、曲线图和关键可视化到 Mac；只将整理后的实验结论写入
`EXPERIMENTS_INDEX.md` 后提交。

## 当前业务模型

当前以 bubble 召回为主的推荐模型是：

```text
experiments/train_009_morebubble_cleaned_960_yolov8s_seg/weights/best.pt
```

本地副本位于：

```text
/Users/yi/Desktop/yolov8seg/experiments/train_009_morebubble_cleaned_960_yolov8s_seg/weights/best.pt
```
