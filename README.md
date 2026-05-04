# clip_learn

在 MNIST 上练习的简化 CLIP：图像编码器 + 文本（数字标签）编码器，用对比学习对齐图文嵌入。

## 环境

- Python 3
- PyTorch（需支持你的 CPU/GPU）
- 其他依赖见代码中的 `import`（如 `matplotlib` 用于 `inference.py` 可视化）

建议使用虚拟环境：

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch matplotlib
```

## 数据

项目内含 `mnist/` 下的 MNIST 原始文件；若你克隆后没有数据，可按 `data.py` 中的逻辑自行下载或放置到对应路径。

## 训练

训练会在当前目录生成/读取 `model.pth` 及按步数保存的检查点（如 `model_1000.pth`）。这些 `*.pth` 已加入 `.gitignore`，不会进入仓库。

```bash
python train.py
```

## 推理

需先有训练得到的 `model.pth`（本地训练生成，不参与 Git 上传）：

```bash
python inference.py
```

## 仓库说明

- 源码：`clip.py`、`imgcoder.py`、`textcoder.py`、`data.py`、`train.py`、`inference.py`
- 权重文件请只在本地保留，勿提交到 Git
