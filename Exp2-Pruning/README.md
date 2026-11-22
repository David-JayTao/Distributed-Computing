# 实验二：神经网络剪枝

刘酝潇 · 09024211 · 东南大学。实验基于课程原始 Lab2.ipynb（MIT 6.5940 EfficientML.ai Lab 1 Pruning），在 CIFAR-10 和预训练 VGG 上完成 9 题：细粒度幅值剪枝、逐层敏感度、通道排序及剪枝、微调、MACs 和 CPU 延迟比较。原始 Notebook 保持未改动。

**当前阅读与提交入口：`09024211_刘酝潇_Lab2_中文版.ipynb`。** 题目、推导、注释和显示提示已中文化，算法与参数保持一致；原完成版保留对照。推荐从仓库根目录运行 `运行中文实验.ps1`，自动完整运行两个实验并同步更新报告、提交包，详见 `../本机中文运行说明.md`。

## Windows 环境

使用 NVIDIA 显卡和已安装的 NVIDIA 驱动。本次实际版本为 Python 3.11、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、CUDA runtime 12.8。PyTorch wheel 自带所需 CUDA runtime，不需要安装完整 CUDA Toolkit。

在本目录的 PowerShell 中：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name distributed-labs-cn --display-name "分布式实验（本机 Python 3.11 · CUDA）"
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

应先确认 `torch.cuda.is_available()` 为 `True`。VS Code 中打开完成版 Notebook，选择 `分布式实验（本机 Python 3.11 · CUDA）` 内核并从头运行。运行需要能以正常 TLS 验证访问 MIT 权重及 CIFAR-10 官方下载地址；首次下载数据约 170 MB。若下载受阻，可以将已通过 torchvision 官方 MD5 校验的 `cifar-10-python.tar.gz` 放入 `data/cifar10/`；本次实际使用本机已有的缓存，其 MD5 为 `c58f30108f718f92721af3b95e74349a`。

也可从本目录运行 `.\.venv\Scripts\python.exe scripts/execute_notebook.py`；该脚本启动干净内核并覆盖完成版 Notebook 的输出。若需重新根据新数据更新问答与报告源文件，运行 `.\.venv\Scripts\python.exe scripts/finalize_artifacts.py`。`scripts/build_notebook.py` 从原始文件重建完成版，会清空完成版输出；仅在有意重新生成时使用。报告在 `report` 目录中以 `xelatex -interaction=nonstopmode -halt-on-error 09024211_刘酝潇_Lab2_Report.tex` 编译两次。

## 本次关键结果

| 模型 | 测试准确率 | 参数量 | MACs | CPU 延迟 |
| --- | ---: | ---: | ---: | ---: |
| 稠密 | 92.95% | 9,228,362 | 606,164,480 | 14.827 ms |
| 细粒度微调 | 92.98% | 9,228,362 | 606,164,480 | 15.240 ms |
| 通道微调 | 92.80% | 5,013,666 | 305,388,064 | 11.322 ms |

细粒度非零权重的理论有效大小为原模型的 25.000%，实际稠密 checkpoint 为 35.241 MiB；二者不能混同。通道模型本次 CPU 加速 1.31 倍。
测试使用 FP32、batch=1、4 线程，每组 20 次预热、100 次计时，三组均值取中位数。指标来自本次中文版的完整运行，详见 results/metrics.json。测试集复用于敏感度和最佳 Epoch 选择，存在选择偏差。

## 文件

- `Lab2.ipynb`、`Lab2实验安排.md`、`分布计算实验2.pptx`：课程原始资料。
- `09024211_刘酝潇_Lab2_中文版.ipynb`：当前提交版，含完整中文说明、代码、问答与真实输出；原完成版供对照。
- `report/`：可编辑 XeLaTeX 源文件与实测图表。
- `results/`：实测 JSON、CSV 和单元运行耗时。
- `scripts/`：生成、执行、报告和学习材料辅助脚本。
- `学习导览.md`：代码与结果的学习材料。
- `submission/09024211_刘酝潇_Lab2_Report.pdf` 和 `submission/09024211_刘酝潇_Lab2.zip`：提交物。

`.venv/`、数据和 checkpoints 不提交到 Git 或最终 ZIP。请勿把有效非零参数理论大小描述为真实稀疏文件大小。
