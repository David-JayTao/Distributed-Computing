# 实验三：神经网络量化

刘酝潇 · 09024211。基于课程 `Lab3.ipynb`，完成 MIT EfficientML.ai Quantization 的 Q1–Q10，包括 K-means、固定标签码本微调、逐通道线性量化、偏置补偿、量化卷积与全连接、BN 融合和输入预处理。

## 文件入口

- `09024211_刘酝潇_Lab3_中文版.ipynb`：当前阅读、运行和提交入口，保留完整问答、代码和真实输出。
- `09024211_刘酝潇_Lab3.ipynb`：原完成版，供中英文对照；算法与参数不变。
- `lab3.py`：所有 Notebook 代码的独立 Python 导出。
- `report/09024211_刘酝潇_实验三报告.tex`：XeLaTeX 报告源文件。
- `submission/`：最终 PDF 和提交 ZIP；ZIP 含全部实验代码与报告源文件。
- `results/`：原始指标、逐单元耗时、数值检查和真实打包大小。
- `scripts/`：生成、执行、检查、报告与打包工具。
- `Lab3.ipynb`：未经修改的课程题目。

## 运行

在仓库根目录使用实验二的同一个 CUDA 环境：

```powershell
.\Exp2-Pruning\.venv\Scripts\python.exe -m pip install -r Exp3/requirements.txt
.\Exp2-Pruning\.venv\Scripts\python.exe -m ipykernel install --user --name distributed-labs-cn --display-name "分布式实验（本机 Python 3.11 · CUDA）"
.\Exp2-Pruning\.venv\Scripts\python.exe Exp3/scripts/execute_notebook.py
.\Exp2-Pruning\.venv\Scripts\python.exe Exp3/scripts/verify_experiment.py
.\Exp2-Pruning\.venv\Scripts\python.exe Exp3/scripts/build_report.py
```

新机器可在仓库根目录先用 Python 3.11 执行 `python -m venv Exp2-Pruning/.venv`。本机实际为 torch 2.11.0+cu128、torchvision 0.26.0+cu128、RTX 4060 Laptop。首次运行需下载官方 VGG 权重和 CIFAR-10；数据默认复用 `Exp2-Pruning/data/cifar10`，也可设置环境变量 `CIFAR10_ROOT`。预训练权重保存在 `Exp3/checkpoints/`。完整实验必须有 CUDA GPU；函数检查也包含 CPU 整数路径。

也可在 `Exp3` 目录运行 `..\Exp2-Pruning\.venv\Scripts\python.exe lab3.py`。Notebook 内核选择 `分布式实验（本机 Python 3.11 · CUDA）`，从头顺序执行。`build_notebook.py` 只在有意从原题重建时运行，会清除完成版输出；正常复现直接运行 `execute_notebook.py`。

单独解压提交 ZIP 时，进入解压后的实验根目录即可独立运行，无需实验一或二：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name distributed-labs-cn
$env:CIFAR10_ROOT = Join-Path (Get-Location) 'data/cifar10'
.\.venv\Scripts\python.exe scripts/execute_notebook.py
.\.venv\Scripts\python.exe scripts/verify_experiment.py
.\.venv\Scripts\python.exe scripts/build_report.py
```

独立运行的 Python 使用 3.11，并确保系统已安装 XeLaTeX（例如 TeX Live）以编译报告。Windows 报告字体采用 Microsoft YaHei 和 Consolas。首次联网会自动下载数据和预训练权重。

## 实现与结果口径

本次完整 10,000 张测试图片的结果如下；百分点以 FP32 为参照。

| 模型 | 量化后准确率 | 微调后最佳准确率 | 下降/百分点 |
| --- | ---: | ---: | ---: |
| FP32 | 92.95% | 92.95% | 0.00 |
| 8-bit K-means | 92.91% | 92.91%（无需训练） | 0.04 |
| 4-bit K-means | 91.78% | 92.66%（1 轮微调） | 0.29 |
| 2-bit K-means | 20.47% | 92.28%（5 轮微调） | 0.67 |
| 线性 INT8 | 92.85% | 92.85%（无需训练） | 0.10 |

独立数值和打包验证共 14 组通过。逐轮指标与文件大小见 results/；PDF 中附完整实验代码。2-bit 的阈值是否达到，以本次指标和报告为准。

大层 K-means 采用确定初始化的一维 Lloyd 更新，使用全量权重进行分配和均值计算，不创建 N×K 距离矩阵。QAT 固定标签、更新中心，空簇保留旧中心；余弦调度周期按 batch 计算，并保存与恢复最佳模型及码本。标定只使用 1,024 张训练图片。沿用课程以测试集选择 QAT 最佳 epoch 的流程，报告明确注明选择偏差。

GPU 卷积和全连接的乘加为浮点模拟，重缩放也用浮点；不能据此声称原生 INT8 延迟加速。CPU 小张量检查验证 INT32 累加代数；本机 PyTorch 的 CPU INT32 卷积不支持 dilation>1，空洞卷积只检查 GPU 模拟路径。K-means 推理将码本解码为 FP32 权重，内存不会自动缩为 2/4/8 bit；`verify_experiment.py` 另行真正打包索引并验证逐张量无损往返。数据、虚拟环境和权重不进入 Git 或提交 ZIP。
