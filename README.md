# 分布式计算新技术实验

刘酝潇 · 09024211 · 东南大学。

实验二、三请优先打开文件名带 **`_中文版.ipynb`** 的完成版。统一选择 **分布式实验（本机 Python 3.11 · CUDA）** 内核；可通过根目录 `运行中文实验.ps1` 完整重跑并更新报告与提交包。具体入口见 [本机中文运行说明](本机中文运行说明.md)。两份原完成版与课程原题均保留用于对照。

本地唯一工作仓库与 GitHub 远端均为 `Distributed-Computing`，实验按子目录维护，不再创建带 `exp2`、`final` 等后缀的平行副本。

| 实验 | 内容 | 入口 |
| --- | --- | --- |
| 实验一 | Go MapReduce：任务调度、并发与故障恢复 | [测试记录](docs/实验一测试记录.md)、[学习导览](docs/实验一学习导览.md) |
| 实验二 | VGG/CIFAR-10 细粒度剪枝与通道剪枝 | [代码、报告及运行说明](Exp2-Pruning/README.md) |
| 实验三 | K-means 量化、量化感知训练与 INT8 线性量化 | [代码、报告及运行说明](Exp3/README.md) |

```text
Distributed-Computing/
├── Exp1-MapReduce/    # 实验一资料、Go 实现与报告
├── Exp2-Pruning/      # 实验二完成版、实测结果和提交材料
├── Exp3/              # 实验三原题、完成版、全部代码与 LaTeX 报告
└── docs/              # 测试记录、学习材料与仓库整理记录
```

实验一在 WSL/Linux 中从 `Exp1-MapReduce/mit-lab/src` 执行 `make mr`，需要 Go、make 和 Unix socket/plugin 支持。实验二与三共用本地 `Exp2-Pruning/.venv` CUDA 环境，数据集默认共用 `Exp2-Pruning/data/cifar10`。这些环境、数据、大权重及编译临时文件均由 Git 忽略；Git 仅保存代码、课程资料、结果和报告。新机器的安装和完整复现命令见各实验 README。

实验三正式交付位于 `Exp3/submission/`，包含署名 PDF、完整可编辑 LaTeX 源文件、Notebook 和 Python 代码。整理来源与旧目录可恢复位置见 [仓库整理记录](docs/仓库整理记录.md)。
