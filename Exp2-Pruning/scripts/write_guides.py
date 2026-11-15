"""Write learning materials from the actual experiment metrics."""
import json
from pathlib import Path

p = Path(__file__).resolve().parents[1]
m = json.loads((p / 'results/metrics.json').read_text('utf-8'))
d, f, c = [m[k] for k in ('dense', 'fine_grained', 'channel')]
conv = {k: v for k, v in m['sensitivity']['layers'].items() if k.startswith('backbone')}
most = min(conv, key=lambda k: sum(conv[k]) / len(conv[k]))

readme = f'''# 实验二：神经网络剪枝

刘酝潇 · 09024211 · 东南大学。实验基于课程原始 Lab2.ipynb（MIT 6.5940 EfficientML.ai Lab 1 Pruning），在 CIFAR-10 和预训练 VGG 上完成 9 题：细粒度幅值剪枝、逐层敏感度、通道排序及剪枝、微调、MACs 和 CPU 延迟比较。原始 Notebook 保持未改动。

## Windows 环境

使用 NVIDIA 显卡和已安装的 NVIDIA 驱动。本次实际版本为 Python 3.11、PyTorch {m['environment']['torch']}、torchvision {m['environment']['torchvision']}、CUDA runtime {m['environment']['cuda_runtime']}。PyTorch wheel 自带所需 CUDA runtime，不需要安装完整 CUDA Toolkit。

在本目录的 PowerShell 中：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name exp2-pruning --display-name "Python (Exp2 Pruning CUDA)"
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

应先确认 `torch.cuda.is_available()` 为 `True`。VS Code 中打开完成版 Notebook，选择 `Python (Exp2 Pruning CUDA)` 内核并从头运行。运行需要能以正常 TLS 验证访问 MIT 权重及 CIFAR-10 官方下载地址；首次下载数据约 170 MB。若下载受阻，可以将已通过 torchvision 官方 MD5 校验的 `cifar-10-python.tar.gz` 放入 `data/cifar10/`；本次实际使用本机已有的缓存，其 MD5 为 `c58f30108f718f92721af3b95e74349a`。

也可从本目录运行 `.\.venv\Scripts\python.exe scripts/execute_notebook.py`；该脚本启动干净内核并覆盖完成版 Notebook 的输出。若需重新根据新数据更新问答与报告源文件，运行 `.\.venv\Scripts\python.exe scripts/finalize_artifacts.py`。`scripts/build_notebook.py` 从原始文件重建完成版，会清空完成版输出；仅在有意重新生成时使用。报告在 `report` 目录中以 `xelatex -interaction=nonstopmode -halt-on-error 09024211_刘酝潇_Lab2_Report.tex` 编译两次。

## 本次关键结果

| 模型 | 测试准确率 | 参数量 | MACs | CPU 延迟 |
| --- | ---: | ---: | ---: | ---: |
| 稠密 | {d['accuracy']:.2f}% | {d['parameters']:,} | {d['macs']:,} | {d['cpu_latency_ms']:.3f} ms |
| 细粒度微调 | {f['accuracy']:.2f}% | {f['parameters']:,}（稠密形状） | {f['macs']:,} | {f['cpu_latency_ms']:.3f} ms |
| 通道微调 | {c['accuracy']:.2f}% | {c['parameters']:,} | {c['macs']:,} | {c['cpu_latency_ms']:.3f} ms |

细粒度非零权重理论有效大小为原模型的 {f['size_ratio']:.3%}；其真实稠密 checkpoint 为 {f['disk_bytes']/1024**2:.3f} MiB，二者不能混同。通道模型 CPU 加速 {c['cpu_speedup']:.2f} 倍。测试使用 FP32、batch 1、4 线程，每组 20 次预热、100 次计时，三组均值取中位数。具体版本、逐层配置和逐 Epoch 日志见 `results/metrics.json`。测试集同时用于敏感度选择和最佳 Epoch 选择，存在选择偏差。

## 文件

- `Lab2.ipynb`、`Lab2实验安排.md`、`分布计算实验2.pptx`：课程原始资料。
- `09024211_刘酝潇_Lab2.ipynb`：含完整代码、问答、运行输出。
- `report/`：可编辑 XeLaTeX 源文件与实测图表。
- `results/`：实测 JSON、CSV 和单元运行耗时。
- `scripts/`：生成、执行、报告和学习材料辅助脚本。
- `学习导览.md`：代码与结果的学习材料。
- `submission/09024211_刘酝潇_Lab2_Report.pdf` 和 `submission/09024211_刘酝潇_Lab2.zip`：提交物。

`.venv/`、数据和 checkpoints 不提交到 Git 或最终 ZIP。请勿把有效非零参数理论大小描述为真实稀疏文件大小。
'''
(p / 'README.md').write_text(readme, encoding='utf-8')

guide = f'''# 实验二学习导览

刘酝潇 · 09024211。原始材料位于本目录；以下单元编号从 0 开始，对应原始 Notebook 的原有顺序，完成版保留该顺序。

## 1. 目标和全流程

理解如何从一个准确率 {d['accuracy']:.2f}% 的稠密 VGG 出发，分别做细粒度和结构化通道剪枝，并分析精度、存储、计算与延迟。顺序：环境和数据 → 稠密基线 → 权重直方图 → 精细剪枝正确性 → 逐层扫描 → 基于预算选择层稀疏度 → 5 Epoch 微调 → 恢复原始稠密模型 → 通道裁切及排序 → 5 Epoch 微调 → CPU 指标比较。

完整扫描结果为 `results/sensitivity.csv`；参数配置、设备、每 Epoch 的准确率及耗时在 `results/metrics.json`。本实验不是顺序地对同一已剪模型叠加两种剪枝：两种方法都从原始 checkpoint 出发。

## 2. 单元地图与 Q1–Q9

| 单元编号 | 内容 | 学习重点 |
|---|---|---|
| 7–23 | 导入、环境检查、VGG、训练评估、加载 checkpoint 和 CIFAR-10 | 设备一致性、基础准确率 |
| 28–33 | Q1：权重直方图及解释 | 零附近集中、小权重和可剪枝性 |
| 39–44 | Q2–Q3：细粒度 mask 和原始测试 | 阈值、并列值、10 个非零元素 |
| 46–61 | Q4：pruner 和敏感度扫描 | 每次只剪一层并恢复，54 个数据点 |
| 63–73 | Q5：参数量、预算、5 Epoch 微调 | 分层权衡、持续 mask、有效大小 |
| 75–82 | Q6：恢复稠密模型、通道裁切及 MACs 断言 | 上一层输出、BN 与下一层输入同步 |
| 85–91 | Q7：通道范数排序、等价检查和微调 | 置换保持函数、微调恢复 |
| 93–98 | Q8：参数、MACs、CPU 延迟 | 统一计时条件和定义 |
| 99–104 | Q9：两类方法与手机部署 | 稀疏内核、密集算子、真实端侧测量 |

## 3. VGG、CIFAR-10 与 PyTorch 基础

VGG 按 64、128、256、256、512、512、512、512 通道堆叠 8 个 3×3 Conv-BN-ReLU 模块，间插 4 次 2×2 最大池化。输入形状 `[N,3,32,32]`，最后卷积特征是 `[N,512,2,2]`，空间均值得 `[N,512]`，线性层输出 `[N,10]` logits。CIFAR-10 有 50,000 张训练图、10,000 张测试图，分 10 类。本次训练采用随机裁切与水平翻转；测试只转换张量。图像和标签需要同模型位于 CUDA，CPU latency 测试则把模型与输入都放在 CPU。

PyTorch 的 `nn.Parameter` 是可训练权重；`state_dict` 同时包含参数和 BN 的运行统计。`model.train()` 与 `model.eval()` 改变 BN 行为。`torch.no_grad()`/`inference_mode()` 避免评估图构建；GPU 内核异步，若以后测 GPU 时间必须同步，不能套用 CPU 计时。

## 4. 关键函数和数据形状

- `VGG`：按 `ARCH` 动态搭网络，前向先 backbone，再空间均值和 classifier。
- `train`：每 batch 将数据送 CUDA，清空梯度，前向、交叉熵、反向、SGD 更新、余弦调度；细粒度训练的 callback 每步重新应用 mask。调度周期设置为 5 × batch 数，因为原训练函数每个 batch 调用一次 scheduler。
- `evaluate`：eval + inference mode，比较预测类别与标签，返回测试集百分比，不是 0–1 小数。
- `fine_grained_prune`：对张量取绝对值，按 `round(s * numel)` 找阈值，考虑阈值并列并精确控制 mask；边界 0/1 和空张量单独处理。已有零值不能复原，mask 保留数不总等于实际非零数。
- `FineGrainedPruner`：为各权重记录与其形状相同的 mask；`apply` 用逐元素乘法阻止被剪掉的连接重新增长。
- `sensitivity_scan`：逐层复制原权重，每个稀疏度独立剪枝、完整测试、恢复，再扫下一点。参数维度大于 1 的卷积及分类器都参与。
- `channel_prune`：Conv 权重为 `[Cout,Cin,Kh,Kw]`，保留上一层 `[:n_keep]` 输出、BN 的对应位置、下一层 `[:, :n_keep]` 输入，并同步 `out_channels`、`in_channels`、`num_features`。
- `get_input_channel_importance`：对下一层某输入通道的 `[Cout,Kh,Kw]` 权重求 Frobenius 范数，得到长度 `Cin` 的重要性向量。
- `apply_channel_sorting`：降序索引同时作用到前层输出、BN、后层输入；单独排序应保持网络函数，实际用随机 logits 容差和全测试集准确率验证。
- `measure_latency`：CPU `eval` 下预热、连续计时并求平均；固定 `[1,3,32,32]`、4 线程、20 次预热、100 次测试，三组取中位数。

## 5. 如何读结果

稀疏度为零元素数除以总元素数；细粒度结果有效大小比例为 {f['size_ratio']:.3%}，它仅统计非零 FP32 元素，不含稀疏索引，实际稠密保存文件为 {f['disk_bytes']/1024**2:.3f} MiB。敏感度按 0.4–0.9 六点平均精度最低定义时，最敏感卷积层为 `{most}`；该结论依赖所选评分方式。各层独立扫描无法保证同时剪枝时的结果。

本次细粒度剪枝前微调前准确率 {f['accuracy_before_finetune']:.2f}%，微调后最佳 {f['accuracy']:.2f}%；通道直接裁切 {c['unsorted_accuracy']:.2f}%，排序裁切 {c['sorted_pruned_accuracy']:.2f}%，通道微调后 {c['accuracy']:.2f}%。通道 MACs 从 {d['macs']:,} 降到 {c['macs']:,}，下降 {c['macs_reduction']:.2%}；CPU 延迟从 {d['cpu_latency_ms']:.3f} 降到 {c['cpu_latency_ms']:.3f} ms，加速 {c['cpu_speedup']:.2f} 倍。速度受算子、线程和硬件影响，不能用 MACs 降幅直接替代实测。

## 6. 常见错误

1. 原 Notebook 的 Colab `!pip ... 1>/dev/null` 不适用于 Windows；先为选中的 .venv 安装依赖。
2. 原下载函数全局禁用 TLS 验证，完成版使用正常证书验证；权重用 `weights_only=True`。
3. 使用当前 PyTorch 时检查 dtype/device，mask 要随权重同设备，空 tensor、全保留、全剪和阈值并列要处理。
4. Windows Notebook 的多进程 DataLoader 可能递归启动；本实验使用 `num_workers=0`。显存不足时减小 batch。
5. 只裁 Conv 而忘 BN 运行均值/方差、下一层输入或模块元数据会导致错误；通道排序若相邻层不同时重排会改变模型功能。
6. 细粒度零值在稠密张量中仍占存储和普通稠密卷积计算；原始稠密模型恢复后才能公平对比通道方法。
7. 测试集用于选超参数和最佳 epoch 有选择偏差；正式研究应独立划分验证集并预留测试集。

## 7. 答辩问题

1. **为什么阈值有并列时只用 `importance > threshold` 有问题？** 多个值恰好等于阈值会被一起删除，超出目标个数；代码对并列值按确定顺序补齐 mask。
2. **为什么稀疏度接近 75% 不代表磁盘自然缩小 75%？** 稠密 state_dict 仍保存零元素；稀疏格式还要保存索引和格式元数据。
3. **为什么 30% 通道剪枝可能带来约 50% 的 MACs 降幅？** 中间卷积的输入和输出通道都约乘 0.7，乘积约为 0.49；首尾及取整使实际不完全相同。
4. **通道排序为什么理论上不改变输出？** 前一层输出及 BN 的同一置换，与下一层输入的相同置换相互抵消；实测最大 logits 误差 {c['sorting_max_abs_logit_error']:.2e}。
5. **手机上优先选择哪种？** 在一般稠密推理引擎上优先通道剪枝；若手机支持稀疏内核则需重新对比。最终还须在真实手机上测延迟、精度、功耗。
'''
(p / '学习导览.md').write_text(guide, encoding='utf-8')
print('README and learning guide written')
