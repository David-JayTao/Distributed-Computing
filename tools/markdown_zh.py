"""按原单元编号完整翻译课程说明；公式、题号、链接与图片保留。"""
LAB2 = {
3: '''## 实验目标
本实验通过剪枝经典神经网络，减小模型大小与推理延迟，具体目标如下：
- 理解**剪枝**的基本概念。
- 实现并应用**细粒度剪枝**。
- 实现并应用**通道剪枝**。
- 初步理解剪枝带来的性能改善，例如推理加速。
- 理解两种剪枝方法的差异与取舍。''',
4: '''## 内容安排
实验包含**细粒度剪枝**和**通道剪枝**两部分，共 **9 题**：
- 细粒度剪枝：第 1—5 题，共 5 题。
- 通道剪枝：第 6—8 题，共 3 题。
- 第 9 题比较细粒度剪枝与通道剪枝。''',
5: '# 环境准备',
6: '首先安装依赖，下载数据集和预训练模型。本实验沿用入门实验中的 CIFAR-10 数据集与 VGG 网络。',
14: '辅助函数：计算量、模型大小等指标。',
16: '定义用于验证实现正确性的辅助函数。',
18: '加载预训练模型与 CIFAR-10 数据集。',
21: '# 首先评估稠密模型的准确率与大小',
22: '神经网络已广泛用于各类应用。这里加载的预训练 VGG 用于 CIFAR-10 图像分类。首先评估该模型的准确率与大小。',
24: '大型神经网络虽然能力强，但也消耗较多存储、内存带宽和计算资源。从上面的结果可见，即使只是将 $32\\times32$ 图片分为 10 类，模型也可达到约 35 MiB。对于嵌入式移动应用，这样的资源需求往往难以承受。',
25: '因此，可以使用神经网络剪枝，降低包含深度神经网络的移动应用的存储与传输成本。剪枝的目标是在保持准确率的同时减小模型。',
26: '# 观察权重数值的分布',
27: '开始剪枝前，先观察稠密模型各层的权重分布。',
29: '## 第 1 题（10 分）\n\n根据上面的权重直方图回答以下问题。',
30: '### 第 1.1 题（5 分）\n\n不同层的权重分布有哪些共同特征？',
32: '### 第 1.2 题（5 分）\n\n这些特征如何帮助进行剪枝？',
34: '# 细粒度剪枝',
35: r'''本节实现并应用细粒度剪枝。它移除重要性最低的连接，使权重张量 $W$ 变得稀疏。用**稀疏度**表示稀疏程度：
> $\mathrm{sparsity} := \#\mathrm{Zeros} / \#W = 1 - \#\mathrm{Nonzeros} / \#W$

其中 $\#W$ 是 $W$ 的元素总数。给定目标稀疏度 $s$，将 $W$ 与二值掩码 $M$ 相乘，屏蔽被删除的权重：
> $v_{\mathrm{thr}} = \texttt{kthvalue}(Importance, \#W \cdot s)$
>
> $M = Importance > v_{\mathrm{thr}}$
>
> $W = W \cdot M$

其中，$Importance$ 是与 $W$ 形状相同的重要性张量；$\texttt{kthvalue}(X,k)$ 查找 $X$ 中第 $k$ 小的值；$v_{\mathrm{thr}}$ 为剪枝阈值。''',
36: r'''## 基于幅值的剪枝
细粒度剪枝中，常用权重的绝对值衡量重要性，即 $Importance=|W|$。
这种方法称为**基于幅值的剪枝**，参见论文[《同时学习权重与连接以实现高效神经网络》](https://arxiv.org/pdf/1506.02626.pdf)。''',
38: '''### 第 2 题（15 分）
补全下方基于幅值的细粒度剪枝函数。

**提示：**
- 第 1 步计算剪枝后的零元素数量 `num_zeros`。它必须是整数，可用 `round()` 或 `int()` 转换；本实验采用 `round()`。
- 第 2 步计算权重张量的重要性 `importance`。可用 [`torch.abs()`](https://pytorch.org/docs/stable/generated/torch.abs.html#torch.abs)、[`torch.Tensor.abs()`](https://pytorch.org/docs/stable/generated/torch.Tensor.abs.html#torch.Tensor.abs)、[`torch.Tensor.abs_()`](https://pytorch.org/docs/stable/generated/torch.Tensor.abs_.html)。
- 第 3 步计算剪枝阈值 `threshold`，移除重要性低于阈值的连接。可用 [`torch.kthvalue()`](https://pytorch.org/docs/stable/generated/torch.kthvalue.html)、[`torch.Tensor.kthvalue()`](https://pytorch.org/docs/stable/generated/torch.Tensor.kthvalue.html)、[`torch.topk()`](https://pytorch.org/docs/stable/generated/torch.topk.html)。
- 第 4 步按阈值计算掩码 `mask`：**1** 表示保留连接，**0** 表示删除连接，即 `mask = importance > threshold`。可用 [`torch.gt()`](https://pytorch.org/docs/stable/generated/torch.gt.html?highlight=torch%20gt#torch.gt)。''',
40: '将上面的函数应用于一个示例张量，验证细粒度剪枝的实现。',
42: '### 第 3 题（5 分）',
43: '上一个单元绘制剪枝前后的张量：蓝色表示非零值，灰色表示零。请修改下方单元的 `target_sparsity`，使剪枝后只剩 10 个非零元素。',
45: '将细粒度剪枝函数封装为 `FineGrainedPruner` 类，对整个模型剪枝。该类记录每层掩码，在模型权重更新后重新应用掩码，确保模型始终保持对应的稀疏模式。',
47: '## 敏感度扫描',
48: '''不同层对模型性能的贡献不同，因此很难直接确定各层合适的稀疏度。常见方法是敏感度扫描。

扫描时每次只剪一层，观察准确率下降；遍历不同稀疏度，即可绘制该层的敏感度曲线，即准确率与稀疏度的关系。

下图为敏感度曲线示例：横轴为稀疏度，也就是被删除参数的比例，纵轴为验证准确率。图片来自[《同时学习权重与连接以实现高效神经网络》](https://arxiv.org/pdf/1506.02626.pdf)的图 6。''',
50: '下方单元定义敏感度扫描函数，返回扫描的稀疏度，以及每个待剪权重张量在各稀疏度下的准确率列表。',
52: '运行后续单元绘制敏感度曲线。原题预计约需 2 分钟，实际耗时取决于本机硬件。',
55: '### 第 4 题（15 分）\n\n根据上面的敏感度曲线回答以下问题。',
56: '#### 第 4.1 题（5 分）\n\n剪枝稀疏度与模型准确率是什么关系？也就是说，稀疏度提高时，准确率上升还是下降？',
58: '#### 第 4.2 题（5 分）\n\n所有层的敏感度都相同吗？',
60: '#### 第 4.3 题（5 分）\n\n哪一层对剪枝稀疏度最敏感？',
62: '## 各层参数量\n\n除准确率外，各层参数量也影响稀疏度选择。参数较多的层通常需要承担更大的稀疏度。运行下方单元，绘制整个模型各层的参数数量分布。',
64: '## 结合敏感度曲线和参数量分布选择稀疏度',
65: '''### 第 5 题（10 分）
根据敏感度曲线与模型各层参数量分布，为每层选择稀疏度。

注意：整体压缩率主要由参数较多的层决定，不同层对剪枝的敏感程度也不同，参见第 4 题。

请使剪枝后稀疏模型的大小为稠密模型的 25%，并使微调后的验证准确率高于 92.5%。

**提示：**
- 参数较多的层应采用较高稀疏度，参见参数量分布图。
- 对稀疏度敏感、准确率下降较快的层应采用较低稀疏度，参见敏感度曲线。''',
67: '根据定义的 `sparsity_dict` 运行下方单元，对模型剪枝，并打印稀疏模型的信息。',
69: '## 微调细粒度剪枝后的模型',
70: '从上一单元的输出可见，细粒度剪枝移除了大部分权重，但准确率也下降了。因此需要微调稀疏模型以恢复准确率。运行下方单元完成微调；原题预计约需 3 分钟，实际耗时取决于本机硬件。',
72: '运行下方单元，查看最佳微调稀疏模型的信息。',
74: '# 通道剪枝\n\n本节实现通道剪枝。它删除整个通道，因而可以在 GPU 等现有硬件上获得推理加速。类似地，按权重幅值衡量重要性，这里使用 Frobenius 范数，删除较不重要的通道。',
76: r'''## 删除通道权重
与细粒度剪枝不同，通道剪枝可以直接从张量中删除权重，减少输出通道数：
> $\#\mathrm{out\_channels}_{\mathrm{new}} = \#\mathrm{out\_channels}_{\mathrm{origin}} \cdot (1 - \mathrm{sparsity})$

通道剪枝后的 $W$ 仍为稠密张量，因此这里将稀疏度称为**剪枝比例**。

各层可使用不同的剪枝比例，但本节先统一使用同一比例。目标是将计算量降低约一半，对应统一删除约 30% 的通道，请思考原因。

完成本节后也可尝试逐层剪枝比例，将比例列表传入 `channel_prune` 函数。''',
77: r'''### 第 6 题（10 分）
补全下方通道剪枝函数。这里先用朴素方式，只保留最前面的 $\#\mathrm{out\_channels}_{\mathrm{new}}$ 个输出通道，删除其他通道。''',
79: '运行下方单元进行正确性检查，确认实现无误。',
81: '评估统一删除 30% 通道后的性能。可以看到，直接移除 30% 的通道可能导致较低准确率。',
83: r'''## 按重要性对通道排序
各层直接删去 30% 通道会显著降低准确率。改进方法是识别并删除**较不重要**的通道。常见标准是计算下一层中各输入通道对应权重的 Frobenius 范数：
> $importance_{i} = \|W_{i}\|_2, \;\; i = 0, 1, 2,\cdots, \#\mathrm{in\_channels}-1$

将通道按重要性从大到小排序，然后为每层保留前 $k$ 个通道。''',
84: '### 第 7 题（15 分）\n\n补全下方函数，按 Frobenius 范数对权重张量的通道排序。\n\n**提示：** 可用 [`torch.norm`](https://pytorch.org/docs/master/generated/torch.norm.html?highlight=torch+norm#torch.norm) 计算张量的 Frobenius 范数。',
86: '运行下方单元，检查通道排序的结果是否正确。',
88: '最后比较排序与不排序时，剪枝模型的准确率。',
90: '通道排序可能小幅改善剪枝后的准确率，但精度仍可能大幅下降，这是通道剪枝中的常见现象。可以通过微调恢复准确率。',
92: '## 测量剪枝带来的加速\n\n微调后，模型的准确率基本恢复。通道剪枝通常比细粒度剪枝更难恢复精度，但无需专用模型格式，就能直接减少模型大小和计算量，也可能加速 GPU 推理。下面比较模型大小、计算量和延迟。',
94: '### 第 8 题（10 分）\n\n根据上一单元的输出回答以下问题。',
95: '#### 第 8.1 题（5 分）\n\n为什么删除 30% 的通道，大致能减少 50% 的计算量？',
97: '#### 第 8.2 题（5 分）\n\n为什么延迟降低比例通常略小于计算量降低比例？',
99: '# 比较细粒度剪枝与通道剪枝',
100: '## 第 9 题（10 分）\n\n完成本实验后，你应已熟悉细粒度剪枝和通道剪枝。根据课堂和实验所学回答以下问题。',
101: '### 第 9.1 题（5 分）\n\n细粒度剪枝与通道剪枝各有哪些优点和缺点？可从压缩率、准确率、延迟、硬件支持（例如是否需要专用加速器）等角度讨论。',
103: '### 第 9.2 题（5 分）\n\n如果要让模型在智能手机上运行更快，你会选择哪种剪枝方法？为什么？',
}

LAB3 = {
1: '本课程 Notebook 提供 MIT 量化实验的代码与框架，可在其中完成解答。MIT 原课程编号为实验二，本课程将其作为实验三。',
2: '完成实验后，可填写这份[反馈问卷](https://forms.gle/Q17ttphz5wLQQcRn9)。课程团队希望了解你的建议，以改进实验。',
3: '''## 实验目标
通过量化经典神经网络，降低模型大小与延迟，具体目标如下：
- 理解**量化**的基本概念。
- 实现并应用 **K-means 量化**。
- 实现并应用针对 K-means 的**量化感知训练**。
- 实现并应用**线性量化**。
- 实现并应用线性量化中的**整数推理**。
- 初步理解量化带来的性能改善，例如加速。
- 理解两类量化方法的差异与取舍。''',
4: '''## 内容安排
实验包含 **K-means 量化**和**线性量化**两部分，共 **10 题**：
- K-means 量化：第 1—3 题，共 3 题。
- 线性量化：第 4—9 题，共 6 题。
- 第 10 题比较 K-means 量化与线性量化。''',
5: '# 环境准备',
6: '首先安装依赖，下载数据集与预训练模型。本实验沿用入门实验中的 CIFAR-10 数据集与 VGG 网络。',
14: '辅助函数：计算量、模型大小等指标。',
17: '定义用于验证实现正确性的辅助函数。',
21: '加载预训练模型。',
24: '# 首先评估 FP32 模型的准确率与大小',
26: '# K-means 量化',
27: '网络量化通过降低表示每个权重所需的位数压缩深度网络。在相应硬件支持下，量化网络也可以获得更快的推理速度。',
28: '本节按照论文[《深度压缩：结合剪枝、训练量化与霍夫曼编码压缩深度神经网络》](https://arxiv.org/pdf/1510.00149.pdf)，研究神经网络的 K-means 量化。',
30: r'''$n$ 位 K-means 量化将连接划分为 $2^n$ 个簇，同一簇中的连接共享一个权重值。

因此需创建一个码本，包含：
- `centroids`：$2^n$ 个 FP32 聚类中心。
- `labels`：与原始 FP32 权重张量元素数相同的 $n$ 位整数标签，每个整数表示对应权重所属的簇。

推理时，根据码本恢复 FP32 权重张量：
> ***quantized_weight* = *codebook.centroids*\[*codebook.labels*\].view_as(weight)**''',
32: '## 第 1 题（10 分）\n\n补全下方 K-means 量化函数。',
34: '将上面的函数用于一个示例张量，验证 K-means 量化的实现。',
36: '## 第 2 题（10 分）',
37: '上一个单元执行 2 位 K-means 量化，并绘制量化前后的张量。每个簇用一种颜色表示，量化后的张量有 4 种不同颜色。根据这一现象回答以下问题。',
38: '### 第 2.1 题（5 分）\n\n如果执行 4 位 K-means 量化，量化后的张量会显示多少种不同颜色？',
40: '### 第 2.2 题（5 分）\n\n如果执行 $n$ 位 K-means 量化，量化后的张量会显示多少种不同颜色？',
42: '## 对整个模型执行 K-means 量化\n\n与前面的剪枝实验类似，将量化函数封装为 `KMeansQuantizer` 类，对整个模型量化。该类需要记录码本，即 `centroids` 与 `labels`，以便在模型权重变化时重新应用或更新码本。',
44: '下面使用 K-means 将模型分别量化为 8 位、4 位和 2 位。**注意：此处计算理想模型大小时，忽略码本的存储开销。**',
46: r'''## 经过训练的 K-means 量化
低位宽量化可能导致明显的准确率下降，因此需要量化感知训练来恢复精度。

K-means 量化感知训练也会更新聚类中心，这一方法由论文[《深度压缩：结合剪枝、训练量化与霍夫曼编码压缩深度神经网络》](https://arxiv.org/pdf/1510.00149.pdf)提出。中心的梯度为：
> $\frac{\partial \mathcal{L} }{\partial C_k} = \sum_{j} \frac{\partial \mathcal{L} }{\partial W_{j}} \frac{\partial W_{j} }{\partial C_k} = \sum_{j} \frac{\partial \mathcal{L} }{\partial W_{j}} \mathbf{1}(I_{j}=k)$

其中，$\mathcal{L}$ 为损失，$C_k$ 为第 $k$ 个中心，$I_j$ 为权重 $W_j$ 的标签。$\mathbf 1()$ 是指示函数：$I_j=k$ 时为 1，否则为 0。

本实验为简化实现，直接使用最新权重中同簇元素的均值更新中心：
> $C_k = \frac{\sum_{j}W_{j}\mathbf{1}(I_{j}=k)}{\sum_{j}\mathbf{1}(I_{j}=k)}$''',
47: '### 第 3 题（10 分）\n\n补全下方码本更新函数。\n\n**提示：** 上式实际是计算同一簇中权重的 `mean`，作为新的中心值。',
49: '运行下方单元，微调 K-means 量化模型以恢复准确率。当相对 FP32 的准确率下降不超过 0.5 个百分点时，停止微调。',
51: '# 线性量化',
52: r'''本节实现并应用线性量化。它在范围截断和缩放后，将浮点数舍入到最近的量化整数。

[线性量化](https://arxiv.org/pdf/1712.05877.pdf)表示为 $r=S(q-Z)$。

其中，$r$ 为浮点实数，$q$ 为 $n$ 位整数，$Z$ 为 $n$ 位整数零点，$S$ 为浮点缩放系数。常数 $Z$ 和 $S$ 都是量化参数。''',
53: r'''## $n$ 位整数
$n$ 位有符号整数通常采用[补码](https://en.wikipedia.org/wiki/Two%27s_complement)表示，可编码的整数范围为 $[-2^{n-1},2^{n-1}-1]$。例如，8 位整数的范围为 [-128,127]。''',
55: r'''## 第 4 题（10 分）
补全下方线性量化函数。

**提示：**
- 根据 $r=S(q-Z)$，可得 $q=r/S+Z$。
- $r$ 与 $S$ 都是浮点数，需要先舍入到整数值，再加零点，即 $q=\mathrm{int}(\mathrm{round}(r/S))+Z$。
- 将 [`torch.FloatTensor`](https://pytorch.org/docs/stable/tensors.html) 转换为 [`torch.IntTensor`](https://pytorch.org/docs/stable/tensors.html) 时，可先使用 [`torch.round()`](https://pytorch.org/docs/stable/generated/torch.round.html#torch.round)、[`torch.Tensor.round()`](https://pytorch.org/docs/stable/generated/torch.Tensor.round.html#torch.Tensor.round) 或 [`torch.Tensor.round_()`](https://pytorch.org/docs/stable/generated/torch.Tensor.round_) 得到整数值，再使用 [`torch.Tensor.to(torch.int8)`](https://pytorch.org/docs/stable/generated/torch.Tensor.to.html#torch.Tensor.to) 将 dtype 从 `torch.float` 转为 `torch.int8`。''',
57: '将上面的函数用于一个示例张量，验证线性量化的实现。',
59: '## 第 5 题（15 分）\n\n接下来确定线性量化的尺度 $S$ 与零点 $Z$。回顾[线性量化](https://arxiv.org/pdf/1712.05877.pdf)的表示：$r=S(q-Z)$。',
60: r'''### 缩放系数
线性量化将浮点范围 [*fp_min*, *fp_max*] 映射到整数范围 [*quantized_min*, *quantized_max*]，即：
> $r_{\mathrm{max}} = S(q_{\mathrm{max}}-Z)$
>
> $r_{\mathrm{min}} = S(q_{\mathrm{min}}-Z)$

将两式相减，得到下面的缩放系数公式。''',
61: '#### 第 5.1 题（3 分）\n\n在下一个文本单元中保留正确答案，删除错误选项。',
63: r'''确定浮点张量 `fp_tensor` 的 $r_{\mathrm{min}}$ 与 $r_{\mathrm{max}}$ 有不同方法：
- 最常见的方法是直接采用张量的最小值与最大值。
- 另一种常用方法是最小化 Kullback-Leibler-J 散度，确定 *fp_max*。''',
64: r'''### 零点
确定 $S$ 后，可根据 $r_{\mathrm{min}}$ 与 $q_{\mathrm{min}}$ 的关系计算零点 $Z$。''',
65: '#### 第 5.2 题（4 分）\n\n在下一个文本单元中保留正确答案，删除错误选项。',
67: '### 第 5.3 题（8 分）\n\n补全下方函数，根据浮点张量 $r$ 计算尺度 $S$ 与零点 $Z$。',
69: '将第 4 题的 `linear_quantize()` 与第 5 题的 `get_quantization_scale_and_zero_point()` 封装为一个特征量化函数。',
71: '## 特殊情况：权重张量的线性量化\n\n首先观察权重数值的分布。',
73: r'''直方图显示，除本例的分类器外，权重分布大致关于 0 对称。因此权重量化通常令零点 $Z=0$。

由 $r=S(q-Z)$ 可得：
> $r_{\mathrm{max}} = S \cdot q_{\mathrm{max}}$

进而有：
> $S = r_{\mathrm{max}} / q_{\mathrm{max}}$

直接使用权重绝对值的最大值作为 $r_{\mathrm{max}}$。''',
75: '### 逐通道线性量化\n\n二维卷积权重是四维张量，形状为（输出通道数，输入通道数，卷积核高度，卷积核宽度）。大量实验表明，为不同输出通道采用不同的 $S$ 和 $Z$ 通常更好，因此应对每个输出通道的子张量独立确定量化参数。',
77: '### 观察权重线性量化的效果\n\n查看不同位宽下量化权重的分布与模型大小。',
79: '## 量化推理',
81: r'''### 第 6 题（5 分）
补全下方偏置的线性量化函数。

**提示：** 上面的推导得到：
> $Z_{\mathrm{bias}} = 0$
>
> $S_{\mathrm{bias}} = S_{\mathrm{input}} \cdot S_{\mathrm{weight}}$''',
83: '### 量化全连接层',
84: r'''对量化全连接层，先预计算 $Q_{\mathrm{bias}}$。回顾 $Q_{\mathrm{bias}}=q_{\mathrm{bias}}-\mathrm{Linear}[Z_{\mathrm{input}},q_{\mathrm{weight}}]$。''',
86: r'''#### 第 7 题（15 分）
补全下方量化全连接层的推理函数。

**提示：**
> $q_{\mathrm{output}} = (\mathrm{Linear}[q_{\mathrm{input}}, q_{\mathrm{weight}}] + Q_{\mathrm{bias}})\cdot (S_{\mathrm{input}} S_{\mathrm{weight}} / S_{\mathrm{output}}) + Z_{\mathrm{output}}$''',
88: '验证量化全连接层的实现。',
90: '### 量化卷积',
91: r'''对量化卷积层，先预计算 $Q_{\mathrm{bias}}$。回顾 $Q_{\mathrm{bias}}=q_{\mathrm{bias}}-\mathrm{CONV}[Z_{\mathrm{input}},q_{\mathrm{weight}}]$。''',
93: r'''#### 第 8 题（10 分）
补全下方量化卷积函数。

**提示：**
> $q_{\mathrm{output}} = (\mathrm{CONV}[q_{\mathrm{input}}, q_{\mathrm{weight}}] + Q_{\mathrm{bias}}) \cdot (S_{\mathrm{input}}S_{\mathrm{weight}} / S_{\mathrm{output}}) + Z_{\mathrm{output}}$''',
95: '## 第 9 题（10 分）\n\n最后将各部分结合，对模型执行训练后 `int8` 量化，逐层把卷积和全连接替换为对应的量化版本。',
96: '1. 首先将 BatchNorm 层融合进它前面的卷积层。这是量化前的常用步骤，可以减少推理时额外的乘法。还需验证融合模型 `model_fused` 与原模型具有相同准确率，因为 BN 融合是保持网络功能不变的等价变换。',
98: '2. 使用一些样本运行模型，获取各特征图的范围，并据此计算对应的缩放系数与零点。',
100: '''3. 最后按照以下映射转换模型：
```python
nn.Conv2d: QuantizedConv2d,
nn.Linear: QuantizedLinear,
# 下列两项是包装器：课程实现中的池化不直接支持 int8，
# 因此临时转为 FP32 计算，再转回 int8。
nn.MaxPool2d: QuantizedMaxPool2d,
nn.AvgPool2d: QuantizedAvgPool2d,
```''',
102: '量化完成。打印模型结构，并验证量化模型的准确率。',
103: '### 第 9.1 题（5 分）\n\n运行量化模型前，需要额外预处理，将范围 (0,1) 的原始输入映射为范围 (-128,127) 的 `int8`。补全下方代码。\n\n**提示：** 量化模型的准确率应与 FP32 模型大致相同。',
105: '## 第 9.2 题（5 分）\n\n为什么线性量化后的模型中没有独立的 ReLU 层？',
107: '# 第 10 题（5 分）\n\n比较基于 K-means 的量化与线性量化的优缺点，可从准确率、延迟、硬件支持等角度讨论。',
}

# 这一单元的长公式链原样保留，只翻译公式之间的全部说明。
LAB3_PROSE80 = {
'After quantization, the inference of convolution and fully-connected layers also change.': '量化后，卷积和全连接层的推理计算也随之变化。',
'Recall that $r = S(q-Z)$, and we have': '回顾 $r = S(q-Z)$，有：',
'Since $Z_{\\mathrm{weight}}=0$, $r_{\\mathrm{weight}} = S_{\\mathrm{weight}}q_{\\mathrm{weight}}$.': '由于 $Z_{\\mathrm{weight}}=0$，所以 $r_{\\mathrm{weight}} = S_{\\mathrm{weight}}q_{\\mathrm{weight}}$。',
'The floating point convolution can be written as,': '浮点卷积可写为：',
'To further simplify the computation, we could let': '为进一步简化计算，可令：',
'we have': '于是得到：',
'Since $Z_{\\mathrm{input}}$, $q_{\\mathrm{weight}}$, $q_{\\mathrm{bias}}$ are determined before inference, let': '由于 $Z_{\\mathrm{input}}$、$q_{\\mathrm{weight}}$ 与 $q_{\\mathrm{bias}}$ 在推理前已确定，可令：',
'Similarily, for fully-connected layer, we have': '类似地，全连接层有：',
'where': '其中：',
}
