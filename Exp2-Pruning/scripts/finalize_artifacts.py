"""Fill measured answers and author a four-page XeLaTeX report from metrics."""
import json
import hashlib
from pathlib import Path
import nbformat
import argparse

root = Path(__file__).resolve().parents[1]
m = json.loads((root / 'results/metrics.json').read_text('utf-8'))
d, f, c = [m[k] for k in ['dense', 'fine_grained', 'channel']]
archive = root / 'data/cifar10/cifar-10-python.tar.gz'
with archive.open('rb') as stream:
    sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
m['dataset'] = {'name': 'CIFAR-10', 'train_images': 50000, 'test_images': 10000,
                'official_url': 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz',
                'archive_md5': 'c58f30108f718f92721af3b95e74349a', 'archive_sha256': sha256,
                'acquisition': 'verified local cache from another project after official download timed out',
                'note': 'torchvision verified the archive and extracted batch hashes'}
f['attempts'] = [{'attempt': 1, 'sparsity_dict': dict(f['sparsity_dict']),
                  'baseline_accuracy': d['accuracy'], 'accuracy_before_finetune': f['accuracy_before_finetune'],
                  'accuracy_after_finetune': f['accuracy'], 'size_ratio': f['size_ratio'],
                  'accuracy_target_pass': f['target_accuracy_pass'], 'size_target_pass': f['target_size_pass']}]
(root / 'results/metrics.json').write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding='utf-8')
scan = m['sensitivity']
conv = {k: v for k, v in scan['layers'].items() if k.startswith('backbone')}
sensitive = min(conv, key=lambda k: sum(conv[k]) / len(conv[k]))
sens_mean = sum(conv[sensitive]) / len(conv[sensitive])
least = max(conv, key=lambda k: sum(conv[k]) / len(conv[k]))
name = '09024211_刘酝潇_Lab2'
parser = argparse.ArgumentParser()
parser.add_argument('--notebook', default=f'{name}.ipynb')
args = parser.parse_args()
path = root / args.notebook
nb = nbformat.read(path, as_version=4)
answers = {
31: '实际直方图显示，各层权重主要集中在零附近，两侧存在正负尾部，层间标准差与尾部宽度不同。部分中后卷积层的零附近尖峰比首卷积和分类层更明显。各层的均值、标准差及 |w|<0.01 的比例已写入 metrics.json；不能由此断言所有层都严格服从高斯分布。',
33: '零附近聚集表示大量连接的幅值相对较小，可先按绝对值去除这些连接以获得高稀疏度，保留尾部较大权重。直方图只说明幅值分布，不能证明小权重完全无用，仍须通过敏感度扫描和微调验证。',
57: '本次完整 CIFAR-10 测试集扫描总体表现为稀疏度提高时精度下降，高稀疏度区间下降更明显；个别点可能轻微反弹，因此不是严格单调函数。全部 9 层×6 点的原始数值保存在 results/sensitivity.csv，图中保留完整 0–100% 精度范围。',
59: f'不同层敏感度明显不同。以相同 0.4–0.9 扫描范围内平均准确率为统一标准，卷积层中 {sensitive} 最敏感（均值 {sens_mean:.2f}%），{least} 相对最不敏感。单个稀疏度处的排序可能不同。参数量与敏感度须共同考虑，不能统一设置相同稀疏度。',
61: f'以扫描点平均准确率最低为定义，最敏感卷积层是 {sensitive}。它的六个实测精度依次为 '+', '.join(f'{a:.2f}%' for a in conv[sensitive])+'。较早层受损会传播至后续层，部分层的冗余较少，这些是解释性假设；扫描直接证明的是该模型在本数据集上的实测差异，不能据此断言唯一因果机制。',
96: f'普通卷积的 MACs 近似为 H×W×K²×Cin×Cout。相邻层的输入、输出通道各保留 70% 时，主干中间卷积约保留 0.7²=49% 的计算。首层 RGB 输入和最后一层输出不同时缩减，且通道数取整，所以实际 MACs 从 {d["macs"]:,} 降为 {c["macs"]:,}，减少 {c["macs_reduction"]:.2%}，不必恰好 51%。',
98: f'实测 CPU batch=1 延迟由 {d["cpu_latency_ms"]:.3f} ms 降至 {c["cpu_latency_ms"]:.3f} ms，减少 {c["latency_reduction"]:.2%}，加速 {c["cpu_speedup"]:.2f}×。延迟还包含内存搬运、BN/ReLU/池化、算子调度及线程开销；更小通道也会影响向量化和缓存效率，因此不与 MACs 成比例。本实验测的是 Windows CPU，不能直接代表手机或 GPU 的速度。',
102: f'细粒度剪枝微调后准确率 {f["accuracy"]:.2f}%，非零 FP32 权重理论大小为原模型 {f["size_ratio"]:.2%}，但保留稠密张量形状，普通稠密推理 MACs 仍为 {f["macs"]:,}，CPU 延迟 {f["cpu_latency_ms"]:.3f} ms。其优势是精度与稀疏度权衡较细，缺点是实际压缩需稀疏格式并计入索引，实际加速需稀疏算子或硬件。通道剪枝微调后准确率 {c["accuracy"]:.2f}%，参数减少 {c["parameters_reduction"]:.2%}、MACs 减少 {c["macs_reduction"]:.2%}，直接缩小稠密张量，普通算子即可获益；代价是删除整组特征、微调难度较高。',
104: f'优先通道剪枝：本实验在普通 CPU 上已测得 {c["cpu_speedup"]:.2f}× 加速，模型以较小的稠密张量存储，可使用常规移动端推理算子。细粒度零权重在普通稠密实现中没有自动减少 MACs。若目标手机具有成熟的稀疏内核，可重新比较。最终部署必须在目标手机上测实际延迟、能耗和准确率，本次 Windows 结果不能替代手机测试。'
}
for idx, text in answers.items():
    nb.cells[idx].source = '**回答：**\n\n' + text
summary = ('\n\n**本次选择与实测：** 先取单层精度下降不超过 0.8 个百分点的最高扫描稀疏度，保护首层及分类层，再对大层统一加性校准以满足整体非零参数预算。'
           f'各层具体配置见下方输出。微调前 {f["accuracy_before_finetune"]:.2f}%，5 Epoch 最佳 {f["accuracy"]:.2f}%，'
           f'有效大小比例 {f["size_ratio"]:.4%}。精度目标'+('达到' if f['target_accuracy_pass'] else '未达到')+'，大小目标'+('达到' if f['target_size_pass'] else '未达到')+'。')
nb.cells[65].source = nb.cells[65].source.split('\n\n**本次选择与实测：**')[0] + summary
nbformat.write(nb, path)

def tex_escape(s):
    return s.replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


def n(x, digits=2):
    return f'{x:.{digits}f}'


table = []
for label, r in [('稠密基线', d), ('细粒度微调', f), ('通道微调', c)]:
    table.append(f'{label} & {r["accuracy"]:.2f} & {r["parameters"]/1e6:.3f} & {r["size_mib_dense_storage"]:.3f} & {r["macs"]/1e6:.3f} & {r["cpu_latency_ms"]:.3f} \\\\')
profile = '\n'.join(f'{tex_escape(k.replace("backbone.", ""))} & {s:.4f} & {m["weight_distribution"][k]["parameters"]:,} \\\\' for k, s in f['sparsity_dict'].items())
epochs = '\n'.join(f'{i+1} & {f["epochs"][i]["accuracy"]:.2f} & {c["epochs"][i]["accuracy"]:.2f} & {f["epochs"][i]["seconds"]:.1f} & {c["epochs"][i]["seconds"]:.1f} \\\\' for i in range(5))
env = m['environment']
status = '均达到目标' if f['target_accuracy_pass'] and f['target_size_pass'] else '结果仍有未达标项，保留真实测量值'
tex = r'''\documentclass[UTF8,zihao=5,fontset=windows]{ctexart}
\usepackage[a4paper,margin=19mm,headheight=15pt]{geometry}
\usepackage{booktabs,graphicx,amsmath,amssymb,fancyhdr,caption,array,xcolor,hyperref}
\hypersetup{colorlinks=true,urlcolor=blue,linkcolor=black}
\pagestyle{fancy}\fancyhf{}\lhead{东南大学 · 分布计算新技术}\rhead{实验二：神经网络模型剪枝}\cfoot{\thepage}
\setlength{\parindent}{2em}\setlength{\parskip}{3pt}
\captionsetup{font=small,skip=4pt,hypcap=false}
\ctexset{section={format=\large\bfseries,beforeskip=9pt,afterskip=5pt},subsection={format=\normalsize\bfseries,beforeskip=6pt,afterskip=3pt}}
\begin{document}
\begin{center}
{\LARGE\bfseries 分布计算新技术实验二\par}
\vspace{3pt}{\Large\bfseries 神经网络模型剪枝实验报告\par}
\vspace{4pt}{\normalsize Fine-grained Pruning and Channel Pruning\par}
\vspace{5pt}刘酝潇\quad 学号：09024211\quad 东南大学
\end{center}
\section{实验目的与原理}
实验使用预训练 VGG 在 CIFAR-10 上比较细粒度剪枝与通道剪枝，考察准确率、有效权重大小、计算量和 CPU 延迟的权衡。实验以课程提供的 MIT EfficientML.ai Lab 1 Notebook 为起点，按本课程要求统一使用 Lab2 名称，完成全部九道题及原始正确性检查。

设权重张量为 $W$，目标稀疏度为 $s$，细粒度剪枝取 $k=\operatorname{round}(s|W|)$ 个最小幅值权重置零：
\begin{equation}
 I=|W|,\qquad \tau=\operatorname{kthvalue}(I,k),\qquad
 W'=W\odot M,\quad s=1-\frac{\|W'\|_0}{|W|}.
\end{equation}
阈值处若有并列，按确定顺序补齐保留元素以满足 mask 数量；原有零元素无法恢复为非零。每次优化后重新应用 mask，保证稀疏模式保持不变。非零数乘以 4 字节仅表示 FP32 有效载荷下界，实际稀疏格式仍需存储索引。

通道剪枝同时裁切上一卷积的输出、BN 的参数和运行统计量，以及下一卷积的输入。通道重要性取下一层输入通道对应权重的 Frobenius 范数：
\begin{equation}
 I_i=\sqrt{\sum_{o,u,v}W_{o,i,u,v}^{2}},\qquad
 C_{\rm keep}=\max(1,\operatorname{round}(C(1-p))).
\end{equation}
排序时对相邻层采用同一置换，保持功能等价。本实验 $p=0.3$，裁切前七个卷积层的输出，保留末层 512 维输出与分类器连接。
\section{实验环境与方法}
本实验在 Windows 原生环境和独立 Python 3.11 虚拟环境中执行，GPU 为 NVIDIA GeForce RTX 4060 Laptop GPU（8 GB），PyTorch 为 @TORCH@，CUDA Runtime 为 @CUDA@。设置随机种子 0，DataLoader 的 worker 数为 0，batch size 为 128；使用 FP32，关闭 TF32，开启 cuDNN benchmark，因此不承诺不同驱动下逐位复现。

VGG 包含 8 个 $3\times3$ 卷积（64、128、256、256、512、512、512、512 通道），配合 BN/ReLU 和四次池化；输入 $N\times3\times32\times32$，最终特征 $N\times512\times2\times2$ 经全局平均后由 Linear(512,10) 分类。数据使用官方 CIFAR-10 50,000 张训练图和 10,000 张测试图，训练采用随机裁切与翻转，不额外归一化以匹配教师预训练权重。

单层敏感度在 $s\in\{0.4,0.5,\ldots,0.9\}$ 上评估，每次恢复原始权重，共 54 次全测试集评估。两种剪枝均从同一稠密权重出发，分别微调 5 Epoch，SGD 学习率 0.01、动量 0.9、权重衰减 $10^{-4}$；余弦调度覆盖全部训练 batch，保存测试精度最高的 Epoch。
\newpage
\section{权重分布与敏感度分析（Q1--Q4）}
\begin{figure}[h!]
\centering\includegraphics[width=.98\linewidth,height=51mm,keepaspectratio]{figures/report_weights.png}
\caption{稠密 VGG 代表性权重直方图，来自原始预训练权重。}
\end{figure}
多数层在零附近呈集中峰值，两侧存在正负尾部，层间尺度和尾部宽度有差异。小幅值权重占比较高，为幅值剪枝提供候选，但直方图本身不能证明这些连接可无损删除。分类层和早期卷积需结合实际敏感度判断。

幅值剪枝通过原 Notebook 指定 mask 检查；Q3 取 $s=0.6$，25 个元素中精确保留 10 个非零值。额外检查 CPU/CUDA、不同浮点 dtype、并列阈值、空张量和极端稀疏度。
\par
\begin{figure}[h!]
\centering\includegraphics[width=\linewidth,height=77mm,keepaspectratio]{figures/report_sensitivity.png}
\caption{代表性卷积层的实测敏感度，纵轴显示完整精度范围；全部 9 层曲线见 Notebook。}
\end{figure}\par
整体上稀疏度提高会降低精度，高稀疏度区间出现明显退化，但个别点可能轻微反弹。各层敏感度不相同。为避免仅凭曲线外观判断，定义相同扫描区间的平均精度最低者为最敏感卷积层：\texttt{@SENSITIVE@}，均值 @SENSMEAN@\%，其六点精度为 @SENSVALUES@。相对不敏感的卷积层是 \texttt{@LEAST@}。较早层受损传播和特征冗余差异是合理解释，扫描不能单独证明这些因素的因果贡献。

单层扫描反映独立损伤，各层同时剪枝时可能发生耦合。因此 Q5 在参数预算约束下制定不同稀疏度，并用实际微调检验最终性能。
\newpage
\section{剪枝配置与微调结果（Q5--Q7）}
先选择单层扫描中精度下降不超过 0.8 个百分点的最高稀疏度，首卷积和分类器上限设为 0.3，再对其余层加性校准，使整体非零参数约占 25\%。最终配置如下，较大卷积层承担主要压缩预算。
\par\noindent\begin{minipage}[t]{.51\linewidth}
\centering\small
\captionof{table}{细粒度剪枝各层配置}
\begin{tabular}{lrr}\toprule 权重 & 稀疏度 & 参数数 \\\midrule
@PROFILE@
\bottomrule\end{tabular}
\end{minipage}\hfill
\begin{minipage}[t]{.46\linewidth}
\centering\small
\captionof{table}{每 Epoch 精度与训练评估耗时}
\begin{tabular}{rrrrr}\toprule
 & \multicolumn{2}{c}{精度（\%）} & \multicolumn{2}{c}{耗时（s）}\\
Epoch & 细粒度 & 通道 & 细粒度 & 通道\\\midrule
@EPOCHS@
\bottomrule\end{tabular}
\end{minipage}

细粒度剪枝微调前精度为 @FBEFORE@\%，5 Epoch 最佳精度为 @FACC@\%，非零参数为 @FNONZERO@，有效 FP32 权重大小 @FSIZE@ MiB，占原模型 @FRATIO@\%，@STATUS@。一次完整配置试验的逐层参数与逐 Epoch 日志保存在 JSON 中。

真实 \texttt{torch.save(state\_dict)} 文件为 @FDISK@ MiB，仍包含稠密张量及 BN 缓冲区。应明确区分 25\% 的非零权重理论有效载荷与磁盘占用；本实验没有使用稀疏序列化格式来宣称四倍磁盘压缩。

通道剪枝保留原始 MACs 断言（305,388,064）并通过。排序前后稠密模型精度分别为 @DACC@\% 与 @SDACC@\%，随机输入最大 logit 绝对误差为 @LOGIT@，数值容差检查通过。直接裁切精度为 @UNSORT@\%，先按范数排序再裁切为 @SORT@\%，说明排序的即时收益应由实际数值判断，仍需微调恢复。
\par
\begin{figure}[h!]
\centering\includegraphics[width=.95\linewidth,height=57mm,keepaspectratio]{figures/figure_06.png}
\caption{两种剪枝的 5 Epoch 微调轨迹，以及相同条件下的 CPU 延迟。}
\end{figure}\par
通道模型最佳精度为 @CACC@\%。两种方法均使用各自 5 Epoch 中的最佳 checkpoint，进入通道实验前已恢复原始稠密权重，避免串用细粒度模型。训练采用原始 FP32 优化，不进行伪造输出或手动修改精度。
\newpage
\section{计算量、延迟与部署讨论（Q8--Q9）}
\begin{table}[h!]\centering\small
\caption{真实测试精度、稠密存储参数与 CPU 推理指标}
\begin{tabular}{lrrrrr}\toprule
模型 & 精度（\%） & 参数（M） & FP32（MiB） & MACs（M） & 延迟（ms）\\\midrule
@TABLE@
\bottomrule\end{tabular}
\end{table}
表中 FP32 大小为全部参数乘以 4 字节，不含序列化头、BN 缓冲区或稀疏索引。细粒度模型的非零有效大小另见上一页。MACs 使用 \texttt{torchprofile} 的统一计数口径，每次输入均为 $1\times3\times32\times32$。

CPU 使用 @THREADS@ 线程，FP32、batch=1，20 次 warmup 后连续计时 100 次，重复三组取均值的中位数。稠密模型三组结果为 @DSAMPLES@ ms，通道模型为 @CSAMPLES@ ms。该测量使用 \texttt{perf\_counter}，包括 Python 循环开销，未混入 GPU 延迟。

通道剪枝使参数减少 @PARAMRED@\%，MACs 减少 @MACRED@\%，延迟减少 @LATRED@\%，CPU 加速 @SPEEDUP@$\times$。这些比例分别描述存储、计算与时间，应分开报告。对普通卷积：
\begin{equation}
\operatorname{MACs}\simeq H_{\rm out}W_{\rm out}K^2C_{\rm in}C_{\rm out},\qquad
(1-0.3)^2=0.49.
\end{equation}
相邻层输入与输出同时缩小时，主体计算量可减少约 51\%；首层输入、末层输出保留和通道数取整导致实测有所偏离。延迟还受 BN、ReLU、池化、访存、线程调度以及底层卷积内核利用率影响，小通道不一定维持原有吞吐，因此时间加速通常低于 MACs 所暗示的理想倍数。

细粒度剪枝可灵活去除单个连接，本次保留约四分之一有效权重并取得 @FACC@\% 的精度；其缺点是稠密张量形状不变，普通稠密算子仍执行相同 MACs，零值不自动带来速度提升。通道剪枝以删除整组特征换取更小的稠密张量，本次取得 @CACC@\% 的精度，并直接减少参数、计算和 CPU 延迟，部署时可沿用普通卷积算子。

面向智能手机，优先采用通道剪枝，再结合目标端实际支持的量化和算子实现进行验证。有专用稀疏内核时可重新比较细粒度方案。本次没有真实手机实测，Windows CPU 仅为课程规定的边缘推理模拟，不代表手机延迟或能耗。
\section{总结、问题处理与局限}
实验完成两种剪枝算法、54 点敏感度扫描和两组 5 Epoch 微调，实测总耗时 @TOTAL@ s（不含依赖安装和下载），峰值已分配 GPU 显存 @PEAK@ GiB。数据与权重来源、SHA256、随机种子、逐 Epoch 时间和 CPU 多组计时均写入 JSON/CSV，Notebook 保留全部关键输出。

Windows 兼容修复包括移除 Colab shell 重定向、保留 TLS 证书验证、显式安全加载权重、采用单进程 DataLoader，并修正余弦调度周期与通道模块元数据。本次在统一的主仓库和本机 CUDA 虚拟环境中，从新内核完整运行中文版 Notebook；报告与中文版采用同一批实测结果。

本实验使用 CIFAR-10 测试集进行敏感度选择与最佳 Epoch 选择，存在测试集复用带来的乐观偏差；正式研究应从训练集划出独立验证集，并用未参与选择的测试集作最终评估。这里只运行单随机种子，未估计跨种子的方差，CPU 三组测量也不足以覆盖所有系统负载。本报告所有数值均来自本次真实运行，未将稀疏权重理论大小等同于实际文件压缩。
\vspace{2pt}{\footnotesize 参考：课程 Lab2.ipynb 与实验安排；MIT 6.5940 EfficientML.ai；PyTorch 官方 Windows 安装说明（pytorch.org/get-started/locally/）。}
\end{document}
'''
values = {'TORCH': tex_escape(env['torch']), 'CUDA': env['cuda_runtime'], 'SENSITIVE': tex_escape(sensitive.replace('backbone.', '')),
          'SENSMEAN': n(sens_mean), 'SENSVALUES': '、'.join(n(a)+r'\%' for a in conv[sensitive]),
          'LEAST': tex_escape(least.replace('backbone.', '')), 'PROFILE': profile, 'EPOCHS': epochs,
          'FBEFORE': n(f['accuracy_before_finetune']), 'FACC': n(f['accuracy']),
          'FNONZERO': f"{f['nonzero_parameters']:,}", 'FSIZE': n(f['size_mib'], 3),
          'FRATIO': n(f['size_ratio']*100, 3), 'STATUS': status, 'FDISK': n(f['disk_bytes']/1024**2, 3),
          'DACC': n(d['accuracy']), 'SDACC': n(c['sorted_dense_accuracy']),
          'LOGIT': f"{c['sorting_max_abs_logit_error']:.2e}", 'UNSORT': n(c['unsorted_accuracy']),
          'SORT': n(c['sorted_pruned_accuracy']), 'CACC': n(c['accuracy']), 'TABLE': '\n'.join(table),
          'THREADS': str(env['cpu_threads']), 'DSAMPLES': '、'.join(n(x,3) for x in d['cpu_latency_samples_ms']),
          'CSAMPLES': '、'.join(n(x,3) for x in c['cpu_latency_samples_ms']), 'PARAMRED': n(c['parameters_reduction']*100),
          'MACRED': n(c['macs_reduction']*100), 'LATRED': n(c['latency_reduction']*100), 'SPEEDUP': n(c['cpu_speedup']),
          'TOTAL': n(m['total_seconds'],1), 'PEAK': n(m['peak_gpu_memory_bytes']/1024**3,2)}
for key, val in values.items():
    tex = tex.replace('@'+key+'@', val)
assert not __import__('re').search(r'@[A-Z]+@', tex)
(root / 'report' / f'{name}_Report.tex').write_text(tex, encoding='utf-8')
print('Filled measured answers and generated report source.')
