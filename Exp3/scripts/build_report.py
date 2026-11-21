"""Build figures and a fully attributed XeLaTeX report from measured JSON only."""
import csv
import json
import subprocess
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'report'
FIG = REPORT / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
m = json.loads((ROOT / 'results/metrics.json').read_text(encoding='utf-8'))
s = json.loads((ROOT / 'results/storage.json').read_text(encoding='utf-8'))
v = json.loads((ROOT / 'results/verification.json').read_text(encoding='utf-8'))
assert 'linear_int8' in m and v['all_passed']

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 160})
bits = [8, 4, 2]
before = [m['kmeans'][str(b)]['accuracy'] for b in bits]
after = [m['qat'][str(b)]['best_accuracy'] for b in bits]
base = m['fp32']['accuracy']
fig, ax = plt.subplots(figsize=(7.4, 3.5))
x = np.arange(3)
ax.bar(x - .17, before, .32, label='Before QAT', color='#9ab5ce')
ax.bar(x + .17, after, .32, label='After QAT (best)', color='#176b78')
ax.axhline(base, color='#bd653c', ls='--', label=f'FP32: {base:.2f}%')
for off, values in [(-.17, before), (.17, after)]:
    for xx, yy in zip(x + off, values):
        ax.text(xx, yy + 1.4, f'{yy:.2f}', ha='center', fontsize=9)
ax.set(xticks=x, xticklabels=['8 bit', '4 bit', '2 bit'], ylabel='CIFAR-10 test accuracy (%)', ylim=(0, 108))
ax.legend(loc='upper center', bbox_to_anchor=(.5, 1.16), ncol=3, frameon=False, fontsize=9)
ax.grid(axis='y', alpha=.15)
fig.tight_layout()
fig.savefig(FIG / 'accuracy.pdf')
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1))
for b, color in [(4, '#176b78'), (2, '#bd653c')]:
    h = m['qat'][str(b)]['history']
    axes[0].plot([a['epoch'] for a in h], [a['accuracy'] for a in h], 'o-', label=f'{b} bit', color=color)
axes[0].axhline(base - .5, ls='--', color='#87949e', label='FP32 - 0.5 pp')
axes[0].set(xlabel='QAT epoch', ylabel='Test accuracy (%)', xticks=range(1, 6))
axes[0].legend(frameon=False, fontsize=8)
names = ['FP32', 'K8', 'K4', 'K2', 'Linear8']
sizes = [m['fp32']['parameter_bytes']/2**20] + [s[str(b)]['packed_file_bytes']/2**20 for b in bits] + [m['linear_int8']['state_dict_bytes']/2**20]
axes[1].bar(names, sizes, color=['#87949e','#9ab5ce','#176b78','#bd653c','#49627a'])
for i, size in enumerate(sizes):
    axes[1].text(i, size+.7, f'{size:.2f}', ha='center', fontsize=8)
axes[1].set(ylabel='Storage (MiB)', ylim=(0, 41))
axes[1].tick_params(axis='x', labelsize=8)
for ax in axes:
    ax.grid(axis='y', alpha=.15)
fig.tight_layout()
fig.savefig(FIG / 'training_storage.pdf')
plt.close(fig)

rows = []
for b in bits:
    k, q = m['kmeans'][str(b)], m['qat'][str(b)]
    rows.append(f"{b}-bit K-means & {k['accuracy']:.2f} & {q['best_accuracy']:.2f} & {base-q['best_accuracy']:.2f} & {len(q['history'])} & {s[str(b)]['packed_file_bytes']/2**20:.3f} \\\\")
history = []
for epoch in range(1, 6):
    values = []
    for b in [4, 2]:
        matches = [a['accuracy'] for a in m['qat'][str(b)]['history'] if a['epoch'] == epoch]
        values.append(f'{matches[0]:.2f}' if matches else '--')
    history.append(f'{epoch} & ' + ' & '.join(values) + r' \\')

with (ROOT / 'results/comparison.csv').open('w', encoding='utf-8-sig', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['model', 'before_accuracy', 'best_accuracy', 'drop_pp', 'qat_epochs', 'storage_bytes'])
    writer.writerow(['FP32', base, base, 0, 0, m['fp32']['parameter_bytes']])
    for b in bits:
        q = m['qat'][str(b)]
        writer.writerow([f'K-means-{b}', q['initial_accuracy'], q['best_accuracy'], base-q['best_accuracy'],len(q['history']),s[str(b)]['packed_file_bytes']])
    writer.writerow(['Linear-INT8', m['linear_int8']['accuracy'],m['linear_int8']['accuracy'],base-m['linear_int8']['accuracy'],0,m['linear_int8']['state_dict_bytes']])

template = r'''\documentclass[UTF8,11pt,a4paper,fontset=windows]{ctexart}
\usepackage[margin=2.25cm,headheight=15pt]{geometry}
\usepackage{amsmath,amssymb,booktabs,tabularx,array,graphicx,xcolor,fancyhdr,lastpage}
\usepackage{tikz,tcolorbox,listings,enumitem,microtype,float}
\usetikzlibrary{arrows.meta,positioning}
\usepackage[unicode,colorlinks=true,linkcolor=ink,urlcolor=teal,citecolor=teal]{hyperref}
\definecolor{ink}{HTML}{18384E}
\definecolor{teal}{HTML}{176B78}
\definecolor{accent}{HTML}{BD653C}
\definecolor{pale}{HTML}{F2F6F8}
\setmainfont{TeX Gyre Pagella}
\setsansfont{TeX Gyre Heros}
\setmonofont{Consolas}
\setCJKmainfont{Microsoft YaHei}
\setCJKsansfont{Microsoft YaHei}
\ctexset{section={format=\Large\sffamily\bfseries\color{ink}},subsection={format=\large\sffamily\bfseries\color{teal}}}
\setlength{\parskip}{.35em}
\setlength{\emergencystretch}{2em}
\linespread{1.22}
\setlist{nosep,leftmargin=2em}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small\sffamily 分布式计算新技术 · 实验三}
\fancyhead[R]{\small\sffamily 刘酝潇 / 09024211}
\fancyfoot[C]{\small\thepage\ / \pageref{LastPage}}
\renewcommand{\headrulewidth}{.3pt}
\tcbset{colback=pale,colframe=teal,boxrule=.5pt,arc=1mm,left=3mm,right=3mm,top=2mm,bottom=2mm}
\lstset{language=Python,basicstyle=\ttfamily\fontsize{7.3}{9.1}\selectfont,
  keywordstyle=\color{teal}\bfseries,commentstyle=\color{gray},stringstyle=\color{accent},
  numbers=left,numberstyle=\tiny\color{gray},numbersep=6pt,breaklines=true,
  breakatwhitespace=false,columns=fullflexible,keepspaces=true,showstringspaces=false,
  frame=single,rulecolor=\color{black!12},backgroundcolor=\color{pale},tabsize=4,
  aboveskip=8pt,belowskip=8pt}
\hypersetup{pdftitle={分布式计算新技术实验三：神经网络量化},pdfauthor={刘酝潇 09024211}}
\begin{document}
\begin{titlepage}
\thispagestyle{empty}
\begin{tikzpicture}[remember picture,overlay]
\fill[ink] (current page.north west) rectangle ([xshift=10mm]current page.south west);
\fill[teal] ([yshift=-47mm]current page.north west) rectangle ([xshift=10mm,yshift=-97mm]current page.north west);
\end{tikzpicture}
\vspace*{17mm}
{\sffamily\color{teal}\large 东南大学\quad /\quad 分布式计算新技术（研讨）\par}
\vspace{23mm}
{\sffamily\bfseries\color{ink}\fontsize{32}{44}\selectfont 实验三\par 神经网络量化\par}
\vspace{8mm}
{\Large\color{teal}K-means · 量化感知训练 · INT8 线性量化\par}
\vspace{18mm}
\renewcommand{\arraystretch}{1.6}
\begin{tabular}{@{}ll}
\textcolor{gray}{姓名} & \textbf{刘酝潇} \\
\textcolor{gray}{学号} & 09024211 \\
\textcolor{gray}{实验对象} & VGG / CIFAR-10 \\
\textcolor{gray}{实验日期} & 2026 年 11 月 22 日 \\
\end{tabular}
\vfill
\begin{tcolorbox}
\textbf{实测摘要}\quad FP32：@BASE@\%；4-bit 码本微调：@K4@\%；
线性 INT8：@INT8@\%。全部结果来自本机完整 10,000 张测试图片，附完整运行代码、原始指标与可编辑报告源文件。
\end{tcolorbox}
\vspace{8mm}
{\small\color{gray}课程来源：MIT 6.5940 EfficientML.ai Lab 2: Quantization\par}
\end{titlepage}
\tableofcontents
\clearpage

\section{实验目标与环境}
本实验根据课程提供的 \texttt{Lab3.ipynb} 完成 Q1--Q10，研究权重共享量化、码本微调与仿射线性量化的精度和存储代价。实验使用 8 个卷积层、8 个 BatchNorm 层和 1 个全连接分类层的 VGG，参数量为 9,228,362。网络输入为 $3\times32\times32$ 的 CIFAR-10 图片，输出 10 类得分。

\begin{table}[htbp]\centering\small
\caption{实际运行环境与控制变量}
\begin{tabularx}{\linewidth}{@{}lX@{}}\toprule
项目 & 配置 \\\midrule
学生信息 & 刘酝潇，09024211 \\
硬件 & NVIDIA GeForce RTX 4060 Laptop GPU，8 GB 显存 \\
软件 & Windows；Python @PY@；PyTorch @TORCH@；CUDA runtime @CUDA@ \\
数据划分 & CIFAR-10 训练集 50,000 张；测试集 10,000 张 \\
输入与增强 & ToTensor 保持 $[0,1]$；训练使用随机裁剪和水平翻转 \\
运行控制 & seed=0；batch=128；DataLoader workers=0；CPU 4 线程；关闭 TF32 \\
QAT & SGD，lr=0.01，momentum=0.9；最多 5 epoch；余弦退火逐 batch 更新 \\
标定 & 训练集 1,024 张图片；按层合并最小值和最大值 \\\bottomrule
\end{tabularx}
\end{table}
预训练权重来自课程指定的 MIT Han Lab 地址，未重新训练基线；FP32 参数存储为 @FPBYTES@ 字节，即 @FPSIZE@ MiB。原始课程 Notebook 保留不变，完成版清空原始示例输出后在新内核中从头运行。预训练权重 SHA256 为：
\begin{quote}\small\ttfamily\seqsplitplaceholder\end{quote}

\section{量化原理与关键实现}
\subsection{K-means 权重共享与码本微调（Q1--Q3）}
将一层权重 $W$ 分配给 $K=2^b$ 个中心，存储标签 $I_j$ 与中心 $C_k$，推理权重通过查表恢复：
\begin{equation}
\min_{C,I}\sum_j(W_j-C_{I_j})^2,\qquad \widehat W_j=C_{I_j}.
\end{equation}
因此 Q2.1 的答案是最多 16 种颜色，Q2.2 为最多 $2^n$ 种；输入不同值较少或空簇存在时，实际值更少。Q1 使用 $2^b$ 与输入不同值数的较小者作为簇数。

小测试张量沿用 \texttt{fast-pytorch-kmeans}。大层权重是一维标量，先将中心排序，相邻中心的中点就是最近邻分界线。用 \texttt{bucketize} 分配全部权重，以 \texttt{scatter\_add} 与计数求中心，无需构造 $N\times K$ 距离矩阵。初始化使用确定性步长采样的分位数；之后每次分配和中心更新都使用全层权重，最多 80 次迭代，最大中心改变量低于 $10^{-6}$ 时停止。该实现遵循 Lloyd 的平方误差目标，但初始化和结果不要求与原随机库逐位一致。

QAT 中保持标签不变。每个 batch 执行梯度更新后，以同簇权重均值更新中心并立即投影回码本：
\begin{equation}
C_k\leftarrow\frac{\sum_jW_j\mathbf 1[I_j=k]}{\sum_j\mathbf 1[I_j=k]},\qquad W_j\leftarrow C_{I_j}.
\end{equation}
分母为零时保留原中心，避免 NaN。余弦调度的周期设为 $5\times\lvert\text{训练批次}\rvert$，匹配逐 batch 的调用频率。最佳准确率对应的模型状态和码本一起保存并恢复，防止报告最佳值却交付最后一轮权重。

\subsection{仿射线性量化与逐通道缩放（Q4--Q6）}
线性量化使用 $r=S(q-Z)$，有符号 $b$ 位整数范围为 $[-2^{b-1},2^{b-1}-1]$。Q4 的计算顺序为
\begin{equation}
q=\operatorname{clamp}\!\left(\operatorname{round}(r/S)+Z,q_{\min},q_{\max}\right).
\end{equation}
必须先截断再转为窄整数，避免超范围值在转为 int8 时回绕。偏置使用 int32，其极限在 float64 中截断，避免浮点表示的边界舍入产生溢出。

Q5.1 与 Q5.2 分别选择
\begin{equation}
S=\frac{r_{\max}-r_{\min}}{q_{\max}-q_{\min}},\qquad
Z=\operatorname{clamp}\!\left(\operatorname{round}(q_{\min}-r_{\min}/S),q_{\min},q_{\max}\right).
\end{equation}
Q5.3 实现上述公式，普通张量沿用课程的最小/最大值约定；常数张量将范围扩展至包含零，尺度至少为 $10^{-12}$，处理退化范围。权重按输出通道使用对称量化，$Z_{w,c}=0$，$S_{w,c}=\max|W_c|/q_{\max}$。权重下界设有微小正数，避免零通道的尺度为零。

Q6 的偏置取 $S_{b,c}=S_xS_{w,c}$，$Z_b=0$，并将 $b_c/(S_xS_{w,c})$ 四舍五入到 int32。它与整数乘加的累加域一致。

\subsection{量化全连接与卷积（Q7--Q8）}
将输入零点的修正提前合并进偏置：
\begin{align}
B'_c&=q_{b,c}-Z_x\sum_jq_{w,cj},\\
q_{y,c}&=\operatorname{sat}_b\!\left[\operatorname{round}\!\left((\operatorname{MAC}(q_x,q_w)+B'_c)
\frac{S_xS_{w,c}}{S_y}+Z_y\right)\right].
\end{align}
全连接的逐通道尺度广播成 $[1,C_{out}]$；卷积则为 $[1,C_{out},1,1]$。卷积边缘填充值必须为 $Z_x$，因为其对应实数零；直接填整数零会引入边缘误差。CPU 使用 int32 乘加检查代数；GPU 教学路径使用浮点卷积/线性运算模拟，卷积结果转回 int32，再进行浮点重缩放。本机 CPU 的 int32 卷积内核不支持空洞卷积，因此空洞场景仅验证 GPU 模拟路径。

\begin{tcolorbox}
\textbf{执行语义}\quad 本实现体现量化张量、零点补偿和整数累加的公式，但 GPU 乘加及重缩放依然包含浮点计算，池化也沿用课程的浮点包装。它不是端到端纯整数部署内核，不能将本报告的压缩率当作实测延迟加速比。
\end{tcolorbox}

\subsection{BN 融合、标定与激活融合（Q9）}
在 eval 模式下，将 BN 融入前一卷积。记 $a_c=\gamma_c/\sqrt{\sigma_c^2+\epsilon}$，由于原卷积无偏置，有
\begin{equation}
W'_c=a_cW_c,\qquad b'_c=\beta_c-a_c\mu_c.
\end{equation}
融合前后准确率分别为 @BASE@\% 与 @FUSED@\%，数值单测另验证输出一致性。随后使用训练图片记录各层范围，卷积的输出范围取自其后的 ReLU。第一层固定按图像的 $[0,1]$ 输入范围标定，因此 Q9.1 的预处理为
\begin{equation}
q_x=\operatorname{int8}\!\left(\operatorname{clamp}(\operatorname{round}(255x-128),-128,127)\right).
\end{equation}
Q9.2：ReLU 后的最小实数为 0，对应 $Z_y=q_{\min}$。负数在重量化后低于下界，被截断到实数零，故饱和操作同时完成 ReLU。此性质依赖非负输出范围；最终分类层无 ReLU，仍按有正有负的范围量化。

\section{实验流程与结果}
\subsection{完整执行流程}
\begin{center}
\begin{tikzpicture}[node distance=5mm,box/.style={draw=teal,fill=pale,rounded corners=1mm,minimum height=9mm,align=center,font=\small},>={Stealth}]
\node[box] (a) {预训练 FP32\\全测试集基线};
\node[box,right=of a] (b) {8/4/2-bit K-means\\测试与码本微调};
\node[box,right=of b] (c) {BN 融合与训练集标定\\INT8 线性量化};
\node[box,below=of c] (d) {全测试集评估\\独立数值与打包验证};
\draw[->] (a)--(b);\draw[->] (b)--(c);\draw[->] (c)--(d);
\end{tikzpicture}
\end{center}
所有准确率均使用全部 10,000 张测试图片。8-bit 已满足距 FP32 不超过 0.5 个百分点的课程阈值，无需微调；4-bit 在一轮后满足阈值；2-bit 完成最多五轮后保留最佳状态。没有使用测试图片进行线性范围标定。

\begin{table}[htbp]\centering\small
\caption{完整测试集的量化结果；下降单位为百分点，大小为实际序列化文件}
\begin{tabular}{@{}lrrrrr@{}}\toprule
方法 & 初始准确率 & 最佳准确率 & 相对 FP32 下降 & QAT 轮数 & 文件/MiB \\\midrule
@RESULTROWS@
线性 INT8 & @INT8@ & @INT8@ & @INTDROP@ & 0 & @INTSIZE@ \\\bottomrule
\end{tabular}
\end{table}
\begin{figure}[htbp]\centering
\includegraphics[width=.96\linewidth]{figures/accuracy.pdf}
\caption{K-means 在微调前后的精度变化。8-bit 不需要训练，2-bit 的初始误差不能通过简单更换存储类型消除。}
\end{figure}

\subsection{低位宽微调与压缩收益}
\begin{table}[htbp]\centering\small
\caption{QAT 每轮准确率（\%）；4-bit 达到阈值后提前停止}
\begin{tabular}{@{}crr@{}}\toprule
Epoch & 4-bit & 2-bit \\\midrule
@HISTORY@
\bottomrule\end{tabular}
\end{table}
4-bit 最佳准确率为 @K4@\%，相对 FP32 下降 @K4DROP@ 个百分点；其真实打包文件为 @K4SIZE@ MiB。2-bit 最佳准确率为 @K2@\%，下降 @K2DROP@ 个百分点，未达到 0.5 个百分点的目标，不能描述为无损压缩。最优结果应结合位宽、误差容忍度与具体部署方式选择。

\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{figures/training_storage.pdf}
\caption{左：QAT 逐轮结果。右：存储比较；FP32 为纯参数有效字节，K8/K4/K2 为真实打包文件，Linear8 为 state\_dict 文件，统计口径在正文区分。}
\end{figure}

\subsection{理论大小、运行内存与真实打包大小}
课程的理想化公式为 $Nb/8$ 字节，忽略码本，并假定全部参数均为 $b$ 位。本实现只对多维权重量化，BN 参数和偏置等仍为浮点。因此更完整的有效载荷为
\begin{equation}
B_{\rm payload}=\sum_l\left(\left\lceil\frac{N_lb}{8}\right\rceil+4K_l\right)+B_{\rm remaining}.
\end{equation}
实际文件还包含形状、键名和容器对齐等开销。验证脚本将 2/4/8-bit 标签真正打包为字节，连同 FP32 中心及其他状态保存，再重新加载并检查每个重构张量与微调 checkpoint 逐元素相等。

\begin{table}[htbp]\centering\small
\caption{K-means 大小口径的区别（MiB）}
\begin{tabular}{@{}crrr@{}}\toprule
位宽 & 课程理想值 & 真正打包文件 & 训练 checkpoint \\\midrule
@STORAGEROWS@
\bottomrule\end{tabular}
\end{table}
训练 checkpoint 同时保存 FP32 解码权重、int64 标签和中心，反而比基线更大。K-means 的推理卷积仍使用解码后的浮点权重，打包文件缩小不意味着运行内存或 MAC 数按位宽同比下降。线性 INT8 的缓冲张量有效载荷为 @INTBUFFER@ MiB，实际 state\_dict 为 @INTSIZE@ MiB；比例接近 4 倍存储压缩，但尚未测量原生 INT8 后端的延迟与能耗。

\section{方法比较、验证与局限}
\subsection{K-means 与线性量化的比较（Q10）}
\begin{table}[htbp]\centering\small
\begin{tabularx}{\linewidth}{@{}lXX@{}}\toprule
维度 & K-means 码本量化 & 线性仿射量化 \\\midrule
表示能力 & 非均匀实数中心适配权重分布；低位宽仍可能明显掉点 & 均匀整数网格；逐通道尺度缓解分布差异 \\
训练与标定 & 聚类后可固定标签微调中心；训练和标签有额外开销 & PTQ 不更新权重，依赖代表性标定样本和饱和范围 \\
存储 & 需要位打包索引、中心与未量化状态 & INT8 权重、INT32 偏置和逐通道尺度 \\
硬件映射 & 任意中心不能直接使用通用整数 MAC，需解码或专用内核 & 易映射常见量化算子，但仍需适配实际硬件后端 \\
本实验推理 & FP32 权重重构后执行卷积 & GPU 浮点模拟量化算术；CPU 检查整数累加公式 \\\bottomrule
\end{tabularx}
\end{table}
本次 4-bit 码本在较小精度损失下获得更小文件；线性 INT8 达到 @INT8@\%，且表示形式更接近通用整数部署。没有在相同原生整数后端进行延迟基准，所以本报告不对二者的硬件速度排序。\cite{han,jacob}

\subsection{独立验证}
验证脚本共通过 @CHECKS@ 组检查：窄整数饱和、int32 偏置边界、常数/单侧范围、空簇中心、大张量码本解码、全连接偏置补偿、CPU/GPU 一致性、零点填充、分组及空洞卷积、BN 等价、原题三个数值夹具，以及三种位宽的打包保存/重载逐张量一致性。完成版还保存从干净内核顺序执行的输出和逐单元耗时。原题全连接测试中将偏置与自身比较的断言被改为与给定参考答案比较，使检查真正有效。

\subsection{实验局限与改进方向}
\begin{enumerate}
\item 沿用课程，以测试集决定 QAT 的最佳 epoch 和提前停止，存在选择偏差。更严格的实验应从训练集划出独立验证集，再对测试集仅评估一次。
\item 仅使用一个随机种子和一个预训练 checkpoint，没有给出多次运行方差；GPU 原子归约及硬件差异可能使末位数值变化。
\item 标定采用训练集 1,024 张、最小/最大范围；离群值可能拉大量化步长。可进一步比较百分位和误差最小化标定。
\item GPU 只是教学模拟；若评估真实速度，应转换至目标设备支持的原生 INT8 算子，并统一 batch、线程数、预热、同步与计时条件。
\item 实验只研究给定 CIFAR-10/VGG，不能把此处压缩和精度结论直接推广到其他网络、数据集或通信场景。
\end{enumerate}

\section{复现与提交材料}
在仓库根目录执行下列命令。首次运行安装 CUDA 依赖，随后从头执行、验证，再构建报告：
\begin{lstlisting}[language={},basicstyle=\ttfamily\footnotesize]
Exp2-Pruning/.venv/Scripts/python.exe -m pip install -r Exp3/requirements.txt
Exp2-Pruning/.venv/Scripts/python.exe -m ipykernel install --user --name distributed-labs
Exp2-Pruning/.venv/Scripts/python.exe Exp3/scripts/execute_notebook.py
Exp2-Pruning/.venv/Scripts/python.exe Exp3/scripts/verify_experiment.py
Exp2-Pruning/.venv/Scripts/python.exe Exp3/scripts/build_report.py
\end{lstlisting}
若没有现成环境，先用 Python 3.11 创建 \texttt{Exp2-Pruning/.venv}。数据默认复用实验二缓存，也可设置 \texttt{CIFAR10\_ROOT}。实验目录中的 \texttt{lab3.py} 与 Notebook 代码等价；运行它时当前目录应为 \texttt{Exp3}。完整训练需要 CUDA。

提交 ZIP 包含完成版 Notebook（含 Q1--Q10 与真实输出）、完整 Python 实验代码、全部辅助脚本、原始课程题目、依赖清单、JSON/CSV 证据、PDF、LaTeX 与图表。为控制体积，不打包数据集、虚拟环境或可重建的大权重。本报告附录直接收录全部 Notebook 实验代码；辅助脚本均在 ZIP 的 \texttt{scripts/} 中。

\begin{thebibliography}{9}
\bibitem{course} MIT Han Lab. EfficientML.ai Lab 2: Quantization. 课程原始文件 \texttt{Lab3.ipynb}，由本课程作为实验三提供。
\bibitem{han} Han S., Mao H., Dally W. J. Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding. ICLR 2016. \url{https://arxiv.org/abs/1510.00149}.
\bibitem{jacob} Jacob B., et al. Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. CVPR 2018. \url{https://arxiv.org/abs/1712.05877}.
\end{thebibliography}

\clearpage\appendix
\section{完整实验代码}
下列代码与完成版 Notebook 的全部代码单元按顺序一致，包含网络、训练、量化、数值测试、标定及模型转换；可直接运行的 UTF-8 文件 \texttt{lab3.py} 同时附于提交包。代码中的 cell 编号对应原课程 Notebook，便于逐题核查。
\lstinputlisting{../lab3.py}
\end{document}
'''
storage_rows = []
for b in bits:
    storage_rows.append(f"{b} & {m['kmeans'][str(b)]['ideal_all_parameters_bytes']/2**20:.3f} & {s[str(b)]['packed_file_bytes']/2**20:.3f} & {s[str(b)]['training_checkpoint_bytes']/2**20:.3f} \\\\")
replacements = {'BASE': f'{base:.2f}', 'K4': f'{after[1]:.2f}', 'K2': f'{after[2]:.2f}',
    'INT8': f"{m['linear_int8']['accuracy']:.2f}", 'FUSED': f"{m['fused_accuracy']:.2f}",
    'PY': m['environment']['python'], 'TORCH': m['environment']['torch'], 'CUDA': m['environment']['cuda'],
    'FPBYTES': f"{m['fp32']['parameter_bytes']:,}", 'FPSIZE': f"{m['fp32']['parameter_bytes']/2**20:.3f}",
    'RESULTROWS': '\n'.join(rows), 'HISTORY': '\n'.join(history), 'STORAGEROWS': '\n'.join(storage_rows),
    'INTDROP': f"{base-m['linear_int8']['accuracy']:.2f}", 'K4DROP': f'{base-after[1]:.2f}', 'K2DROP': f'{base-after[2]:.2f}',
    'K4SIZE': f"{s['4']['packed_file_bytes']/2**20:.3f}",
    'INTSIZE': f"{m['linear_int8']['state_dict_bytes']/2**20:.3f}",
    'INTBUFFER': f"{m['linear_int8']['buffer_bytes']/2**20:.3f}", 'CHECKS': str(v['passed'])}
for key, value in replacements.items():
    template = template.replace('@'+key+'@', value)
template = template.replace('[htbp]', '[H]')
sha = m['checkpoint_sha256']
template = template.replace(r'\seqsplitplaceholder', sha[:32] + r'\linebreak{}' + sha[32:])
tex = REPORT / '09024211_刘酝潇_实验三报告.tex'
tex.write_text(template, encoding='utf-8')
for _ in range(2):
    p = subprocess.run(['xelatex', '-interaction=nonstopmode', '-halt-on-error', tex.name], cwd=REPORT,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if p.returncode:
        print(p.stdout.decode('utf-8', errors='replace')[-6000:])
        raise SystemExit(p.returncode)
submission = ROOT / 'submission'
submission.mkdir(exist_ok=True)
pdf = submission / tex.with_suffix('.pdf').name
tex.with_suffix('.pdf').replace(pdf)
print('Built', pdf)
