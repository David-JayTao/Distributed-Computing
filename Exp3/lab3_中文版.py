# -*- coding: utf-8 -*-
# %% 原课程单元 7
# 依赖已在 Notebook 外通过 requirements.txt 安装。
import os, sys, json, time, hashlib, platform
from pathlib import Path
ROOT = Path.cwd()
assert (ROOT / 'Lab3.ipynb').exists(), 'Run from the Exp3 directory'
for folder in ['results', 'checkpoints', 'report/figures']:
    (ROOT / folder).mkdir(parents=True, exist_ok=True)
metrics = {'student': {'name': '刘酝潇', 'id': '09024211'}, 'kmeans': {}, 'qat': {}}
def save_metrics():
    (ROOT / 'results/metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')


# %% 原课程单元 8
import copy
import math
import random
from collections import OrderedDict, defaultdict

from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
from tqdm.auto import tqdm as _tqdm
def tqdm(*args, **kwargs):
    kwargs["disable"] = True
    return _tqdm(*args, **kwargs)

import torch
from torch import nn
from torch.optim import *
from torch.optim.lr_scheduler import *
from torch.utils.data import DataLoader
from torchprofile import profile_macs
from torchvision.datasets import *
from torchvision.transforms import *

from torchprofile import profile_macs

assert torch.cuda.is_available(),\
"The current runtime does not have CUDA support."\
"Please go to menu bar (Runtime - Change runtime type) and select GPU"

# 中文显示配置开始
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
# 中文显示配置结束


# %% 原课程单元 9
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(4)
metrics['environment'] = {'python': platform.python_version(), 'torch': torch.__version__,
    'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0), 'seed': 0,
    'batch_size': 128, 'threads': 4, 'test_samples': 10000, 'train_samples': 50000}
save_metrics()


# %% 原课程单元 10
def download_url(url, model_dir='checkpoints', overwrite=False):
    from urllib.request import urlretrieve
    path = ROOT / model_dir / url.rsplit('/', 1)[-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or overwrite:
        urlretrieve(url, path)  # 保持正常的 TLS 证书验证。
    return str(path)


# %% 原课程单元 11
class VGG(nn.Module):
  ARCH = [64, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M']

  def __init__(self) -> None:
    super().__init__()

    layers = []
    counts = defaultdict(int)

    def add(name: str, layer: nn.Module) -> None:
      layers.append((f"{name}{counts[name]}", layer))
      counts[name] += 1

    in_channels = 3
    for x in self.ARCH:
      if x != 'M':
        # 卷积、批归一化、ReLU 激活
        add("conv", nn.Conv2d(in_channels, x, 3, padding=1, bias=False))
        add("bn", nn.BatchNorm2d(x))
        add("relu", nn.ReLU(True))
        in_channels = x
      else:
        # 最大池化
        add("pool", nn.MaxPool2d(2))
    add("avgpool", nn.AvgPool2d(2))
    self.backbone = nn.Sequential(OrderedDict(layers))
    self.classifier = nn.Linear(512, 10)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # 主干网络： [N, 3, 32, 32] => [N, 512, 2, 2]
    x = self.backbone(x)

    # 平均池化： [N, 512, 2, 2] => [N, 512]
    # x = x.mean([2, 3])
    x = x.view(x.shape[0], -1)

    # 分类器： [N, 512] => [N, 10]
    x = self.classifier(x)
    return x

# %% 原课程单元 12
def train(
  model: nn.Module,
  dataloader: DataLoader,
  criterion: nn.Module,
  optimizer: Optimizer,
  scheduler: LambdaLR,
  callbacks = None
) -> None:
  model.train()

  for inputs, targets in tqdm(dataloader, desc='train', leave=False):
    # 将数据从 CPU 移至 GPU
    inputs = inputs.cuda()
    targets = targets.cuda()

    # 清空上一轮迭代的梯度
    optimizer.zero_grad()

    # 前向计算
    outputs = model(inputs)
    loss = criterion(outputs, targets)

    # 反向传播
    loss.backward()

    # 更新优化器与学习率调度器
    optimizer.step()
    scheduler.step()

    if callbacks is not None:
        for callback in callbacks:
            callback()

# %% 原课程单元 13
@torch.inference_mode()
def evaluate(
  model: nn.Module,
  dataloader: DataLoader,
  extra_preprocess = None
) -> float:
  model.eval()

  num_samples = 0
  num_correct = 0

  for inputs, targets in tqdm(dataloader, desc="eval", leave=False):
    # 将数据从 CPU 移至 GPU
    inputs = inputs.cuda()
    if extra_preprocess is not None:
        for preprocess in extra_preprocess:
            inputs = preprocess(inputs)

    targets = targets.cuda()

    # 推理
    outputs = model(inputs)

    # 将分类得分转换为类别编号
    outputs = outputs.argmax(dim=1)

    # 更新统计指标
    num_samples += targets.size(0)
    num_correct += (outputs == targets).sum()

  return (num_correct / num_samples * 100).item()

# %% 原课程单元 15
def get_model_flops(model, inputs):
    num_macs = profile_macs(model, inputs)
    return num_macs

# %% 原课程单元 16
def get_model_size(model: nn.Module, data_width=32):
    '计算模型大小，单位为位。data_width 为每个元素的位数；若支持 count_nonzero_only，则为 True 时只统计非零权重。'
    num_elements = 0
    for param in model.parameters():
        num_elements += param.numel()
    return num_elements * data_width

Byte = 8
KiB = 1024 * Byte
MiB = 1024 * KiB
GiB = 1024 * MiB

# %% 原课程单元 18
def test_k_means_quantize(
    test_tensor=torch.tensor([
        [-0.3747,  0.0874,  0.3200, -0.4868,  0.4404],
        [-0.0402,  0.2322, -0.2024, -0.4986,  0.1814],
        [ 0.3102, -0.3942, -0.2030,  0.0883, -0.4741],
        [-0.1592, -0.0777, -0.3946, -0.2128,  0.2675],
        [ 0.0611, -0.1933, -0.4350,  0.2928, -0.1087]]),
    bitwidth=2):
    def plot_matrix(tensor, ax, title, cmap=ListedColormap(['white'])):
        ax.imshow(tensor.cpu().numpy(), vmin=-0.5, vmax=0.5, cmap=cmap)
        ax.set_title(title)
        ax.set_yticklabels([])
        ax.set_xticklabels([])
        for i in range(tensor.shape[1]):
            for j in range(tensor.shape[0]):
                text = ax.text(j, i, f'{tensor[i, j].item():.2f}',
                                ha="center", va="center", color="k")

    fig, axes = plt.subplots(1,2, figsize=(8, 12))
    ax_left, ax_right = axes.ravel()

    print(test_tensor)
    plot_matrix(test_tensor, ax_left, '原始张量')

    num_unique_values_before_quantization = test_tensor.unique().numel()
    k_means_quantize(test_tensor, bitwidth=bitwidth)
    num_unique_values_after_quantization = test_tensor.unique().numel()
    print('* 检查 K-means 量化 k_means_quantize()')
    print(f'    目标位宽： {bitwidth} 位')
    print(f'        K-means 量化前的不同数值数量： {num_unique_values_before_quantization}')
    print(f'        K-means 量化后的不同数值数量： {num_unique_values_after_quantization}')
    assert num_unique_values_after_quantization == min((1 << bitwidth), num_unique_values_before_quantization)
    print('* 检查通过。')

    plot_matrix(test_tensor, ax_right, f'{bitwidth}-bit K-means 量化张量', cmap='tab20c')
    fig.tight_layout()
    plt.show()

# %% 原课程单元 19
def test_linear_quantize(
    test_tensor=torch.tensor([
        [ 0.0523,  0.6364, -0.0968, -0.0020,  0.1940],
        [ 0.7500,  0.5507,  0.6188, -0.1734,  0.4677],
        [-0.0669,  0.3836,  0.4297,  0.6267, -0.0695],
        [ 0.1536, -0.0038,  0.6075,  0.6817,  0.0601],
        [ 0.6446, -0.2500,  0.5376, -0.2226,  0.2333]]),
    quantized_test_tensor=torch.tensor([
        [-1,  1, -1, -1,  0],
        [ 1,  1,  1, -2,  0],
        [-1,  0,  0,  1, -1],
        [-1, -1,  1,  1, -1],
        [ 1, -2,  1, -2,  0]], dtype=torch.int8),
    real_min=-0.25, real_max=0.75, bitwidth=2, scale=1/3, zero_point=-1):
    def plot_matrix(tensor, ax, title, vmin=0, vmax=1, cmap=ListedColormap(['white'])):
        ax.imshow(tensor.cpu().numpy(), vmin=vmin, vmax=vmax, cmap=cmap)
        ax.set_title(title)
        ax.set_yticklabels([])
        ax.set_xticklabels([])
        for i in range(tensor.shape[0]):
            for j in range(tensor.shape[1]):
                datum = tensor[i, j].item()
                if isinstance(datum, float):
                    text = ax.text(j, i, f'{datum:.2f}',
                                    ha="center", va="center", color="k")
                else:
                    text = ax.text(j, i, f'{datum}',
                                    ha="center", va="center", color="k")
    quantized_min, quantized_max = get_quantized_range(bitwidth)
    fig, axes = plt.subplots(1,3, figsize=(10, 32))
    plot_matrix(test_tensor, axes[0], '原始张量', vmin=real_min, vmax=real_max)
    _quantized_test_tensor = linear_quantize(
        test_tensor, bitwidth=bitwidth, scale=scale, zero_point=zero_point)
    _reconstructed_test_tensor = scale * (_quantized_test_tensor.float() - zero_point)
    print('* 检查线性量化 linear_quantize()')
    print(f'    目标位宽： {bitwidth} 位')
    print(f'        缩放系数： {scale}')
    print(f'        零点： {zero_point}')
    assert _quantized_test_tensor.equal(quantized_test_tensor)
    print('* 检查通过。')
    plot_matrix(_quantized_test_tensor, axes[1], f'2-bit 线性量化张量',
                vmin=quantized_min, vmax=quantized_max, cmap='tab20c')
    plot_matrix(_reconstructed_test_tensor, axes[2], f'重构张量',
                vmin=real_min, vmax=real_max, cmap='tab20c')
    fig.tight_layout()
    plt.show()


# %% 原课程单元 20
def test_quantized_fc(
    input=torch.tensor([
        [0.6118, 0.7288, 0.8511, 0.2849, 0.8427, 0.7435, 0.4014, 0.2794],
        [0.3676, 0.2426, 0.1612, 0.7684, 0.6038, 0.0400, 0.2240, 0.4237],
        [0.6565, 0.6878, 0.4670, 0.3470, 0.2281, 0.8074, 0.0178, 0.3999],
        [0.1863, 0.3567, 0.6104, 0.0497, 0.0577, 0.2990, 0.6687, 0.8626]]),
    weight=torch.tensor([
        [ 1.2626e-01, -1.4752e-01,  8.1910e-02,  2.4982e-01, -1.0495e-01,
         -1.9227e-01, -1.8550e-01, -1.5700e-01],
        [ 2.7624e-01, -4.3835e-01,  5.1010e-02, -1.2020e-01, -2.0344e-01,
          1.0202e-01, -2.0799e-01,  2.4112e-01],
        [-3.8216e-01, -2.8047e-01,  8.5238e-02, -4.2504e-01, -2.0952e-01,
          3.2018e-01, -3.3619e-01,  2.0219e-01],
        [ 8.9233e-02, -1.0124e-01,  1.1467e-01,  2.0091e-01,  1.1438e-01,
         -4.2427e-01,  1.0178e-01, -3.0941e-04],
        [-1.8837e-02, -2.1256e-01, -4.5285e-01,  2.0949e-01, -3.8684e-01,
         -1.7100e-01, -4.5331e-01, -2.0433e-01],
        [-2.0038e-01, -5.3757e-02,  1.8997e-01, -3.6866e-01,  5.5484e-02,
          1.5643e-01, -2.3538e-01,  2.1103e-01],
        [-2.6875e-01,  2.4984e-01, -2.3514e-01,  2.5527e-01,  2.0322e-01,
          3.7675e-01,  6.1563e-02,  1.7201e-01],
        [ 3.3541e-01, -3.3555e-01, -4.3349e-01,  4.3043e-01, -2.0498e-01,
         -1.8366e-01, -9.1553e-02, -4.1168e-01]]),
    bias=torch.tensor([ 0.1954, -0.2756,  0.3113,  0.1149,  0.4274,  0.2429, -0.1721, -0.2502]),
    quantized_bias=torch.tensor([ 3, -2,  3,  1,  3,  2, -2, -2], dtype=torch.int32),
    shifted_quantized_bias=torch.tensor([-1,  0, -3, -1, -3,  0,  2, -4], dtype=torch.int32),
    calc_quantized_output=torch.tensor([
        [ 0, -1,  0, -1, -1,  0,  1, -2],
        [ 0,  0, -1,  0,  0,  0,  0, -1],
        [ 0,  0,  0, -1,  0,  0,  0, -1],
        [ 0,  0,  0,  0,  0,  1, -1, -2]], dtype=torch.int8),
    bitwidth=2, batch_size=4, in_channels=8, out_channels=8):
    def plot_matrix(tensor, ax, title, vmin=0, vmax=1, cmap=ListedColormap(['white'])):
        ax.imshow(tensor.cpu().numpy(), vmin=vmin, vmax=vmax, cmap=cmap)
        ax.set_title(title)
        ax.set_yticklabels([])
        ax.set_xticklabels([])
        for i in range(tensor.shape[0]):
            for j in range(tensor.shape[1]):
                datum = tensor[i, j].item()
                if isinstance(datum, float):
                    text = ax.text(j, i, f'{datum:.2f}',
                                    ha="center", va="center", color="k")
                else:
                    text = ax.text(j, i, f'{datum}',
                                    ha="center", va="center", color="k")

    output = torch.nn.functional.linear(input, weight, bias)

    quantized_weight, weight_scale, weight_zero_point =\
        linear_quantize_weight_per_channel(weight, bitwidth)
    quantized_input, input_scale, input_zero_point =\
        linear_quantize_feature(input, bitwidth)
    _quantized_bias, bias_scale, bias_zero_point =\
        linear_quantize_bias_per_output_channel(bias, weight_scale, input_scale)
    assert _quantized_bias.equal(quantized_bias)
    _shifted_quantized_bias =\
        shift_quantized_linear_bias(quantized_bias, quantized_weight, input_zero_point)
    assert _shifted_quantized_bias.equal(shifted_quantized_bias)
    quantized_output, output_scale, output_zero_point =\
        linear_quantize_feature(output, bitwidth)

    _calc_quantized_output = quantized_linear(
        quantized_input, quantized_weight, shifted_quantized_bias,
        bitwidth, bitwidth,
        input_zero_point, output_zero_point,
        input_scale, weight_scale, output_scale)
    assert _calc_quantized_output.equal(calc_quantized_output)

    reconstructed_weight = weight_scale * (quantized_weight.float() - weight_zero_point)
    reconstructed_input = input_scale * (quantized_input.float() - input_zero_point)
    reconstructed_bias = bias_scale * (quantized_bias.float() - bias_zero_point)
    reconstructed_calc_output = output_scale * (calc_quantized_output.float() - output_zero_point)

    fig, axes = plt.subplots(3,3, figsize=(15, 12))
    quantized_min, quantized_max = get_quantized_range(bitwidth)
    plot_matrix(weight, axes[0, 0], '原始权重', vmin=-0.5, vmax=0.5)
    plot_matrix(input.t(), axes[1, 0], '原始输入', vmin=0, vmax=1)
    plot_matrix(output.t(), axes[2, 0], '原始输出', vmin=-1.5, vmax=1.5)
    plot_matrix(quantized_weight, axes[0, 1], f'{bitwidth}-bit linear 量化权重',
                vmin=quantized_min, vmax=quantized_max, cmap='tab20c')
    plot_matrix(quantized_input.t(), axes[1, 1], f'{bitwidth}-bit linear 量化输入',
                vmin=quantized_min, vmax=quantized_max, cmap='tab20c')
    plot_matrix(calc_quantized_output.t(), axes[2, 1], f'量化输出 from quantized_linear()',
                vmin=quantized_min, vmax=quantized_max, cmap='tab20c')
    plot_matrix(reconstructed_weight, axes[0, 2], f'重构权重',
                vmin=-0.5, vmax=0.5, cmap='tab20c')
    plot_matrix(reconstructed_input.t(), axes[1, 2], f'重构输入',
                vmin=0, vmax=1, cmap='tab20c')
    plot_matrix(reconstructed_calc_output.t(), axes[2, 2], f'重构输出',
                vmin=-1.5, vmax=1.5, cmap='tab20c')

    print('* 检查量化全连接层 quantized_fc()')
    print(f'    目标位宽： {bitwidth} 位')
    print(f'      批大小： {batch_size}')
    print(f'      输入通道数： {in_channels}')
    print(f'      输出通道数： {out_channels}')
    print('* 检查通过。')
    fig.tight_layout()
    plt.show()


# %% 原课程单元 22
checkpoint_url = "https://hanlab18.mit.edu/files/course/labs/vgg.cifar.pretrained.pth"
checkpoint = torch.load(download_url(checkpoint_url), map_location="cpu", weights_only=True)
model = VGG().cuda()
print(f"=> 正在加载预训练权重 '{checkpoint_url}'")
model.load_state_dict(checkpoint['state_dict'])
recover_model = lambda : model.load_state_dict(checkpoint['state_dict'])
metrics['checkpoint_sha256'] = hashlib.sha256(Path(download_url(checkpoint_url)).read_bytes()).hexdigest()
save_metrics()


# %% 原课程单元 23
image_size = 32
transforms = {
    "train": Compose([
        RandomCrop(image_size, padding=4),
        RandomHorizontalFlip(),
        ToTensor(),
    ]),
    "test": ToTensor(),
}
dataset = {}
for split in ["train", "test"]:
  dataset[split] = CIFAR10(
    root=os.environ.get("CIFAR10_ROOT", str(ROOT.parent / "Exp2-Pruning/data/cifar10")),
    train=(split == "train"),
    download=True,
    transform=transforms[split],
  )
dataloader = {}
for split in ['train', 'test']:
  dataloader[split] = DataLoader(
    dataset[split],
    batch_size=128,
    shuffle=(split == 'train'),
    num_workers=0,
    pin_memory=True,
  )


# %% 原课程单元 25
fp32_model_accuracy = evaluate(model, dataloader['test'])
fp32_model_size = get_model_size(model)
print(f"FP32 模型准确率={fp32_model_accuracy:.2f}%")
print(f"FP32 模型大小={fp32_model_size/MiB:.2f} MiB")
metrics['fp32'] = {'accuracy': fp32_model_accuracy, 'parameter_count': sum(p.numel() for p in model.parameters()),
                   'parameter_bytes': fp32_model_size // 8}
save_metrics()


# %% 原课程单元 31
from collections import namedtuple

Codebook = namedtuple('Codebook', ['centroids', 'labels'])

# %% 原课程单元 33
from fast_pytorch_kmeans import KMeans

@torch.no_grad()
def k_means_quantize(fp32_tensor: torch.Tensor, bitwidth=4, codebook=None):
    '一维 Lloyd K-means。排序中心之间的中点用于分配标签，避免 N×K 的 GPU 距离矩阵。小教学张量使用课程库；完整层采用相同的平方距离目标、确定性分位数初始化，最多执行 80 次全量权重更新；空簇保留原中心。'
    if codebook is None:
        flat = fp32_tensor.detach().reshape(-1).contiguous()
        n_clusters = min(1 << bitwidth, flat.unique().numel())
        if flat.numel() <= 1024:
            kmeans = KMeans(n_clusters=n_clusters, mode='euclidean', verbose=0)
            labels = kmeans.fit_predict(flat[:, None]).long()
            centroids = kmeans.centroids.float().flatten()
        else:
            # 确定性步长采样的分位数仅用于初始化中心；
            # 标签分配和中心更新始终使用全部权重。
            sample = flat[::max(1, flat.numel() // 65536)]
            centroids = torch.quantile(sample, torch.linspace(0, 1, n_clusters, device=flat.device)).sort().values
            for _ in range(80):
                boundaries = (centroids[:-1] + centroids[1:]) * 0.5
                labels = torch.bucketize(flat, boundaries)
                sums = torch.zeros_like(centroids).scatter_add_(0, labels, flat)
                counts = torch.bincount(labels, minlength=n_clusters)
                updated = torch.where(counts > 0, sums / counts.clamp_min(1), centroids)
                delta = (updated - centroids).abs().max().item()
                centroids = updated
                if delta < 1e-6:
                    break
            labels = torch.bucketize(flat, (centroids[:-1] + centroids[1:]) * 0.5)
        codebook = Codebook(centroids, labels)
    quantized_tensor = codebook.centroids[codebook.labels]
    fp32_tensor.copy_(quantized_tensor.view_as(fp32_tensor))
    return codebook


# %% 原课程单元 35
test_k_means_quantize()

# %% 原课程单元 43
from torch.nn import parameter
class KMeansQuantizer:
    def __init__(self, model : nn.Module, bitwidth=4):
        self.codebook = KMeansQuantizer.quantize(model, bitwidth)

    @torch.no_grad()
    def apply(self, model, update_centroids):
        for name, param in model.named_parameters():
            if name in self.codebook:
                if update_centroids:
                    update_codebook(param, codebook=self.codebook[name])
                self.codebook[name] = k_means_quantize(
                    param, codebook=self.codebook[name])

    @staticmethod
    @torch.no_grad()
    def quantize(model: nn.Module, bitwidth=4):
        codebook = dict()
        if isinstance(bitwidth, dict):
            for name, param in model.named_parameters():
                if name in bitwidth:
                    codebook[name] = k_means_quantize(param, bitwidth=bitwidth[name])
        else:
            for name, param in model.named_parameters():
                if param.dim() > 1:
                    codebook[name] = k_means_quantize(param, bitwidth=bitwidth)
        return codebook

# %% 原课程单元 45
print('注意：此处计算理想模型大小时忽略码本开销。')
quantizers = dict()
for bitwidth in [8, 4, 2]:
    recover_model()
    print(f'使用 K-means 将模型量化为 {bitwidth} 位')
    quantizer = KMeansQuantizer(model, bitwidth)
    quantized_model_size = get_model_size(model, bitwidth)
    print(f"    {bitwidth} 位 K-means 量化模型大小={quantized_model_size/MiB:.2f} MiB")
    quantized_model_accuracy = evaluate(model, dataloader['test'])
    print(f"    {bitwidth} 位 K-means 量化模型准确率={quantized_model_accuracy:.2f}%")
    quantizers[bitwidth] = quantizer
    metrics['kmeans'][str(bitwidth)] = {'accuracy': quantized_model_accuracy,
        'ideal_all_parameters_bytes': quantized_model_size // 8,
        'weight_elements': sum(p.numel() for p in model.parameters() if p.dim() > 1),
        'centroid_count': sum(c.centroids.numel() for c in quantizer.codebook.values())}
    save_metrics()


# %% 原课程单元 48
@torch.no_grad()
def update_codebook(fp32_tensor: torch.Tensor, codebook: Codebook):
    '固定标签，按更新后的同簇权重均值更新中心；空簇保留旧中心。'
    values = fp32_tensor.reshape(-1)
    counts = torch.bincount(codebook.labels, minlength=codebook.centroids.numel())
    sums = torch.zeros_like(codebook.centroids).scatter_add_(0, codebook.labels, values)
    codebook.centroids.copy_(torch.where(counts > 0, sums / counts.clamp_min(1), codebook.centroids))


# %% 原课程单元 50
accuracy_drop_threshold = 0.5
quantizers_before_finetune = copy.deepcopy(quantizers)
quantizers_after_finetune = quantizers

for bitwidth in [8, 4, 2]:
    recover_model()
    quantizer = quantizers[bitwidth]
    quantizer.apply(model, update_centroids=False)
    initial_accuracy = evaluate(model, dataloader['test'])
    best_accuracy = initial_accuracy
    best_state = copy.deepcopy(model.state_dict())
    best_codebook = copy.deepcopy(quantizer.codebook)
    history = []
    if fp32_model_accuracy - initial_accuracy > accuracy_drop_threshold:
        num_finetune_epochs = 5
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        # train() 每个 batch 更新一次调度器，因此 T_max 按 batch 计数。
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, num_finetune_epochs * len(dataloader['train']))
        for epoch in range(num_finetune_epochs):
            train(model, dataloader['train'], nn.CrossEntropyLoss(), optimizer, scheduler,
                  callbacks=[lambda: quantizer.apply(model, update_centroids=True)])
            accuracy = evaluate(model, dataloader['test'])
            history.append({'epoch': epoch + 1, 'accuracy': accuracy})
            print(f'{bitwidth} 位量化感知训练第 {epoch+1}: {accuracy:.2f}%', flush=True)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_state = copy.deepcopy(model.state_dict())
                best_codebook = copy.deepcopy(quantizer.codebook)
            metrics['qat'][str(bitwidth)] = {'initial_accuracy': initial_accuracy,
                'best_accuracy': best_accuracy, 'history': history}
            save_metrics()
            if fp32_model_accuracy - best_accuracy <= accuracy_drop_threshold:
                break
    model.load_state_dict(best_state)
    quantizer.codebook = best_codebook
    metrics['qat'][str(bitwidth)] = {'initial_accuracy': initial_accuracy,
        'best_accuracy': evaluate(model, dataloader['test']), 'history': history}
    torch.save({'state_dict': model.state_dict(), 'codebook': quantizer.codebook},
               ROOT / f'checkpoints/kmeans_{bitwidth}bit_qat.pth')
    save_metrics()
    print(f'{bitwidth} 位量化感知训练最佳准确率： {best_accuracy:.2f}%')


# %% 原课程单元 54
def get_quantized_range(bitwidth):
    quantized_max = (1 << (bitwidth - 1)) - 1
    quantized_min = -(1 << (bitwidth - 1))
    return quantized_min, quantized_max

# %% 原课程单元 56
def linear_quantize(fp_tensor, bitwidth, scale, zero_point, dtype=torch.int8):
    '按照 r=S(q-Z) 量化：先缩放、舍入和加零点，在浮点域截断，再安全转换为窄整数。'
    scaled_tensor = fp_tensor / scale
    rounded_tensor = scaled_tensor.round()
    shifted_tensor = rounded_tensor + zero_point
    quantized_min, quantized_max = get_quantized_range(bitwidth)
    # 用 float64 精确表示有符号 int32 的边界，再截断偏置。
    return shifted_tensor.double().clamp(quantized_min, quantized_max).to(dtype)


# %% 原课程单元 58
test_linear_quantize()

# %% 原课程单元 68
def get_quantization_scale_and_zero_point(fp_tensor, bitwidth):
    '计算浮点张量 fp_tensor 在 bitwidth 位量化时的尺度与零点。返回浮点 scale 和整数 zero_point。'
    quantized_min, quantized_max = get_quantized_range(bitwidth)
    fp_max = fp_tensor.max().item()
    fp_min = fp_tensor.min().item()
    # 普通张量及原题测试保持课程的最小/最大值约定。
    # 非零常数张量需要一个包含零的非退化范围。
    if fp_max == fp_min:
        fp_max, fp_min = max(fp_max, 0.0), min(fp_min, 0.0)

    # 已完成的实现
    # 提示：一行代码计算缩放系数
    scale = max((fp_max - fp_min) / (quantized_max - quantized_min), 1e-12)
    # 提示：一行代码计算零点
    zero_point = quantized_min - fp_min / scale
    # 实现结束

    # 将零点截断到 [quantized_min, quantized_max]
    if zero_point < quantized_min:
        zero_point = quantized_min
    elif zero_point > quantized_max:
        zero_point = quantized_max
    else: # 使用 round() 将浮点零点转换为整数
        zero_point = round(zero_point)
    return scale, int(zero_point)


# %% 原课程单元 70
def linear_quantize_feature(fp_tensor, bitwidth):
    '量化特征张量 fp_tensor，位宽由 bitwidth 指定。返回量化张量、浮点尺度与整数零点。'
    scale, zero_point = get_quantization_scale_and_zero_point(fp_tensor, bitwidth)
    quantized_tensor = linear_quantize(fp_tensor, bitwidth, scale, zero_point)
    return quantized_tensor, scale, zero_point

# %% 原课程单元 72
def plot_weight_distribution(model, bitwidth=32):
    # bins = (1 << bitwidth) if bitwidth <= 8 else 256
    if bitwidth <= 8:
        qmin, qmax = get_quantized_range(bitwidth)
        bins = np.arange(qmin, qmax + 2)
        align = 'left'
    else:
        bins = 256
        align = 'mid'
    fig, axes = plt.subplots(3,3, figsize=(10, 6))
    axes = axes.ravel()
    plot_index = 0
    for name, param in model.named_parameters():
        if param.dim() > 1:
            ax = axes[plot_index]
            ax.hist(param.detach().view(-1).cpu(), bins=bins, density=True,
                    align=align, color = 'blue', alpha = 0.5,
                    edgecolor='black' if bitwidth <= 4 else None)
            if bitwidth <= 4:
                quantized_min, quantized_max = get_quantized_range(bitwidth)
                ax.set_xticks(np.arange(start=quantized_min, stop=quantized_max+1))
            ax.set_xlabel(name)
            ax.set_ylabel('概率密度')
            plot_index += 1
    fig.suptitle(f'权重直方图 (bitwidth={bitwidth} 位)')
    fig.tight_layout()
    fig.subplots_adjust(top=0.925)
    plt.show()

recover_model()
plot_weight_distribution(model)

# %% 原课程单元 74
def get_quantization_scale_for_weight(weight, bitwidth):
    '计算单个权重子张量的量化尺度。weight 为浮点权重，bitwidth 为整数位宽；返回浮点尺度。'
    # 假设权重数值关于零对称
    # 权重量化始终取零点为 0
    fp_max = max(weight.abs().max().item(), 5e-7)
    _, quantized_max = get_quantized_range(bitwidth)
    return fp_max / quantized_max

# %% 原课程单元 76
def linear_quantize_weight_per_channel(tensor, bitwidth):
    '逐输出通道量化权重 tensor。每个输出通道独立确定尺度，位宽为 bitwidth；返回整数权重、尺度张量和固定为 0 的零点。'
    dim_output_channels = 0
    num_output_channels = tensor.shape[dim_output_channels]
    scale = torch.zeros(num_output_channels, device=tensor.device)
    for oc in range(num_output_channels):
        _subtensor = tensor.select(dim_output_channels, oc)
        _scale = get_quantization_scale_for_weight(_subtensor, bitwidth)
        scale[oc] = _scale
    scale_shape = [1] * tensor.dim()
    scale_shape[dim_output_channels] = -1
    scale = scale.view(scale_shape)
    quantized_tensor = linear_quantize(tensor, bitwidth, scale, zero_point=0)
    return quantized_tensor, scale, 0

# %% 原课程单元 78
@torch.no_grad()
def peek_linear_quantization():
    for bitwidth in [4, 2]:
        for name, param in model.named_parameters():
            if param.dim() > 1:
                quantized_param, scale, zero_point =\
                    linear_quantize_weight_per_channel(param, bitwidth)
                param.copy_(quantized_param)
        plot_weight_distribution(model, bitwidth)
        recover_model()

peek_linear_quantization()

# %% 原课程单元 82
def linear_quantize_bias_per_output_channel(bias, weight_scale, input_scale):
    '逐输出通道量化一维浮点偏置。bias_scale=input_scale*weight_scale，quantized_bias=fp_bias/bias_scale。weight_scale 可为浮点数或逐通道浮点张量，input_scale 为浮点数；返回 int32 偏置、偏置尺度和零点 0。'
    assert(bias.dim() == 1)
    assert(bias.dtype == torch.float)
    assert(isinstance(input_scale, float))
    if isinstance(weight_scale, torch.Tensor):
        assert(weight_scale.dtype == torch.float)
        weight_scale = weight_scale.view(-1)
        assert(bias.numel() == weight_scale.numel())

    # 已完成的实现
    # 提示：一行代码
    bias_scale = input_scale * weight_scale
    # 实现结束

    quantized_bias = linear_quantize(bias, 32, bias_scale,
                                     zero_point=0, dtype=torch.int32)
    return quantized_bias, bias_scale, 0


# %% 原课程单元 85
def shift_quantized_linear_bias(quantized_bias, quantized_weight, input_zero_point):
    '将全连接输入零点预先合入偏置：shifted_quantized_bias=quantized_bias-Linear(input_zero_point,quantized_weight)。输入为 int32 偏置、int8 权重和整数输入零点，返回 int32 修正偏置。'
    assert(quantized_bias.dtype == torch.int32)
    assert(isinstance(input_zero_point, int))
    return quantized_bias - quantized_weight.sum(1).to(torch.int32) * input_zero_point

# %% 原课程单元 87
def quantized_linear(input, weight, bias, feature_bitwidth, weight_bitwidth,
                     input_zero_point, output_zero_point,
                     input_scale, weight_scale, output_scale):
    '量化全连接层。input、weight 为 int8；bias 为修正后的 int32 偏置或 None。feature_bitwidth、weight_bitwidth 指定输入输出及权重位宽；input_zero_point、output_zero_point 为整数零点；input_scale、output_scale 为浮点尺度，weight_scale 为逐输出通道浮点尺度张量。返回 int8 输出特征。'
    assert(input.dtype == torch.int8)
    assert(weight.dtype == input.dtype)
    assert(bias is None or bias.dtype == torch.int32)
    assert(isinstance(input_zero_point, int))
    assert(isinstance(output_zero_point, int))
    assert(isinstance(input_scale, float))
    assert(isinstance(output_scale, float))
    assert(weight_scale.dtype == torch.float)

    # 第 1 步：整数全连接（8 位乘法、32 位累加）
    if 'cpu' in input.device.type:
        # 为简化实现，使用 32 位整数乘加
        output = torch.nn.functional.linear(input.to(torch.int32), weight.to(torch.int32), bias)
    else:
        # 课程的 GPU 路径不支持整数 linear()，使用浮点模拟
        output = torch.nn.functional.linear(input.float(), weight.float(), None if bias is None else bias.float())

    # 已完成的实现
    # 第 2 步：对输出重新缩放
    #         提示 1：尺度为浮点数，输出也应先转为浮点数
    #               提示 2：权重尺度形状为 [oc,1,1,1]，全连接输出形状为 [batch_size,oc]
    output = output.float() * (input_scale * weight_scale.view(1, -1) / output_scale)

    # 第 3 步：加上输出零点 output_zero_point
    #         提示：一行代码
    output = output + output_zero_point
    # 实现结束

    # 确保所有值位于指定位宽的整数范围内
    output = output.round().clamp(*get_quantized_range(feature_bitwidth)).to(torch.int8)
    return output


# %% 原课程单元 89
test_quantized_fc()

# %% 原课程单元 92
def shift_quantized_conv2d_bias(quantized_bias, quantized_weight, input_zero_point):
    '将卷积输入零点预先合入偏置：shifted_quantized_bias=quantized_bias-Conv(input_zero_point,quantized_weight)。输入为 int32 偏置、int8 权重和整数输入零点，返回 int32 修正偏置。'
    assert(quantized_bias.dtype == torch.int32)
    assert(isinstance(input_zero_point, int))
    return quantized_bias - quantized_weight.sum((1,2,3)).to(torch.int32) * input_zero_point

# %% 原课程单元 94
def quantized_conv2d(input, weight, bias, feature_bitwidth, weight_bitwidth,
                     input_zero_point, output_zero_point,
                     input_scale, weight_scale, output_scale,
                     stride, padding, dilation, groups):
    '量化二维卷积。input、weight 为 int8；bias 为修正后的 int32 偏置或 None。feature_bitwidth、weight_bitwidth 指定输入输出及权重位宽；input_zero_point、output_zero_point 为整数零点；input_scale、output_scale 为浮点尺度，weight_scale 为逐输出通道浮点尺度张量。stride、padding、dilation、groups 分别为步幅、四侧填充、空洞率与分组数。返回量化 int8 输出特征。'
    assert(len(padding) == 4)
    assert(input.dtype == torch.int8)
    assert(weight.dtype == input.dtype)
    assert(bias is None or bias.dtype == torch.int32)
    assert(isinstance(input_zero_point, int))
    assert(isinstance(output_zero_point, int))
    assert(isinstance(input_scale, float))
    assert(isinstance(output_scale, float))
    assert(weight_scale.dtype == torch.float)

    # 第 1 步：整数二维卷积（8 位乘法、32 位累加）
    input = torch.nn.functional.pad(input, padding, 'constant', input_zero_point)
    if 'cpu' in input.device.type:
        # 为简化实现，使用 32 位整数乘加
        output = torch.nn.functional.conv2d(input.to(torch.int32), weight.to(torch.int32), None, stride, 0, dilation, groups)
    else:
        # 课程的 GPU 路径不支持整数 conv2d()，使用浮点模拟
        output = torch.nn.functional.conv2d(input.float(), weight.float(), None, stride, 0, dilation, groups)
        output = output.round().to(torch.int32)
    if bias is not None:
        output = output + bias.view(1, -1, 1, 1)

    # 已完成的实现
    # 提示：这部分应与 quantized_linear() 的实现类似

    # 第 2 步：对输出重新缩放
    #         提示 1：尺度为浮点数，输出也应先转为浮点数
    #               提示 2：权重尺度形状为 [oc,1,1,1]，卷积输出形状为 [batch_size,oc,height,width]
    output = output.float() * (input_scale * weight_scale.view(1, -1, 1, 1) / output_scale)

    # 第 3 步：加上输出零点 output_zero_point
    #         提示：一行代码
    output = output + output_zero_point
    # 实现结束

    # 确保所有值位于指定位宽的整数范围内
    output = output.round().clamp(*get_quantized_range(feature_bitwidth)).to(torch.int8)
    return output


# %% 原课程单元 97
def fuse_conv_bn(conv, bn):
    # 改编自 https://mmcv.readthedocs.io/en/latest/_modules/mmcv/cnn/utils/fuse_conv_bn.html
    assert conv.bias is None

    factor = bn.weight.data / torch.sqrt(bn.running_var.data + bn.eps)
    conv.weight.data = conv.weight.data * factor.reshape(-1, 1, 1, 1)
    conv.bias = nn.Parameter(- bn.running_mean.data * factor + bn.bias.data)

    return conv

print('卷积与 BN 融合前的主干长度：', len(model.backbone))
#  将 BN 融合进卷积层
recover_model()
model_fused = copy.deepcopy(model)
fused_backbone = []
ptr = 0
while ptr < len(model_fused.backbone):
    if isinstance(model_fused.backbone[ptr], nn.Conv2d) and\
        isinstance(model_fused.backbone[ptr + 1], nn.BatchNorm2d):
        fused_backbone.append(fuse_conv_bn(
            model_fused.backbone[ptr], model_fused.backbone[ptr+ 1]))
        ptr += 2
    else:
        fused_backbone.append(model_fused.backbone[ptr])
        ptr += 1
model_fused.backbone = nn.Sequential(*fused_backbone)

print('卷积与 BN 融合后的主干长度：', len(model_fused.backbone))
# 正确性检查：融合后不应再有 BN 层
for m in model_fused.modules():
    assert not isinstance(m, nn.BatchNorm2d)

#  融合前后准确率应保持一致
fused_acc = evaluate(model_fused, dataloader['test'])
print(f'融合模型准确率={fused_acc:.2f}%')
metrics['fused_accuracy'] = fused_acc
save_metrics()


# %% 原课程单元 99
input_activation, output_activation = {}, {}
def add_range_recoder_hook(model):
    def recorder(name):
        def hook(module, x, y):
            for bank, tensor in [(input_activation, x[0]), (output_activation, y)]:
                lo, hi = tensor.detach().amin(), tensor.detach().amax()
                if name in bank:
                    lo = torch.minimum(lo, bank[name][0])
                    hi = torch.maximum(hi, bank[name][1])
                bank[name] = torch.stack((lo, hi))
        return hook
    return [m.register_forward_hook(recorder(name)) for name, m in model.named_modules()
            if isinstance(m, (nn.Conv2d, nn.Linear, nn.ReLU))]
model_fused.eval()
hooks = add_range_recoder_hook(model_fused)
with torch.inference_mode():
    for batch_index, (images, _) in enumerate(dataloader['train']):
        model_fused(images.cuda())
        if batch_index == 7:
            break
for hook in hooks:
    hook.remove()
# 将第一层输入固定为约定的图像范围 [0,1]。
input_activation['backbone.0'] = torch.tensor([0., 1.], device='cuda')
metrics['calibration'] = {'samples': 1024, 'source': 'CIFAR-10 training split',
    'ranges': {name: [float(v) for v in bounds] for name, bounds in output_activation.items()}}
save_metrics()


# %% 原课程单元 101
class QuantizedConv2d(nn.Module):
    def __init__(self, weight, bias,
                 input_zero_point, output_zero_point,
                 input_scale, weight_scale, output_scale,
                 stride, padding, dilation, groups,
                 feature_bitwidth=8, weight_bitwidth=8):
        super().__init__()
        # 整数张量不能作为需要梯度的 nn.Parameter，故使用缓冲区
        self.register_buffer('weight', weight)
        self.register_buffer('bias', bias)

        self.input_zero_point = input_zero_point
        self.output_zero_point = output_zero_point

        self.input_scale = input_scale
        self.register_buffer('weight_scale', weight_scale)
        self.output_scale = output_scale

        self.stride = stride
        self.padding = (padding[1], padding[1], padding[0], padding[0])
        self.dilation = dilation
        self.groups = groups

        self.feature_bitwidth = feature_bitwidth
        self.weight_bitwidth = weight_bitwidth


    def forward(self, x):
        return quantized_conv2d(
            x, self.weight, self.bias,
            self.feature_bitwidth, self.weight_bitwidth,
            self.input_zero_point, self.output_zero_point,
            self.input_scale, self.weight_scale, self.output_scale,
            self.stride, self.padding, self.dilation, self.groups
            )

class QuantizedLinear(nn.Module):
    def __init__(self, weight, bias,
                 input_zero_point, output_zero_point,
                 input_scale, weight_scale, output_scale,
                 feature_bitwidth=8, weight_bitwidth=8):
        super().__init__()
        # 整数张量不能作为需要梯度的 nn.Parameter，故使用缓冲区
        self.register_buffer('weight', weight)
        self.register_buffer('bias', bias)

        self.input_zero_point = input_zero_point
        self.output_zero_point = output_zero_point

        self.input_scale = input_scale
        self.register_buffer('weight_scale', weight_scale)
        self.output_scale = output_scale

        self.feature_bitwidth = feature_bitwidth
        self.weight_bitwidth = weight_bitwidth

    def forward(self, x):
        return quantized_linear(
            x, self.weight, self.bias,
            self.feature_bitwidth, self.weight_bitwidth,
            self.input_zero_point, self.output_zero_point,
            self.input_scale, self.weight_scale, self.output_scale
            )

class QuantizedMaxPool2d(nn.MaxPool2d):
    def forward(self, x):
        # 课程实现以浮点包装器执行最大池化
        return super().forward(x.float()).to(torch.int8)

class QuantizedAvgPool2d(nn.AvgPool2d):
    def forward(self, x):
        # 课程实现以浮点包装器执行平均池化
        return super().forward(x.float()).to(torch.int8)

# 采用常用的 int8 量化
feature_bitwidth = weight_bitwidth = 8
quantized_model = copy.deepcopy(model_fused)
quantized_backbone = []
ptr = 0
while ptr < len(quantized_model.backbone):
    if isinstance(quantized_model.backbone[ptr], nn.Conv2d) and\
        isinstance(quantized_model.backbone[ptr + 1], nn.ReLU):
        conv = quantized_model.backbone[ptr]
        conv_name = f'backbone.{ptr}'
        relu = quantized_model.backbone[ptr + 1]
        relu_name = f'backbone.{ptr + 1}'

        input_scale, input_zero_point =\
            get_quantization_scale_and_zero_point(
                input_activation[conv_name], feature_bitwidth)

        output_scale, output_zero_point =\
            get_quantization_scale_and_zero_point(
                output_activation[relu_name], feature_bitwidth)

        quantized_weight, weight_scale, weight_zero_point =\
            linear_quantize_weight_per_channel(conv.weight.data, weight_bitwidth)
        quantized_bias, bias_scale, bias_zero_point =\
            linear_quantize_bias_per_output_channel(
                conv.bias.data, weight_scale, input_scale)
        shifted_quantized_bias =\
            shift_quantized_conv2d_bias(quantized_bias, quantized_weight,
                                        input_zero_point)

        quantized_conv = QuantizedConv2d(
            quantized_weight, shifted_quantized_bias,
            input_zero_point, output_zero_point,
            input_scale, weight_scale, output_scale,
            conv.stride, conv.padding, conv.dilation, conv.groups,
            feature_bitwidth=feature_bitwidth, weight_bitwidth=weight_bitwidth
        )

        quantized_backbone.append(quantized_conv)
        ptr += 2
    elif isinstance(quantized_model.backbone[ptr], nn.MaxPool2d):
        quantized_backbone.append(QuantizedMaxPool2d(
            kernel_size=quantized_model.backbone[ptr].kernel_size,
            stride=quantized_model.backbone[ptr].stride
            ))
        ptr += 1
    elif isinstance(quantized_model.backbone[ptr], nn.AvgPool2d):
        quantized_backbone.append(QuantizedAvgPool2d(
            kernel_size=quantized_model.backbone[ptr].kernel_size,
            stride=quantized_model.backbone[ptr].stride
            ))
        ptr += 1
    else:
        raise NotImplementedError(type(quantized_model.backbone[ptr]))  # 正常情况下不应进入此分支
quantized_model.backbone = nn.Sequential(*quantized_backbone)

# 最后量化分类器
fc_name = 'classifier'
fc = model.classifier
input_scale, input_zero_point =\
    get_quantization_scale_and_zero_point(
        input_activation[fc_name], feature_bitwidth)

output_scale, output_zero_point =\
    get_quantization_scale_and_zero_point(
        output_activation[fc_name], feature_bitwidth)

quantized_weight, weight_scale, weight_zero_point =\
    linear_quantize_weight_per_channel(fc.weight.data, weight_bitwidth)
quantized_bias, bias_scale, bias_zero_point =\
    linear_quantize_bias_per_output_channel(
        fc.bias.data, weight_scale, input_scale)
shifted_quantized_bias =\
    shift_quantized_linear_bias(quantized_bias, quantized_weight,
                                input_zero_point)

quantized_model.classifier = QuantizedLinear(
    quantized_weight, shifted_quantized_bias,
    input_zero_point, output_zero_point,
    input_scale, weight_scale, output_scale,
    feature_bitwidth=feature_bitwidth, weight_bitwidth=weight_bitwidth
)

# %% 原课程单元 104
print(quantized_model)

def extra_preprocess(x):
    # 提示：将原始范围 (0,1) 的 FP32 输入
    #  转换到范围 (-128,127) 的 int8 表示
    # 已完成的实现
    return (x * 255.0 - 128.0).round().clamp(-128, 127).to(torch.int8)
    # 实现结束

int8_model_accuracy = evaluate(quantized_model, dataloader['test'],
                               extra_preprocess=[extra_preprocess])
print(f"INT8 模型准确率={int8_model_accuracy:.2f}%")
torch.save(quantized_model.state_dict(), ROOT / 'checkpoints/linear_int8.pth')
metrics['linear_int8'] = {'accuracy': int8_model_accuracy,
    'state_dict_bytes': (ROOT / 'checkpoints/linear_int8.pth').stat().st_size,
    'backend': 'GPU FP32 simulation of quantized MAC + INT32 accumulation conversion; floating rescale',
    'buffer_bytes': sum(b.numel() * b.element_size() for b in quantized_model.buffers())}
save_metrics()
