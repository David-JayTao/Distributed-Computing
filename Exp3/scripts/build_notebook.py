"""Complete the course notebook and export an equivalent standalone Python file."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
nb = json.loads((ROOT / 'Lab3.ipynb').read_text(encoding='utf-8'))


def put(i, source):
    nb['cells'][i]['source'] = source.strip() + '\n'


def replace(i, old, new):
    src = ''.join(nb['cells'][i]['source'])
    assert old in src, (i, old)
    put(i, src.replace(old, new))


put(0, '# 分布式计算新技术 · 实验三：神经网络量化\n\n**刘酝潇 · 09024211**\n\n基于课程 Lab3.ipynb（MIT 6.5940 EfficientML.ai Lab 2 Quantization）。原题编号保持不变。')
put(7, '''# Dependencies are installed with requirements.txt, outside the notebook.
import os, sys, json, time, hashlib, platform
from pathlib import Path
ROOT = Path.cwd()
assert (ROOT / 'Lab3.ipynb').exists(), 'Run from the Exp3 directory'
for folder in ['results', 'checkpoints', 'report/figures']:
    (ROOT / folder).mkdir(parents=True, exist_ok=True)
metrics = {'student': {'name': '刘酝潇', 'id': '09024211'}, 'kmeans': {}, 'qat': {}}
def save_metrics():
    (ROOT / 'results/metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
''')
replace(8, 'from tqdm.auto import tqdm', 'from tqdm.auto import tqdm as _tqdm\ndef tqdm(*args, **kwargs):\n    kwargs["disable"] = True\n    return _tqdm(*args, **kwargs)')
replace(9, 'torch.manual_seed(0)', '''torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_num_threads(4)
metrics['environment'] = {'python': platform.python_version(), 'torch': torch.__version__,
    'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0), 'seed': 0,
    'batch_size': 128, 'threads': 4, 'test_samples': 10000, 'train_samples': 50000}
save_metrics()''')
put(10, '''def download_url(url, model_dir='checkpoints', overwrite=False):
    from urllib.request import urlretrieve
    path = ROOT / model_dir / url.rsplit('/', 1)[-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or overwrite:
        urlretrieve(url, path)  # Keep normal TLS certificate verification.
    return str(path)
''')
replace(22, 'torch.load(download_url(checkpoint_url), map_location="cpu")', 'torch.load(download_url(checkpoint_url), map_location="cpu", weights_only=True)')
replace(22, 'recover_model = lambda : model.load_state_dict(checkpoint[\'state_dict\'])', '''recover_model = lambda : model.load_state_dict(checkpoint['state_dict'])
metrics['checkpoint_sha256'] = hashlib.sha256(Path(download_url(checkpoint_url)).read_bytes()).hexdigest()
save_metrics()''')
replace(23, 'root="data/cifar10"', 'root=os.environ.get("CIFAR10_ROOT", str(ROOT.parent / "Exp2-Pruning/data/cifar10"))')
replace(23, 'batch_size=512', 'batch_size=128')
replace(23, 'download=True', 'download=True')
replace(25, 'print(f"fp32 model has size={fp32_model_size/MiB:.2f} MiB")', '''print(f"fp32 model has size={fp32_model_size/MiB:.2f} MiB")
metrics['fp32'] = {'accuracy': fp32_model_accuracy, 'parameter_count': sum(p.numel() for p in model.parameters()),
                   'parameter_bytes': fp32_model_size // 8}
save_metrics()''')
put(33, '''from fast_pytorch_kmeans import KMeans

@torch.no_grad()
def k_means_quantize(fp32_tensor: torch.Tensor, bitwidth=4, codebook=None):
    """Scalar Lloyd k-means; sorted boundaries avoid an N by K GPU matrix.

    Small teaching tensors use the course library. Full layers use the same
    squared-distance objective, deterministic quantile initialization and
    up to 80 full-data Lloyd iterations. Empty clusters retain their centers.
    """
    if codebook is None:
        flat = fp32_tensor.detach().reshape(-1).contiguous()
        n_clusters = min(1 << bitwidth, flat.unique().numel())
        if flat.numel() <= 1024:
            kmeans = KMeans(n_clusters=n_clusters, mode='euclidean', verbose=0)
            labels = kmeans.fit_predict(flat[:, None]).long()
            centroids = kmeans.centroids.float().flatten()
        else:
            # Quantile on a deterministic strided sample only initializes centers;
            # assignment and center updates always use every weight.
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
''')
put(39, '**回答：** 最多 $2^4=16$ 种颜色。若输入不同取值不足 16 个或存在空簇，实际使用的颜色可能更少。')
put(41, '**回答：** 最多 $2^n$ 种颜色；实际不同重构值数量不超过 $\\min(2^n,\\text{输入不同值数})$。')
replace(45, 'quantizers[bitwidth] = quantizer', '''quantizers[bitwidth] = quantizer
    metrics['kmeans'][str(bitwidth)] = {'accuracy': quantized_model_accuracy,
        'ideal_all_parameters_bytes': quantized_model_size // 8,
        'weight_elements': sum(p.numel() for p in model.parameters() if p.dim() > 1),
        'centroid_count': sum(c.centroids.numel() for c in quantizer.codebook.values())}
    save_metrics()''')
put(48, '''@torch.no_grad()
def update_codebook(fp32_tensor: torch.Tensor, codebook: Codebook):
    """Mean of updated weights with fixed labels; preserve empty centroids."""
    values = fp32_tensor.reshape(-1)
    counts = torch.bincount(codebook.labels, minlength=codebook.centroids.numel())
    sums = torch.zeros_like(codebook.centroids).scatter_add_(0, codebook.labels, values)
    codebook.centroids.copy_(torch.where(counts > 0, sums / counts.clamp_min(1), codebook.centroids))
''')
put(50, '''accuracy_drop_threshold = 0.5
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
        # train() steps once per batch; T_max therefore counts batches.
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, num_finetune_epochs * len(dataloader['train']))
        for epoch in range(num_finetune_epochs):
            train(model, dataloader['train'], nn.CrossEntropyLoss(), optimizer, scheduler,
                  callbacks=[lambda: quantizer.apply(model, update_centroids=True)])
            accuracy = evaluate(model, dataloader['test'])
            history.append({'epoch': epoch + 1, 'accuracy': accuracy})
            print(f'{bitwidth}-bit QAT epoch {epoch+1}: {accuracy:.2f}%', flush=True)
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
    print(f'{bitwidth}-bit QAT best: {best_accuracy:.2f}%')
''')
# Saturate before narrowing; casting to int8 before clamping silently wraps.
put(56, '''def linear_quantize(fp_tensor, bitwidth, scale, zero_point, dtype=torch.int8):
    """r=S(q-Z); round, shift, clamp in float, then narrow safely."""
    scaled_tensor = fp_tensor / scale
    rounded_tensor = scaled_tensor.round()
    shifted_tensor = rounded_tensor + zero_point
    quantized_min, quantized_max = get_quantized_range(bitwidth)
    # float64 represents the signed int32 limits exactly for bias clipping.
    return shifted_tensor.double().clamp(quantized_min, quantized_max).to(dtype)
''')
put(62, '> $S=(r_{\\max}-r_{\\min})/(q_{\\max}-q_{\\min})$。两端点等式相减即可消去零点。')
put(66, '> $Z=\\mathrm{int}(\\mathrm{round}(q_{\\min}-r_{\\min}/S))$，最后截断到合法整数范围。')
replace(68, 'fp_min = fp_tensor.min().item()', '''fp_min = fp_tensor.min().item()
    # Preserve the course min/max convention for ordinary tensors and fixtures.
    # A constant nonzero tensor needs a nondegenerate range including zero.
    if fp_max == fp_min:
        fp_max, fp_min = max(fp_max, 0.0), min(fp_min, 0.0)''')
replace(68, 'scale = 0', 'scale = max((fp_max - fp_min) / (quantized_max - quantized_min), 1e-12)')
replace(68, 'zero_point = 0', 'zero_point = quantized_min - fp_min / scale')
replace(82, 'bias_scale = 0', 'bias_scale = input_scale * weight_scale')
replace(87, 'bias.float())', 'None if bias is None else bias.float())')
replace(87, 'output = 0\n\n    # Step 3', 'output = output.float() * (input_scale * weight_scale.view(1, -1) / output_scale)\n\n    # Step 3')
replace(87, 'output = 0\n    ############### YOUR CODE ENDS', 'output = output + output_zero_point\n    ############### YOUR CODE ENDS')
replace(94, 'output = 0\n\n    # Step 3', 'output = output.float() * (input_scale * weight_scale.view(1, -1, 1, 1) / output_scale)\n\n    # Step 3')
replace(94, 'output = 0\n    ############### YOUR CODE ENDS', 'output = output + output_zero_point\n    ############### YOUR CODE ENDS')
# Original FC test compares bias with itself; make the reference assertion useful.
replace(20, 'assert _quantized_bias.equal(_quantized_bias)', 'assert _quantized_bias.equal(quantized_bias)')
replace(97, "print(f'Accuracy of the fused model={fused_acc:.2f}%')", "print(f'Accuracy of the fused model={fused_acc:.2f}%')\nmetrics['fused_accuracy'] = fused_acc\nsave_metrics()")
# Do not retain complete activation tensors; aggregate ranges over 1,024 train images.
put(99, '''input_activation, output_activation = {}, {}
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
# Force the first input to the documented image interval [0,1].
input_activation['backbone.0'] = torch.tensor([0., 1.], device='cuda')
metrics['calibration'] = {'samples': 1024, 'source': 'CIFAR-10 training split',
    'ranges': {name: [float(v) for v in bounds] for name, bounds in output_activation.items()}}
save_metrics()
''')
replace(104, 'return 0.clamp(-128, 127).to(torch.int8)', 'return (x * 255.0 - 128.0).round().clamp(-128, 127).to(torch.int8)')
replace(104, 'print(f"int8 model has accuracy={int8_model_accuracy:.2f}%")', '''print(f"int8 model has accuracy={int8_model_accuracy:.2f}%")
torch.save(quantized_model.state_dict(), ROOT / 'checkpoints/linear_int8.pth')
metrics['linear_int8'] = {'accuracy': int8_model_accuracy,
    'state_dict_bytes': (ROOT / 'checkpoints/linear_int8.pth').stat().st_size,
    'backend': 'GPU FP32 simulation of quantized MAC + INT32 accumulation conversion; floating rescale',
    'buffer_bytes': sum(b.numel() * b.element_size() for b in quantized_model.buffers())}
save_metrics()''')
put(106, '''**回答：** 卷积与 ReLU 融合。使用 ReLU 后输出的范围 $[0,r_{\\max}]$ 标定，故 $Z_{out}=q_{min}$。负的实数输出在重量化时落到 $q_{min}$ 以下，截断后恰好表示实数零，因此饱和操作同时实现 ReLU。此结论依赖非负范围和零点；最后的分类层没有 ReLU，不能随意移除其他网络中的激活层。''')
put(108, '''**回答：** K-means 通过非均匀码本拟合权重分布，在低位宽下通常有较低权重重构误差；可用固定标签、更新中心的训练恢复准确率。但任意实数中心不直接对应整数乘加，索引解码、码本和打包也有成本；本实验重构后的卷积仍以浮点执行。线性量化使用统一的仿射映射，逐输出通道缩放改善误差，适合常见 INT8 内核；代价是标定、饱和误差及低位宽精度损失。GPU 上的教学实现以浮点模拟乘加和重缩放，不能称为原生 INT8 加速。压缩率必须区别理论位数、真正打包文件大小及内存中的张量 dtype。\n\n**实验设置说明：** 为适配 8 GB 显存，batch=128；完整测试集为 10,000 张。K-means 的大张量使用等价的一维 Lloyd 更新，QAT 每 batch 更新码本，空簇保留旧中心。余弦周期按 batch 数计算，并恢复最佳模型及码本。沿用原题以测试集选择最佳 epoch/提前停止，结果有选择偏差；不是独立验证集上的无偏泛化估计。线性标定仅用训练集 1,024 张。''')

# Every run starts without any inherited example outputs.
for c in nb['cells']:
    if c['cell_type'] == 'code':
        c['outputs'] = []
        c['execution_count'] = None
        c['source'] = ''.join(c['source']).replace('############### YOUR CODE STARTS HERE ###############', '# Completed implementation').replace('############### YOUR CODE ENDS HERE #################', '# End implementation')
nb['metadata']['kernelspec'] = {'name': 'distributed-labs', 'display_name': 'Python (Distributed Labs CUDA)', 'language': 'python'}
nb['metadata'].pop('colab', None)
target = ROOT / '09024211_刘酝潇_Lab3.ipynb'
target.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
script = '# -*- coding: utf-8 -*-\n"""Full Lab3 code, exported from the completed notebook. Run from Exp3."""\n'
script += '\n\n'.join(f'# %% Course cell {i}\n' + ''.join(c['source']) for i,c in enumerate(nb['cells']) if c['cell_type'] == 'code')
(ROOT / 'lab3.py').write_text(script, encoding='utf-8')
print('Built', target.name)
