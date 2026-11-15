"""Build the completed notebook without changing the teaching original."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
nb = json.loads((ROOT / 'Lab2.ipynb').read_text(encoding='utf-8'))
cells = nb['cells']


def put(i, text):
    cells[i]['source'] = text.strip().splitlines(keepends=True)


def append(i, text):
    put(i, ''.join(cells[i]['source']) + '\n' + text)


put(0, '# 实验二：神经网络模型剪枝（Lab2）\n刘酝潇 · 09024211 · 东南大学\n\n基于 MIT 6.5940 EfficientML.ai Lab 1 Pruning，保留原实验题目及检查。')
put(1, 'Windows 原生 CUDA 实验。请使用本目录 .venv 的 exp2-pruning 内核，从上到下运行。首次运行下载可信来源模型和 CIFAR-10。实验数据写入 results/，图表写入 report/figures/。')
put(2, '本课程统一使用 Lab2 命名。运行与复现方法见 README.md；本 Notebook 包含全部算法，无需导入本地辅助脚本。')
put(7, '''import sys, pathlib, json, platform, hashlib, csv, os
from datetime import datetime, timezone
from importlib.metadata import version
ROOT = pathlib.Path.cwd()
if not (ROOT / 'Lab2.ipynb').exists() and (ROOT / 'Exp2-Pruning').exists():
    ROOT = ROOT / 'Exp2-Pruning'
os.chdir(ROOT)
for folder in ['results', 'checkpoints', 'report/figures']:
    pathlib.Path(folder).mkdir(parents=True, exist_ok=True)
metrics = {'student': {'name': '刘酝潇', 'id': '09024211', 'school': '东南大学'},
           'seed': 0, 'started_utc': datetime.now(timezone.utc).isoformat(),
           'source_notebook_sha256': hashlib.sha256(pathlib.Path('Lab2.ipynb').read_bytes()).hexdigest()}
def save_metrics():
    pathlib.Path('results/metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
print('Python:', sys.executable)
print('Dependencies:', {x: version(x) for x in ['torch', 'torchvision', 'torchprofile', 'nbclient']})''')
append(8, '''
torch.set_num_threads(4)
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
metrics['environment'] = {'os': platform.platform(), 'python': sys.version,
    'executable': sys.executable, 'torch': torch.__version__, 'torchvision': version('torchvision'),
    'cuda_runtime': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
    'gpu_memory_bytes': torch.cuda.get_device_properties(0).total_memory,
    'cpu': platform.processor(), 'cpu_threads': torch.get_num_threads(),
    'cudnn_benchmark': True, 'tf32': False, 'batch_size': 128, 'num_workers': 0}
print(json.dumps(metrics['environment'], indent=2, ensure_ascii=False))
save_metrics()
_show = plt.show
_figure_index = 0
def save_and_show(*args, **kwargs):
    global _figure_index
    for fig_num in plt.get_fignums():
        plt.figure(fig_num).savefig(f'report/figures/figure_{_figure_index:02d}.png', dpi=170, bbox_inches='tight')
        _figure_index += 1
    _show(*args, **kwargs)
    plt.close('all')
plt.show = save_and_show''')
append(9, 'torch.cuda.manual_seed_all(0)\nexperiment_start = time.perf_counter()')
put(10, '''def download_url(url, model_dir='checkpoints', overwrite=False):
    from urllib.request import urlopen, Request
    target = pathlib.Path(model_dir) / url.rsplit('/', 1)[-1]
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or overwrite:
        temp = target.with_suffix(target.suffix + '.part')
        print('Downloading with verified TLS:', url, flush=True)
        with urlopen(Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=120) as src, temp.open('wb') as dst:
            import shutil
            shutil.copyfileobj(src, dst)
        temp.replace(target)
    return str(target)''')
put(12, '''def train(model, dataloader, criterion, optimizer, scheduler, callbacks=None):
    model.train()
    loss_sum = 0.0
    n = 0
    for inputs, targets in tqdm(dataloader, desc='train', leave=False):
        inputs = inputs.cuda(non_blocking=True)
        targets = targets.cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if callbacks:
            for callback in callbacks:
                callback()
        loss_sum += loss.item() * targets.size(0)
        n += targets.size(0)
    return loss_sum / n''')
put(19, '''checkpoint_url = 'https://hanlab18.mit.edu/files/course/labs/vgg.cifar.pretrained.pth'
checkpoint_path = download_url(checkpoint_url)
checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
model = VGG().cuda()
model.load_state_dict(checkpoint['state_dict'])
recover_model = lambda: model.load_state_dict(checkpoint['state_dict'])
metrics['checkpoint'] = {'url': checkpoint_url, 'sha256': hashlib.sha256(pathlib.Path(checkpoint_path).read_bytes()).hexdigest()}
print('Loaded:', checkpoint_url)
save_metrics()''')
put(20, ''.join(cells[20]['source']).replace('batch_size=512', 'batch_size=128'))
append(23, '''
metrics['dense'] = {'accuracy': dense_model_accuracy, 'parameters': int(get_num_parameters(model)),
    'size_mib': float(dense_model_size / MiB)}
save_metrics()''')
append(28, '''
metrics['weight_distribution'] = {name: {'mean': float(p.mean()), 'std': float(p.std()),
    'fraction_abs_below_0_01': float((p.abs() < 0.01).float().mean()), 'parameters': p.numel()}
    for name, p in model.named_parameters() if p.dim() > 1}
save_metrics()''')
put(39, '''@torch.no_grad()
def fine_grained_prune(tensor: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Magnitude pruning; exact rounded mask count, stable handling of ties.

    Existing zeros cannot be made nonzero, so an already sparser tensor remains
    at least as sparse as requested. Mask count and actual zero count differ then.
    """
    if not math.isfinite(sparsity):
        raise ValueError('sparsity must be finite')
    sparsity = min(max(0.0, sparsity), 1.0)
    n = tensor.numel()
    k = round(n * sparsity)
    if k == 0:
        return torch.ones_like(tensor)
    if k == n:
        tensor.zero_()
        return torch.zeros_like(tensor)
    importance = tensor.detach().abs()
    threshold = importance.flatten().kthvalue(k).values
    mask = importance > threshold
    # Keep exactly n-k entries if several weights equal the threshold.
    ties = (importance.flatten() == threshold).nonzero().flatten()
    n_extra = n - k - int(mask.sum())
    if n_extra:
        mask.flatten()[ties[:n_extra]] = True
    mask = mask.to(dtype=tensor.dtype)
    tensor.mul_(mask)
    return mask''')
append(41, '''
expected_mask = test_fine_grained_prune.__defaults__[1]
test_tensor = test_fine_grained_prune.__defaults__[0].clone()
assert torch.equal(fine_grained_prune(test_tensor, 0.75).bool(), expected_mask)
for dev in ['cpu', 'cuda']:
    for dtype in [torch.float32, torch.float64]:
        for s in [0.0, 0.001, 0.5, 0.999, 1.0]:
            t = torch.ones(10, device=dev, dtype=dtype)
            m = fine_grained_prune(t, s)
            assert m.dtype == dtype and m.device == t.device
            assert int(m.count_nonzero()) == 10 - round(10 * s)
assert fine_grained_prune(torch.empty(0), 0.5).numel() == 0
metrics['q2_original_mask_check'] = True
save_metrics()''')
put(44, '''target_sparsity = 0.6  # 25 elements: 15 zeros, 10 nonzeros
test_fine_grained_prune(target_sparsity=target_sparsity, target_nonzeros=10)
t = test_fine_grained_prune.__defaults__[0].clone()
mask = fine_grained_prune(t, target_sparsity)
assert int(t.count_nonzero()) == int(mask.count_nonzero()) == 10
metrics['q3_nonzeros'] = int(t.count_nonzero())
save_metrics()''')
append(53, '''
names = [name for name, p in model.named_parameters() if p.dim() > 1]
metrics['sensitivity'] = {'sparsities': sparsities.tolist(), 'layers': dict(zip(names, accuracies))}
with open('results/sensitivity.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f); writer.writerow(['layer', 'sparsity', 'accuracy'])
    for name, curve in zip(names, accuracies):
        writer.writerows((name, float(s), a) for s, a in zip(sparsities, curve))
save_metrics()''')
# Display all measured accuracy values, rather than cropping severe drops at 80%.
put(54, ''.join(cells[54]['source']).replace('ax.set_ylim(80, 95)', 'ax.set_ylim(0, 100)').replace("f'{lower_bound_accuracy / dense_model_accuracy * 100:.0f}% of dense model accuracy'", "f'reference: {lower_bound_accuracy:.2f}%'"))
put(66, '''recover_model()
# Choose a scan-derived per-layer profile, then calibrate the large-layer budget
# to 25% total effective FP32 size including unpruned BN and biases.
names = [name for name, p in model.named_parameters() if p.dim() > 1]
params = dict(model.named_parameters())
sparsity_dict = {}
for name, curve in zip(names, accuracies):
    acceptable = [float(s) for s, a in zip(sparsities, curve) if a >= dense_model_accuracy - 0.8]
    sparsity_dict[name] = max(acceptable, default=0.2)
sparsity_dict['backbone.conv0.weight'] = min(sparsity_dict['backbone.conv0.weight'], 0.3)
sparsity_dict['classifier.weight'] = min(sparsity_dict['classifier.weight'], 0.3)
fixed = ['backbone.conv0.weight', 'classifier.weight']
adjustable = [name for name in names if name not in fixed]
unpruned = sum(p.numel() for name, p in params.items() if name not in names)
target_nonzeros = round(int(get_num_parameters(model)) * 0.25)
lo, hi = -1.0, 1.0
for _ in range(70):
    shift = (lo + hi) / 2
    candidate = {name: (min(0.95, max(0.05, s + shift)) if name in adjustable else s)
                 for name, s in sparsity_dict.items()}
    remaining = unpruned + sum(p.numel() - round(p.numel() * candidate[name])
                              for name, p in params.items() if name in names)
    if remaining > target_nonzeros:
        lo = shift
    else:
        hi = shift
sparsity_dict = candidate
print('Scan-derived calibrated sparsities:', sparsity_dict)
metrics['fine_grained'] = {'sparsity_dict': sparsity_dict, 'selection': 'scan loss <=0.8 percentage points; protect first conv/classifier; additive budget calibration', 'epochs': []}
save_metrics()''')
append(68, '''
metrics['fine_grained'].update({'accuracy_before_finetune': sparse_model_accuracy,
    'size_ratio': float(sparse_model_size / dense_model_size), 'size_mib': float(sparse_model_size / MiB)})
save_metrics()''')
put(71, '''num_finetune_epochs = 5
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, num_finetune_epochs * len(dataloader['train']))
criterion = nn.CrossEntropyLoss()
best_sparse_model_checkpoint = {}
best_accuracy = 0
for epoch in range(num_finetune_epochs):
    epoch_start = time.perf_counter()
    loss = train(model, dataloader['train'], criterion, optimizer, scheduler,
                 callbacks=[lambda: pruner.apply(model)])
    accuracy = evaluate(model, dataloader['test'])
    elapsed = time.perf_counter() - epoch_start
    if accuracy > best_accuracy:
        best_sparse_model_checkpoint['state_dict'] = copy.deepcopy(model.state_dict())
        best_accuracy = accuracy
    metrics['fine_grained']['epochs'].append({'epoch': epoch+1, 'loss': loss, 'accuracy': accuracy, 'seconds': elapsed})
    save_metrics()
    print(f'Epoch {epoch+1}: loss={loss:.4f}, accuracy={accuracy:.2f}%, best={best_accuracy:.2f}%, seconds={elapsed:.1f}', flush=True)''')
append(73, '''
fine_grained_model = copy.deepcopy(model)
torch.save(model.state_dict(), 'checkpoints/fine_grained_best.pth')
metrics['fine_grained'].update({'accuracy': sparse_model_accuracy,
    'nonzero_parameters': int(get_num_parameters(model, True)), 'size_mib': float(sparse_model_size / MiB),
    'size_ratio': float(sparse_model_size / dense_model_size),
    'disk_bytes': pathlib.Path('checkpoints/fine_grained_best.pth').stat().st_size,
    'target_accuracy_pass': sparse_model_accuracy > 92.5,
    'target_size_pass': abs(float(sparse_model_size / dense_model_size) - 0.25) < 0.005})
save_metrics()''')
s = ''.join(cells[78]['source']).replace('return int(round(0))', "if channels <= 0 or not 0 <= prune_ratio <= 1:\n        raise ValueError('invalid channels or ratio')\n    return max(1, int(round(channels * (1 - prune_ratio))))")
s = s.replace('next_conv.weight.set_(0)', '''next_conv.weight.set_(next_conv.weight.detach()[:, :n_keep].contiguous())
        prev_conv.out_channels = n_keep
        prev_bn.num_features = n_keep
        next_conv.in_channels = n_keep''')
put(78, s)
append(80, "metrics['q6_pruned_macs_check'] = int(pruned_macs)\nsave_metrics()")
append(82, "metrics['channel'] = {'unsorted_accuracy': pruned_model_accuracy, 'prune_ratio': 0.3, 'epochs': []}\nsave_metrics()")
s = ''.join(cells[85]['source']).replace('importance = 0', 'importance = torch.linalg.vector_norm(channel_weight)')
s = s.replace('next_conv.weight.copy_(0)', 'next_conv.weight.copy_(torch.index_select(next_conv.weight.detach(), 1, sort_idx))')
put(85, s)
append(87, '''
model.eval(); sorted_model.eval()
equivalence_input = torch.randn(16, 3, 32, 32, device='cuda')
with torch.inference_mode():
    ref_logits = model(equivalence_input)
    sort_logits = sorted_model(equivalence_input)
torch.testing.assert_close(ref_logits, sort_logits, rtol=1e-4, atol=1e-4)
metrics['channel']['sorting_max_abs_logit_error'] = float((ref_logits - sort_logits).abs().max())
metrics['channel']['sorted_dense_accuracy'] = sorted_model_accuracy
print('Sorting max absolute logit error:', metrics['channel']['sorting_max_abs_logit_error'])
save_metrics()''')
append(89, "metrics['channel']['sorted_pruned_accuracy'] = pruned_model_accuracy\nsave_metrics()")
put(91, '''num_finetune_epochs = 5
optimizer = torch.optim.SGD(pruned_model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, num_finetune_epochs * len(dataloader['train']))
criterion = nn.CrossEntropyLoss()
best_accuracy = 0
best_channel_state = None
for epoch in range(num_finetune_epochs):
    epoch_start = time.perf_counter()
    loss = train(pruned_model, dataloader['train'], criterion, optimizer, scheduler)
    accuracy = evaluate(pruned_model, dataloader['test'])
    elapsed = time.perf_counter() - epoch_start
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_channel_state = copy.deepcopy(pruned_model.state_dict())
    metrics['channel']['epochs'].append({'epoch': epoch+1, 'loss': loss, 'accuracy': accuracy, 'seconds': elapsed})
    save_metrics()
    print(f'Epoch {epoch+1}: loss={loss:.4f}, accuracy={accuracy:.2f}%, best={best_accuracy:.2f}%, seconds={elapsed:.1f}', flush=True)
pruned_model.load_state_dict(best_channel_state)
metrics['channel']['accuracy'] = evaluate(pruned_model, dataloader['test'])
torch.save(pruned_model.state_dict(), 'checkpoints/channel_best.pth')
metrics['channel']['disk_bytes'] = pathlib.Path('checkpoints/channel_best.pth').stat().st_size
save_metrics()''')
put(93, '''@torch.no_grad()
def measure_latency(model, dummy_input, n_warmup=20, n_test=100):
    model.eval()
    for _ in range(n_warmup):
        model(dummy_input)
    t1 = time.perf_counter()
    for _ in range(n_test):
        model(dummy_input)
    return (time.perf_counter() - t1) / n_test

# Original CPU batch=1 experiment; three independent repetitions for variability.
dummy_input = torch.randn(1, 3, 32, 32)
cpu_models = {'dense': copy.deepcopy(model).cpu(),
              'fine_grained': copy.deepcopy(fine_grained_model).cpu(),
              'channel': copy.deepcopy(pruned_model).cpu()}
metrics['latency_protocol'] = {'device': 'CPU', 'shape': [1, 3, 32, 32],
    'threads': torch.get_num_threads(), 'warmup': 20, 'tests': 100, 'repetitions': 3,
    'timer': 'time.perf_counter', 'statistic': 'median of 3 means', 'dtype': 'float32'}
for name, m in cpu_models.items():
    samples = [measure_latency(m, dummy_input) * 1000 for _ in range(3)]
    metrics[name].update({'parameters': int(get_num_parameters(m)),
        'size_mib_dense_storage': float(get_model_size(m) / MiB),
        'macs': int(get_model_macs(m, dummy_input)),
        'cpu_latency_ms': float(np.median(samples)), 'cpu_latency_samples_ms': samples})
print('Model           Accuracy   Params      FP32 MiB  MACs       CPU ms')
for name in cpu_models:
    r = metrics[name]
    print(f"{name:15s} {r['accuracy']:8.2f} {r['parameters']:10d} {r['size_mib_dense_storage']:9.3f} {r['macs']:10d} {r['cpu_latency_ms']:9.3f}")
original_macs = metrics['dense']['macs']; pruned_macs = metrics['channel']['macs']
original_param = metrics['dense']['parameters']; pruned_param = metrics['channel']['parameters']
original_latency = metrics['dense']['cpu_latency_ms'] / 1000
pruned_latency = metrics['channel']['cpu_latency_ms'] / 1000
metrics['channel'].update({'macs_reduction': 1-pruned_macs/original_macs,
    'parameters_reduction': 1-pruned_param/original_param,
    'latency_reduction': 1-pruned_latency/original_latency,
    'cpu_speedup': original_latency/pruned_latency})
metrics['total_seconds'] = time.perf_counter() - experiment_start
metrics['peak_gpu_memory_bytes'] = torch.cuda.max_memory_allocated()
save_metrics()
with open('results/comparison.csv', 'w', newline='', encoding='utf-8') as f:
    keys = ['model', 'accuracy', 'parameters', 'size_mib_dense_storage', 'macs', 'cpu_latency_ms']
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
    for name in cpu_models:
        w.writerow({'model': name, **{k: metrics[name][k] for k in keys[1:]}})
fig, axes = plt.subplots(1, 2, figsize=(9, 3))
for name in ['fine_grained', 'channel']:
    h = metrics[name]['epochs']
    axes[0].plot([x['epoch'] for x in h], [x['accuracy'] for x in h], marker='o', label=name)
axes[0].axhline(dense_model_accuracy, ls='--', color='grey', label='dense')
axes[0].set(xlabel='Epoch', ylabel='Test accuracy (%)'); axes[0].legend(); axes[0].grid(alpha=.3)
axes[1].bar(list(cpu_models), [metrics[n]['cpu_latency_ms'] for n in cpu_models])
axes[1].set(ylabel='CPU latency (ms), batch=1'); axes[1].tick_params(axis='x', rotation=15)
fig.tight_layout(); plt.show()
print('Channel reductions / speedup:', metrics['channel'])''')
for c in cells:
    if c['cell_type'] == 'code':
        c['execution_count'] = None
        c['outputs'] = []
nb['metadata']['kernelspec'] = {'display_name': 'Python (Exp2 Pruning CUDA)', 'language': 'python', 'name': 'exp2-pruning'}
nb['metadata']['language_info'] = {'name': 'python', 'version': '3.11.15'}
out = ROOT / '09024211_刘酝潇_Lab2.ipynb'
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
print(out)
