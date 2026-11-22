"""Generate legible report charts solely from the recorded experiment data."""
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

root = Path(__file__).resolve().parents[1]
metrics = json.loads((root / 'results/metrics.json').read_text('utf-8'))
state = torch.load(root / 'checkpoints/vgg.cifar.pretrained.pth', map_location='cpu', weights_only=True)['state_dict']
out = root / 'report/figures'
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
    'font.sans-serif': ['Microsoft YaHei', 'DejaVu Sans'], 'axes.unicode_minus': False})
fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.8))
for ax, key in zip(axes, ['backbone.conv0.weight', 'backbone.conv4.weight', 'backbone.conv7.weight', 'classifier.weight']):
    values = state[key].numpy().ravel()
    ax.hist(values, bins=100, density=True, color='#245a81', alpha=.85)
    ax.set_title(key.replace('backbone.', '').replace('.weight', ''), fontsize=10)
    ax.set_xlabel('权重')
    ax.grid(axis='y', alpha=.2)
axes[0].set_ylabel('概率密度')
fig.tight_layout()
fig.savefig(out / 'report_weights.png', dpi=200, bbox_inches='tight')
plt.close(fig)

fig, ax = plt.subplots(figsize=(8.2, 3.6))
scan = metrics['sensitivity']
for i in [0, 3, 4, 7]:
    name = f'backbone.conv{i}.weight'
    ax.plot(scan['sparsities'], scan['layers'][name], marker='o', lw=1.8, label=f'conv{i}')
ax.axhline(metrics['dense']['accuracy'], color='0.4', linestyle='--', label='稠密基线')
ax.set(xlabel='单层稀疏度', ylabel='测试准确率（%）', ylim=(0, 100), xticks=scan['sparsities'])
ax.grid(alpha=.25)
ax.legend(ncol=3, frameon=False, loc='lower left')
fig.tight_layout()
fig.savefig(out / 'report_sensitivity.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print('Report figures written')
