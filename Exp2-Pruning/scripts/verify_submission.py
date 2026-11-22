"""Verify the finished notebook, PDF, source data and submission archive."""
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import fitz
import nbformat

root = Path(__file__).resolve().parents[1]
name = '09024211_刘酝潇_Lab2'
notebook = root / f'{name}.ipynb'
chinese = root / f'{name}_中文版.ipynb'
if chinese.exists():
    notebook = chinese
pdf = root / 'submission' / f'{name}_Report.pdf'
archive = root / 'submission' / f'{name}.zip'
nb = nbformat.read(notebook, as_version=4)
nbformat.validate(nb)
codes = [c for c in nb.cells if c.cell_type == 'code']
assert all(c.execution_count is not None for c in codes), 'not all code cells were executed'
assert all(o.output_type != 'error' for c in codes for o in c.get('outputs', [])), 'notebook contains error output'
output_text = '\n'.join(o.get('text', '') for c in codes for o in c.get('outputs', []) if o.output_type == 'stream')
assert '* Test failed.' not in output_text
assert output_text.count('* Test passed.') + output_text.count('* 检查通过。') >= 2
assert '* Check passed. Right MACs for the pruned model.' in output_text or '* 检查通过：剪枝模型的 MACs 正确。' in output_text
assert 'assert pruned_macs == 305388064' in nb.cells[80].source
assert 'torch.testing.assert_close' in nb.cells[87].source
assert all('**回答：**' in nb.cells[i].source for i in [31, 33, 57, 59, 61, 96, 98, 102, 104])
for i in [28, 41, 44, 54, 63, 68, 93]:
    assert any('image/png' in o.get('data', {}) for o in nb.cells[i].get('outputs', [])), f'figure missing in cell {i}'
metrics = json.loads((root / 'results/metrics.json').read_text('utf-8'))
assert metrics['q2_original_mask_check'] and metrics['q3_nonzeros'] == 10
assert metrics['q6_pruned_macs_check'] == 305388064
assert len(metrics['fine_grained']['epochs']) == len(metrics['channel']['epochs']) == 5
assert len(metrics['sensitivity']['layers']) == 9
assert all(len(x) == 6 for x in metrics['sensitivity']['layers'].values())
assert abs(metrics['fine_grained']['size_ratio'] - .25) < .005
assert metrics['channel']['sorting_max_abs_logit_error'] < 1e-4
assert metrics['environment']['gpu'] == 'NVIDIA GeForce RTX 4060 Laptop GPU'
assert metrics['environment']['cuda_runtime'] is not None
original_sha = hashlib.sha256((root / 'Lab2.ipynb').read_bytes()).hexdigest()
assert original_sha == metrics['source_notebook_sha256']
doc = fitz.open(pdf)
assert 3 <= len(doc) <= 5
page_text = '\n'.join(page.get_text() for page in doc)
for s in ['刘酝潇', '09024211', '东南大学', '敏感度', '通道', '剪枝']:
    assert s in page_text, f'PDF missing expected text: {s}'
assert all(len(page.get_text().strip()) > 100 for page in doc)
with zipfile.ZipFile(archive) as z:
    assert set(z.namelist()) == {notebook.name, pdf.name}
    assert z.testzip() is None
    for f in [notebook, pdf]:
        assert hashlib.sha256(z.read(f.name)).digest() == hashlib.sha256(f.read_bytes()).digest()
results = {'notebook_code_cells': len(codes), 'executed_cells': len(codes),
           'original_notebook_sha256': original_sha, 'notebook_errors': 0,
           'question_2_original_check': True, 'question_3_nonzeros': 10,
           'question_6_macs_check': metrics['q6_pruned_macs_check'],
           'question_5_size_target_met': metrics['fine_grained']['target_size_pass'],
           'question_5_accuracy_target_met': metrics['fine_grained']['target_accuracy_pass'],
           'fine_grained_epochs': 5, 'channel_epochs': 5,
           'sensitivity_points': 54, 'sorting_max_abs_logit_error': metrics['channel']['sorting_max_abs_logit_error'],
           'pdf_pages': len(doc), 'zip_members': [notebook.name, pdf.name],
           'zip_crc_check': 'passed', 'zip_member_sha256_match': True,
           'git_changed_paths': subprocess.check_output(['git', 'status', '--short'], cwd=root, text=True, encoding='utf-8').splitlines()}
(root / 'results/verification.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(results, ensure_ascii=False, indent=2))
