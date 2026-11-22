"""Package all experiment sources and evidence with a SHA256 manifest."""
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
name = '09024211_刘酝潇_实验三'
submission = ROOT / 'submission'
pdf = submission / (name + '报告.pdf')
assert pdf.is_file(), pdf
notebook_name = '09024211_刘酝潇_Lab3_中文版.ipynb' if (ROOT / '09024211_刘酝潇_Lab3_中文版.ipynb').exists() else '09024211_刘酝潇_Lab3.ipynb'
nb = json.loads((ROOT / notebook_name).read_text(encoding='utf-8'))
cells = [c for c in nb['cells'] if c['cell_type'] == 'code']
assert all(c['execution_count'] is not None for c in cells)
assert not any(o['output_type'] == 'error' for c in cells for o in c.get('outputs', []))
if '_中文版' in notebook_name:
    assert nb['metadata']['verified_run']['all_cells_completed']
else:
    assert 'ALL CELLS COMPLETED' in (ROOT / 'results/execution.log').read_text(encoding='utf-8')
assert json.loads((ROOT / 'results/verification.json').read_text())['all_passed']
files = [ROOT / f for f in ['.gitignore', 'Lab3.ipynb', notebook_name, 'lab3.py', 'README.md', 'requirements.txt']]
if (ROOT / 'lab3_中文版.py').exists():
    files.append(ROOT / 'lab3_中文版.py')
for dirname, allowed in [('scripts', {'.py'}), ('report', {'.tex', '.pdf'}), ('results', {'.json', '.csv', '.log'})]:
    files.extend(p for p in (ROOT / dirname).rglob('*') if p.is_file()
        and p.suffix in allowed and '__pycache__' not in p.parts and 'preview' not in p.parts
        and p.name != 'submission_manifest.json')
files.append(pdf)
manifest = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
(ROOT / 'results/submission_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
files.append(ROOT / 'results/submission_manifest.json')
target = submission / (name + '.zip')
with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for p in sorted(set(files)):
        z.write(p, name + '/' + p.relative_to(ROOT).as_posix())
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    for relative, digest in manifest.items():
        assert hashlib.sha256(z.read(name + '/' + relative)).hexdigest() == digest
    assert not any('/checkpoints/' in n or '/.venv/' in n or '/data/' in n for n in z.namelist())
print(json.dumps({'zip': str(target), 'files': len(set(files)), 'bytes': target.stat().st_size,
    'executed_code_cells': len(cells), 'sha256_verified': True}, ensure_ascii=False, indent=2))
