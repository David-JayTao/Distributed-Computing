"""核验中文 Notebook，按同批指标生成报告，打包可直接提交的四个文件。"""
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
import ast
import nbformat
from build_chinese_notebooks import computational_ast, strip_presentation

ROOT = Path(__file__).resolve().parents[1]


def refresh_readmes():
    """入口说明与最近一次完整实测同步，避免沿用旧报告数值。"""
    p2 = ROOT / 'Exp2-Pruning/README.md'
    m2 = json.loads((p2.parent / 'results/metrics.json').read_text(encoding='utf-8'))
    d, f, c = [m2[k] for k in ['dense', 'fine_grained', 'channel']]
    text = p2.read_text(encoding='utf-8')
    text = text.replace('Python (Exp2 Pruning CUDA)', '分布式实验（本机 Python 3.11 · CUDA）')
    text = text.replace('选择 `exp2-pruning`', '选择 `distributed-labs-cn`')
    text = text.replace('`09024211_刘酝潇_Lab2.ipynb`：含完整代码、问答、运行输出。',
        '`09024211_刘酝潇_Lab2_中文版.ipynb`：当前提交版，含完整中文说明、代码、问答与真实输出；原完成版供对照。')
    lines = ['## 本次关键结果', '', '| 模型 | 测试准确率 | 参数量 | MACs | CPU 延迟 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for title, r in [('稠密', d), ('细粒度微调', f), ('通道微调', c)]:
        lines.append(f'| {title} | {r["accuracy"]:.2f}% | {r["parameters"]:,} | {r["macs"]:,} | {r["cpu_latency_ms"]:.3f} ms |')
    lines += ['', f'细粒度非零权重的理论有效大小为原模型的 {f["size_ratio"]:.3%}，实际稠密 checkpoint 为 {f["disk_bytes"]/2**20:.3f} MiB；二者不能混同。通道模型本次 CPU 加速 {c["cpu_speedup"]:.2f} 倍。',
        '测试使用 FP32、batch=1、4 线程，每组 20 次预热、100 次计时，三组均值取中位数。指标来自本次中文版的完整运行，详见 results/metrics.json。测试集复用于敏感度和最佳 Epoch 选择，存在选择偏差。', '']
    text = re.sub(r'## 本次关键结果\n.*?(?=## 文件)', '\n'.join(lines)+'\n', text, flags=re.S)
    p2.write_text(text, encoding='utf-8', newline='\n')
    p3 = ROOT / 'Exp3/README.md'
    m3 = json.loads((p3.parent / 'results/metrics.json').read_text(encoding='utf-8'))
    base = m3['fp32']['accuracy']
    text = p3.read_text(encoding='utf-8').replace('Python (Distributed Labs CUDA)', '分布式实验（本机 Python 3.11 · CUDA）')
    lines = ['本次完整 10,000 张测试图片的结果如下；百分点以 FP32 为参照。', '',
        '| 模型 | 量化后准确率 | 微调后最佳准确率 | 下降/百分点 |', '| --- | ---: | ---: | ---: |',
        f'| FP32 | {base:.2f}% | {base:.2f}% | 0.00 |']
    for b in [8, 4, 2]:
        q = m3['qat'][str(b)]
        n = len(q['history'])
        status = f'{n} 轮微调' if n else '无需训练'
        lines.append(f'| {b}-bit K-means | {q["initial_accuracy"]:.2f}% | {q["best_accuracy"]:.2f}%（{status}） | {base-q["best_accuracy"]:.2f} |')
    i8 = m3['linear_int8']['accuracy']
    lines += [f'| 线性 INT8 | {i8:.2f}% | {i8:.2f}%（无需训练） | {base-i8:.2f} |', '',
        '独立数值和打包验证共 14 组通过。逐轮指标与文件大小见 results/；PDF 中附完整实验代码。2-bit 的阈值是否达到，以本次指标和报告为准。', '']
    text = re.sub(r'本次完整 10,000 张测试图片的结果如下.*?(?=大层 K-means)', '\n'.join(lines)+'\n', text, flags=re.S)
    p3.write_text(text, encoding='utf-8', newline='\n')


def checked_run(args, cwd=ROOT):
    print('执行：' + ' '.join(map(str, args)), flush=True)
    result = subprocess.run(list(map(str, args)), cwd=cwd)
    if result.returncode:
        raise RuntimeError(f'命令失败，退出码 {result.returncode}')


def notebook_check(lab, update=True):
    folder = ROOT / ('Exp2-Pruning' if lab == 2 else 'Exp3')
    path = folder / f'09024211_刘酝潇_Lab{lab}_中文版.ipynb'
    original = folder / f'09024211_刘酝潇_Lab{lab}.ipynb'
    nb = nbformat.read(path, as_version=4)
    reference = nbformat.read(original, as_version=4)
    nbformat.validate(nb)
    assert len(nb.cells) == len(reference.cells), '单元数量变化'
    cells = [c for c in nb.cells if c.cell_type == 'code']
    counts = [c.execution_count for c in cells]
    assert counts and all(isinstance(c, int) for c in counts), f'实验{lab}存在未运行单元'
    assert counts == list(range(counts[0], counts[0]+len(cells))), '单元不是连续顺序运行'
    assert all(o.output_type != 'error' for c in cells for o in c.get('outputs', [])), '存在运行错误'
    for i, (a, b) in enumerate(zip(reference.cells, nb.cells)):
        assert a.cell_type == b.cell_type
        if a.cell_type == 'code':
            assert computational_ast(a.source) == computational_ast(b.source), f'第{i}单元计算结构不一致'
            # 数据字典键与索引不能因为中文化而变化。
            def keys(source):
                tree = ast.parse(strip_presentation(source))
                return [ast.dump(n.slice, include_attributes=False) for n in ast.walk(tree)
                    if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str)]
            assert keys(a.source) == keys(b.source), f'第{i}单元数据键改变'
    metrics = json.loads((folder / 'results/metrics.json').read_text(encoding='utf-8'))
    output = '\n'.join(o.get('text', '') for c in cells for o in c.get('outputs', []) if o.output_type == 'stream')
    values = [metrics[k]['accuracy'] for k in ['dense', 'fine_grained', 'channel']] if lab == 2 else [metrics['fp32']['accuracy'], metrics['linear_int8']['accuracy']]
    assert all(f'{v:.2f}%' in output for v in values), 'Notebook 输出与指标不一致'
    if update:
        verified = dict(nb.metadata.get('verified_run', {}))
        verified.update({'all_cells_completed': True, 'code_cells': len(cells), 'errors': 0,
            'delivery_checked_utc': datetime.now(timezone.utc).isoformat()})
        nb.metadata['verified_run'] = verified
        nbformat.write(nb, path)
    record = {'lab': lab, 'notebook': path.name, 'code_cells': len(cells), 'errors': 0,
        'all_cells_in_order': True, 'computational_ast_preserved': True,
        'data_keys_preserved': True, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (folder / 'results/chinese_delivery_verification.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    return path, record


def zip_verified(target, members):
    """members 为 ZIP 内路径到真实文件的映射，不制造重复嵌套目录。"""
    target.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for relative, path in members.items():
            z.write(path, relative)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == set(members)
        for relative, path in members.items():
            assert hashlib.sha256(z.read(relative)).digest() == hashlib.sha256(path.read_bytes()).digest()
    print('已核验提交包：', target, flush=True)


def main():
    # 在改写报告前，先确认两个 Notebook 都已真实、完整运行。
    for lab in [2, 3]:
        notebook_check(lab)
    lab2 = ROOT / 'Exp2-Pruning'
    checked_run([sys.executable, lab2 / 'scripts/report_figures.py'])
    checked_run([sys.executable, lab2 / 'scripts/finalize_artifacts.py', '--notebook', '09024211_刘酝潇_Lab2_中文版.ipynb'])
    tex2 = lab2 / 'report/09024211_刘酝潇_Lab2_Report.tex'
    for _ in range(2):
        log = subprocess.run(['xelatex', '-interaction=nonstopmode', '-halt-on-error', tex2.name], cwd=tex2.parent,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if log.returncode:
            print(log.stdout.decode('utf-8', errors='replace')[-6000:])
            raise RuntimeError('实验二报告编译失败')
    pdf2 = lab2 / 'submission/09024211_刘酝潇_Lab2_Report.pdf'
    tex2.with_suffix('.pdf').replace(pdf2)
    checked_run([sys.executable, ROOT / 'Exp3/scripts/verify_experiment.py'])
    checked_run([sys.executable, ROOT / 'Exp3/scripts/build_report.py'])
    pdf3 = ROOT / 'Exp3/submission/09024211_刘酝潇_实验三报告.pdf'
    notebook2, check2 = notebook_check(2)
    notebook3, check3 = notebook_check(3)
    refresh_readmes()
    zip_verified(lab2 / 'submission/09024211_刘酝潇_Lab2.zip', {notebook2.name: notebook2, pdf2.name: pdf2})
    checked_run([sys.executable, lab2 / 'scripts/verify_submission.py'])
    zip_verified(ROOT / 'Exp3/submission/09024211_刘酝潇_Lab3_中文版.zip', {notebook3.name: notebook3, pdf3.name: pdf3})
    checked_run([sys.executable, ROOT / 'Exp3/scripts/package_submission.py'])
    combined = ROOT / 'submission/09024211_刘酝潇_实验二三_中文版.zip'
    files = {f'实验二/{notebook2.name}': notebook2, f'实验二/{pdf2.name}': pdf2,
        f'实验三/{notebook3.name}': notebook3, f'实验三/{pdf3.name}': pdf3}
    zip_verified(combined, files)
    final = {'notebooks': [check2, check3], 'submission': str(combined),
        'members_sha256': {name: hashlib.sha256(p.read_bytes()).hexdigest() for name, p in files.items()},
        'checked_utc': datetime.now(timezone.utc).isoformat()}
    (ROOT / 'submission/交付检查.json').write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding='utf-8')
    print('两个中文版及对应报告、提交包已全部更新。', flush=True)


if __name__ == '__main__':
    main()
