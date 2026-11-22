"""使用本机 CUDA 内核，从零顺序执行中文版；逐格保存真实输出和检查结果。"""
import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parents[1]
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def run(lab):
    folder = ROOT / ('Exp2-Pruning' if lab == 2 else 'Exp3')
    path = folder / f'09024211_刘酝潇_Lab{lab}_中文版.ipynb'
    nb = nbformat.read(path, as_version=4)
    # 新内核、无复用变量；全部单元从头运行，不跳过训练或改变实验规模。
    for cell in nb.cells:
        if cell.cell_type == 'code':
            cell.execution_count = None
            cell.outputs = []
            cell.metadata.pop('execution', None)
    started, timings = {}, []
    results = folder / 'results'
    results.mkdir(exist_ok=True)
    log = (results / 'chinese_execution.log').open('w', encoding='utf-8', buffering=1, newline='\n')

    def say(text):
        print(text, flush=True)
        log.write(text.replace('\r\n', '\n').replace('\r', '\n') + '\n')

    def before(cell, cell_index, **kwargs):
        started[cell_index] = time.perf_counter()
        say(f'实验{lab}：开始第 {cell_index} 号单元')

    def after(cell, cell_index, **kwargs):
        seconds = time.perf_counter() - started[cell_index]
        timings.append({'cell': cell_index, 'seconds': seconds,
            'execution_count': cell.execution_count,
            'errors': sum(o.output_type == 'error' for o in cell.get('outputs', []))})
        nbformat.write(nb, path)
        (results / 'chinese_cell_timings.json').write_text(json.dumps(timings, indent=2), encoding='utf-8')
        say(f'实验{lab}：完成第 {cell_index} 号单元，用时 {seconds:.2f} 秒')
        for out in cell.get('outputs', []):
            if out.output_type == 'stream' and out.name == 'stdout':
                say(out.text[-8000:])

    kernel = KernelSpecManager().get_kernel_spec('distributed-labs-cn')
    say('本机内核解释器：' + kernel.argv[0])
    began = datetime.now(timezone.utc).isoformat()
    client = NotebookClient(nb, timeout=14400, kernel_name='distributed-labs-cn',
        resources={'metadata': {'path': str(folder)}}, on_cell_execute=before, on_cell_executed=after)
    try:
        client.execute()
        cells = [c for c in nb.cells if c.cell_type == 'code']
        counts = [c.execution_count for c in cells]
        assert counts == list(range(1, len(cells)+1)), '单元没有在新内核中依次完整执行'
        assert all(o.output_type != 'error' for c in cells for o in c.get('outputs', []))
        nb.metadata['verified_run'] = {'started_utc': began, 'completed_utc': datetime.now(timezone.utc).isoformat(),
            'code_cells': len(cells), 'all_cells_completed': True, 'errors': 0,
            'kernel_python': kernel.argv[0], 'fresh_kernel': True}
        nbformat.write(nb, path)
        verify = dict(nb.metadata['verified_run'])
        verify['notebook_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        (results / 'chinese_run_verification.json').write_text(json.dumps(verify, ensure_ascii=False, indent=2), encoding='utf-8')
        say(f'实验{lab}：全部 {len(cells)} 个代码单元完整运行成功，错误数 0。')
    finally:
        nbformat.write(nb, path)
        log.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--lab', type=int, choices=[2, 3])
    args = parser.parse_args()
    for lab in ([args.lab] if args.lab else [2, 3]):
        run(lab)
