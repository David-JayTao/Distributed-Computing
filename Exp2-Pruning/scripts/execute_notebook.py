"""Execute in a fresh kernel, preserve partial outputs and per-cell timings."""
import json
import os
import time
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
os.chdir(root)
path = root / '09024211_刘酝潇_Lab2.ipynb'
nb = nbformat.read(path, as_version=4)
timings = []
started = {}


def before(cell, cell_index, **kwargs):
    started[cell_index] = time.perf_counter()
    print(f'START cell {cell_index}', flush=True)


def after(cell, cell_index, **kwargs):
    timings.append({'cell': cell_index, 'seconds': time.perf_counter() - started[cell_index]})
    nbformat.write(nb, path)
    (root / 'results/cell_timings.json').write_text(json.dumps(timings, indent=2), encoding='utf-8')
    print(f'DONE cell {cell_index}: {timings[-1]["seconds"]:.2f}s', flush=True)
    for out in cell.get('outputs', []):
        if out.get('output_type') == 'stream' and out.get('name') == 'stdout':
            print(out.get('text', '')[-6000:], flush=True)


client = NotebookClient(nb, timeout=7200, kernel_name='exp2-pruning',
                        resources={'metadata': {'path': str(root)}},
                        on_cell_execute=before, on_cell_executed=after)
try:
    client.execute()
finally:
    nbformat.write(nb, path)
