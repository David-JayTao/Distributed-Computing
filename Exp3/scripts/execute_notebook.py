"""Execute with a fresh registered kernel; save each completed cell and timings."""
import json
import os
import time
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
os.chdir(root)
path = root / '09024211_刘酝潇_Lab3.ipynb'
chinese = root / '09024211_刘酝潇_Lab3_中文版.ipynb'
if chinese.exists():
    path = chinese
nb = nbformat.read(path, as_version=4)
timings, started = [], {}
log = (root / 'results/execution.log').open('w', encoding='utf-8', buffering=1)


def say(s):
    print(s, flush=True)
    log.write(s + '\n')


def before(cell, cell_index, **kwargs):
    started[cell_index] = time.perf_counter()
    say(f'START cell {cell_index}')


def after(cell, cell_index, **kwargs):
    timings.append({'cell': cell_index, 'seconds': time.perf_counter() - started[cell_index]})
    nbformat.write(nb, path)
    (root / 'results/cell_timings.json').write_text(json.dumps(timings, indent=2), encoding='utf-8')
    say(f'DONE cell {cell_index}: {timings[-1]["seconds"]:.2f}s')
    for out in cell.get('outputs', []):
        if out.get('output_type') == 'stream' and out.get('name') == 'stdout':
            say(out.get('text', '')[-6000:])


client = NotebookClient(nb, timeout=14400, kernel_name=nb.metadata.kernelspec.name,
    resources={'metadata': {'path': str(root)}}, on_cell_execute=before, on_cell_executed=after)
try:
    client.execute()
    say('ALL CELLS COMPLETED')
finally:
    nbformat.write(nb, path)
    log.close()
