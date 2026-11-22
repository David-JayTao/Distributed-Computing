"""独立后台完整流程，持久记录退出状态，避免终端连接中断丢失运行情况。"""
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from run_chinese_notebooks import run
from finalize_chinese_delivery import main

root = Path(__file__).resolve().parents[1]
runtime = root / '.local-run'
runtime.mkdir(exist_ok=True)
state = {'pid': os.getpid(), 'python': sys.executable, 'status': 'running',
    'started_utc': datetime.now(timezone.utc).isoformat()}


def save():
    (runtime / 'state.json').write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')


save()
try:
    for lab in [2, 3]:
        state['stage'] = f'lab{lab}'
        save()
        run(lab)
    state['stage'] = 'reports_and_packages'
    save()
    main()
    state.update({'status': 'complete', 'completed_utc': datetime.now(timezone.utc).isoformat()})
    save()
except BaseException as exc:
    state.update({'status': 'failed', 'error': repr(exc), 'completed_utc': datetime.now(timezone.utc).isoformat()})
    save()
    traceback.print_exc()
    raise
