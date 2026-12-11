"""Record launch/finish wall time and reproducibility metadata, including failures."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
operation, path = sys.argv[1], Path(sys.argv[2])
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
if operation == 'start':
    mode, task, warmup, iterations = sys.argv[3:]
    keys = ('CUDA_VISIBLE_DEVICES', 'NVIDIA_TF32_OVERRIDE', 'MCDNN_TF32_OVERRIDE',
            'FLAGS_cublas_allow_tf32', 'FLAGS_cudnn_allow_tf32', 'FLAGS_cudnn_deterministic',
            'FLAGS_cinn_compile_thread_num', 'FLAGS_deny_cinn_ops', 'OMP_NUM_THREADS',
            'FLAGS_cudnn_exhaustive_search', 'FLAGS_cinn_enable_grid_reduce', 'YOLO11_BN_FORWARD_BLACKLIST')
    result = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True, capture_output=True)
    record = {'started_utc': now, 'mode': mode, 'task': task, 'warmup': int(warmup),
              'iterations': int(iterations), 'repository_commit': result.stdout.strip() or None,
              'python': sys.executable, 'environment': {key: os.environ.get(key) for key in keys},
              'script_sha256': {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                                for name in ('run_model_common.sh', 'run_model.py', 'prepare_assets.py',
                                             'run_metadata.py', 'compare.py', 'patches/standalone-import.patch')}}
else:
    record = json.loads(path.read_text())
    record.update(finished_utc=now, exit_code=int(sys.argv[3]))
    record['wall_seconds'] = (datetime.datetime.fromisoformat(now) -
                              datetime.datetime.fromisoformat(record['started_utc'])).total_seconds()
path.write_text(json.dumps(record, indent=2) + '\n')
