#!/usr/bin/env python
"""Record each rerun's actual UTC interval and local dependency fingerprints."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def git(repo, *args):
    r = subprocess.run(['git', '-C', str(repo), *args], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def fingerprint(repo):
    commit = git(repo, 'rev-parse', 'HEAD')
    diff = git(repo, 'diff', 'HEAD', '--')
    return {
        'path': str(repo),
        'commit': commit.decode().strip() if commit else None,
        'tracked_diff_sha256': hashlib.sha256(diff).hexdigest() if diff is not None else None,
    }


p = argparse.ArgumentParser()
p.add_argument('stage', choices=['start', 'finish'])
p.add_argument('--output', type=Path, required=True)
p.add_argument('--rc', type=int)
a = p.parse_args()
if a.stage == 'finish':
    if a.rc is None:
        p.error('--rc is required for finish')
    record = json.loads(a.output.read_text())
    end = dt.datetime.now(dt.timezone.utc)
    record['finished_utc'] = end.isoformat()
    record['wall_seconds'] = (end - dt.datetime.fromisoformat(record['started_utc'])).total_seconds()
    record['returncode'] = a.rc
else:
    import numpy
    import paddle
    import paddlex

    here = Path(__file__).resolve().parent
    source = Path(os.environ['PADDLEX'])
    dataset = Path(os.environ['DATASET_DIR'])
    backend = 'PaddleOCR' if here.name == 'ppocrv4_server_det' else 'PaddleDetection'
    manifest = {str(f.relative_to(dataset)): sha(f) for f in sorted(dataset.rglob('*')) if f.is_file()}
    manifest_path = a.output.with_name('dataset-files.json')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    flag_names = [
        'CUDA_VISIBLE_DEVICES', 'PADDLE_DEVICE', 'CINN_PLATFORM', 'MODE',
        'FLAGS_use_cinn', 'FLAGS_prim_all', 'FLAGS_deny_cinn_ops',
        'FLAGS_cudnn_deterministic', 'FLAGS_embedding_deterministic',
        'NVIDIA_TF32_OVERRIDE', 'MCDNN_TF32_OVERRIDE',
        'FLAGS_cudnn_allow_tf32', 'FLAGS_cublas_allow_tf32',
        'FLAGS_cinn_compile_thread_num', 'OMP_NUM_THREADS',
        'CINN_TRAIN_SEED', 'DETERMINISTIC', 'SEED', 'EPOCHS', 'BATCH',
    ]
    record = {
        'model': here.name,
        'command': ['bash', str(here / 'train.sh')],
        'frameworks': {'paddle': paddle.__version__, 'paddle_commit': paddle.version.commit,
                       'paddlex': paddlex.__version__, 'numpy': numpy.__version__,
                       'python': sys.version, 'python_executable': sys.executable},
        'suite': fingerprint(here.parent),
        'upstream': [fingerprint(source), fingerprint(source / 'paddlex/repo_manager/repos' / backend)],
        'entry_sha256': {n: sha(here / n) for n in ['train.sh', 'retest_train.sh', 'train_metadata.py', 'archive.py', 'patch.sh']},
        'environment': {n: os.environ.get(n) for n in flag_names},
        'cpu_governors': sorted({f.read_text().strip() for f in Path('/sys/devices/system/cpu').glob('cpu*/cpufreq/scaling_governor')}),
        'dataset': {'path': str(dataset), 'files': len(manifest), 'manifest_sha256': sha(manifest_path)},
        'time_scope': 'Immediately before invoking train.sh through its return, including startup, compilation, evaluation, export and archiving; not steady-step latency.',
    }
    record['started_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
a.output.write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps({k: record[k] for k in ['model', 'started_utc', 'finished_utc', 'returncode'] if k in record}))
