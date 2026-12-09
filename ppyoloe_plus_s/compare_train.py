#!/usr/bin/env python
"""Recompute training statistics and full-trajectory comparisons from archives."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def number(value):
    return float(value) if np.isfinite(value) else None


def load_case(path, expected):
    meta = json.loads((path / 'train.json').read_text())
    log = (path / 'train.log').read_bytes()
    assert hashlib.sha256(log).hexdigest() == meta['log_sha256'], path
    with np.load(path / 'losses.npz') as z:
        loss, step = z['loss'].copy(), z['step'].copy()
    digest = hashlib.sha256(np.stack([loss, step.astype('float64')]).tobytes()).hexdigest()
    assert digest == meta['losses_sha256'], path
    assert len(loss) == meta['steps_logged'] and len(set(step)) == len(step), path
    ips = [float(x) for x in re.findall(r'\bips: ([0-9.]+)', log.decode(errors='replace'))]
    assert len(ips) == len(loss), path
    launch_path = path / 'launch.json'
    launch = json.loads(launch_path.read_text()) if launch_path.exists() else {}
    finite = bool(np.isfinite(loss).all())
    bad = np.flatnonzero(~np.isfinite(loss))
    complete = (meta['status'] == 'ok' and len(loss) == expected and finite
                and launch.get('returncode', 0) == 0)
    try:
        archive_name = str(path.resolve().relative_to(Path(__file__).resolve().parent))
    except ValueError:
        archive_name = str(path)
    summary = {
        'archive': archive_name, 'status': meta['status'], 'expected_steps': expected,
        'logged_steps': len(loss), 'complete': complete, 'all_logged_losses_finite': finite,
        'requested_steps_logged': len(loss) == expected,
        'nonfinite_loss_count': len(bad),
        'first_nonfinite_step': int(step[bad[0]]) if len(bad) else None,
        'started_utc': launch.get('started_utc'), 'finished_utc': launch.get('finished_utc'),
        'returncode': launch.get('returncode'), 'frameworks': launch.get('frameworks'),
        'loss_first': number(loss[0]), 'loss_last_logged': number(loss[-1]),
        'last_logged_50_loss_mean': number(np.mean(loss[-50:])) if len(loss) >= 50 else None,
        'reported_loss_mean_last50': number(np.mean(loss[-50:])) if complete else None,
        'train_fps': float(np.median(ips[5:])) if complete else None,
        'observed_logged_fps': float(np.median(ips[5:])) if len(ips) > 5 else None,
        'log_sha256': meta['log_sha256'], 'losses_sha256': meta['losses_sha256'],
    }
    return {'summary': summary, 'loss': loss, 'step': step}


def compare(a, b, atol, rtol):
    common, ai, bi = np.intersect1d(a['step'], b['step'], return_indices=True)
    av, bv = a['loss'][ai], b['loss'][bi]
    finite = np.isfinite(av) & np.isfinite(bv)
    ok = finite & np.isclose(av, bv, atol=atol, rtol=rtol)
    absolute = np.abs(av[finite] - bv[finite])
    relative = absolute / np.maximum(np.abs(bv[finite]), np.finfo('float64').tiny)
    sa, sb = a['summary'], b['summary']
    complete = sa['complete'] and sb['complete'] and len(common) == sa['expected_steps'] == sb['expected_steps']
    mean_a, mean_b = sa['reported_loss_mean_last50'], sb['reported_loss_mean_last50']
    return {
        'steps_compared': len(common), 'both_runs_complete': complete,
        'diagnostic_tolerance': {'atol': atol, 'rtol': rtol},
        'max_step_abs_error': float(absolute.max()) if len(absolute) else None,
        'max_step_relative_error': float(relative.max()) if len(relative) else None,
        'failed_steps': common[~ok].tolist(), 'failed_step_count': int((~ok).sum()),
        'trajectory_allclose': bool(complete and ok.all()),
        'last50_mean_relative_error': abs(mean_a - mean_b) / abs(mean_b)
            if mean_a is not None and mean_b not in (None, 0) else None,
        'observed_fps_gain_pct': (sb['train_fps'] / sa['train_fps'] - 1) * 100
            if sa['train_fps'] and sb['train_fps'] else None,
        'note': 'Numerical diagnostic only; equal seeds do not prove equal minibatch tensors. Cross-platform archives can have different runtime and data-order histories.',
    }


def plot_pair(cases, output, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    a, b = cases
    maps = [dict(zip(c['step'], c['loss'])) for c in cases]
    with output.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['step', 'dynamic_loss', 'cinn_loss'])
        for step in sorted(set(maps[0]) | set(maps[1])):
            writer.writerow([int(step), maps[0].get(step, ''), maps[1].get(step, '')])
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, case in zip(['Dyn', 'CINN'], cases):
        s = case['summary']
        line, = ax.plot(case['step'], case['loss'], label=f"{label}: {s['logged_steps']}/{s['expected_steps']} steps, {s['status']}", linewidth=1)
        if s['first_nonfinite_step'] is not None:
            ax.axvline(s['first_nonfinite_step'], color=line.get_color(), linestyle='--',
                       label=f"{label} first nonfinite loss: step {s['first_nonfinite_step']}")
    ax.set(xlabel='Logged optimizer step', ylabel='Logged loss', title=title)
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument('--metax-dir', type=Path, default=here / 'results/metax-c500')
    p.add_argument('--a100-dir', type=Path, default=here / 'results/a100')
    p.add_argument('--output', type=Path)
    p.add_argument('--atol', type=float, default=1e-3)
    p.add_argument('--rtol', type=float, default=1e-2)
    p.add_argument('--plot', action='store_true')
    args = p.parse_args()
    expected = 500 if here.name == 'ppocrv4_server_det' else 525
    cases = {}
    for platform, root in [('MetaX', args.metax_dir), ('A100', args.a100_dir)]:
        for mode in ['dynamic', 'cinn']:
            cases[f'{platform} {mode}'] = load_case(root / f'{mode}-train', expected)
    pairs = [('MetaX dynamic', 'MetaX cinn'), ('A100 dynamic', 'A100 cinn'),
             ('MetaX dynamic', 'A100 dynamic'), ('MetaX cinn', 'A100 cinn')]
    result = {
        'model': here.name,
        'definitions': {'loss': 'Mean of last 50 logged losses; only completed finite runs are reported.',
                        'fps': 'Median of logged ips after excluding the first five records.',
                        'tolerance': f'Explicit numerical diagnostic: atol={args.atol}, rtol={args.rtol}; not an upstream accuracy guarantee.'},
        'runs': {key: value['summary'] for key, value in cases.items()},
        'comparisons': {f'{a} / {b}': compare(cases[a], cases[b], args.atol, args.rtol) for a, b in pairs},
    }
    out = args.output or args.metax_dir / 'training-comparison.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    if args.plot:
        plot_pair([cases['MetaX dynamic'], cases['MetaX cinn']], out.with_name('training-loss.png'), here.name + ' MetaX training')
    for key, item in result['comparisons'].items():
        print(key, 'complete=', item['both_runs_complete'], 'allclose=', item['trajectory_allclose'],
              'failed_steps=', item['failed_step_count'], '/', item['steps_compared'])
    print('wrote', out)


if __name__ == '__main__':
    main()
