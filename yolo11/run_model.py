"""Full YOLO11-cls-n eager/CINN regression on A100 or MetaX; batch 16, FP32."""
import argparse
from collections import Counter
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
from prepare_assets import SOURCE, digest, verify

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--mode', choices=('dynamic', 'cinn'), required=True)
parser.add_argument('--task', choices=('train', 'infer'), required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--warmup', type=int, required=True)
parser.add_argument('--iterations', type=int, required=True)
parser.add_argument('--bn-forward-blacklist', choices=('off', 'on'), default='off')
args = parser.parse_args()
if args.warmup < 0 or args.iterations <= 0:
    parser.error('warmup must be nonnegative and iterations positive')
for key, value in {
    'NVIDIA_TF32_OVERRIDE': '0', 'MCDNN_TF32_OVERRIDE': '0',
    'FLAGS_cublas_allow_tf32': 'false', 'FLAGS_cudnn_allow_tf32': 'false',
    'FLAGS_cudnn_deterministic': 'true', 'FLAGS_cudnn_exhaustive_search': 'false',
    'FLAGS_use_cinn': str(args.mode == 'cinn').lower(), 'OMP_NUM_THREADS': '1',
}.items():
    os.environ[key] = value

import numpy as np
import paddle
from paddle.base import core

MODEL = 'yolo11_cls_n'
SEED = 20260915
BATCH = 16
output_created = False


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def state_hash(model):
    value = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.numpy()
        value.update(name.encode())
        value.update(str(array.dtype).encode())
        value.update(str(array.shape).encode())
        value.update(array.tobytes())
    return value.hexdigest()


def build_model():
    source = Path(os.environ['YOLO11_SOURCE'])
    expected = (ROOT / 'upstream/yolo11.py').read_text().replace(
        'from ....utils.save_load import load_dygraph_pretrain\n', '')
    if source.read_text() != expected:
        raise ValueError('Unexpected model source modification')
    spec = importlib.util.spec_from_file_location('pinned_yolo11', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    model = module.YOLO11_cls_n(pretrained=False, class_num=1000)
    state = paddle.load(str(args.checkpoint))
    expected_state = model.state_dict()
    if set(state) != set(expected_state):
        raise ValueError('Checkpoint keys differ')
    for name, tensor in expected_state.items():
        if tuple(tensor.shape) != tuple(state[name].shape):
            raise ValueError(f'Checkpoint shape differs: {name}')
    model.set_state_dict(state)
    return model


def hardware():
    governors = Counter()
    for path in Path('/sys/devices/system/cpu/cpufreq').glob('policy*/scaling_governor'):
        governors[path.read_text().strip()] += 1
    command = ['mx-smi'] if 'metax_gpu' in paddle.get_device() else ['nvidia-smi']
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        status = result.stdout + result.stderr
    except (OSError, subprocess.TimeoutExpired) as exc:
        status = str(exc)
    return {'cpu_governors': dict(governors), 'device_status': status,
            'cpu_affinity': sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None}


def loaded_runtime():
    """Identify the binaries in this process even when two builds report the same version."""
    maps = Path('/proc/self/maps')
    names = {'libpaddle.so', 'libcinnapi.so', 'libpaddle-metax-gpu.so'}
    paths = set()
    if maps.is_file():
        for row in maps.read_text().splitlines():
            fields = row.split(maxsplit=5)
            if len(fields) == 6 and Path(fields[5]).name in names:
                paths.add(Path(fields[5]))
    return {
        'paddle_package': paddle.__file__,
        'paddle_version': paddle.__version__,
        'paddle_commit': paddle.version.commit,
        'grid_reduce_env': os.environ.get('FLAGS_cinn_enable_grid_reduce'),
        'libraries': [{'path': str(path), 'sha256': digest(path)} for path in sorted(paths)],
    }


def main():
    global output_created
    args.output.mkdir(parents=True, exist_ok=False)
    output_created = True
    verify(args.checkpoint)
    device = os.environ.get('PADDLE_DEVICE') or (
        'metax_gpu:0' if 'metax_gpu' in paddle.device.get_all_custom_device_type() else 'gpu:0')
    paddle.set_device(device)
    paddle.seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    bn_ops = {'pd_op.batch_norm', 'pd_op.batch_norm_'}
    if args.bn_forward_blacklist == 'on':
        core._set_prim_forward_blacklist(*sorted(bn_ops))
    prim_blacklist = sorted(core.prim_config['forward_blacklist'])
    active_bn_blacklist = sorted(bn_ops.intersection(prim_blacklist))
    expected_bn_blacklist = sorted(bn_ops) if args.bn_forward_blacklist == 'on' else []
    if active_bn_blacklist != expected_bn_blacklist:
        raise RuntimeError(f'Unexpected effective BN forward blacklist: {active_bn_blacklist}')
    math_flags = paddle.get_flags(['FLAGS_cublas_allow_tf32', 'FLAGS_cudnn_allow_tf32'])
    if any(math_flags.values()):
        raise ValueError(f'TF32 flags are not disabled: {math_flags}')
    split = 'train' if args.task == 'train' else 'val'
    with np.load(ROOT / 'data/data.npz', allow_pickle=False) as data:
        images = np.ascontiguousarray(data[split + '_x'].transpose(0, 3, 1, 2), dtype='float32') / 255.0
        labels = data[split + '_y'].copy()
    if len(images) % BATCH or images.shape[1:] != (3, 224, 224):
        raise ValueError(f'Unexpected input shape: {images.shape}')
    image_tensor, label_tensor = paddle.to_tensor(images), paddle.to_tensor(labels)
    model = build_model()
    model.train() if args.task == 'train' else model.eval()
    total_steps = args.warmup + args.iterations
    if args.task == 'train':
        order = []
        for epoch in range((total_steps * BATCH + len(images) - 1) // len(images)):
            indices = np.random.default_rng(SEED + epoch + 1).permutation(len(images))
            order.extend(indices.reshape(-1, BATCH).tolist())
        order = np.asarray(order[:total_steps], dtype='int64')
    else:
        order = np.tile(np.arange(BATCH, dtype='int64'), (total_steps, 1))
    np.save(args.output / 'batch_indices.npy', order)
    meta = dict(
        model=MODEL, mode=args.mode, task=args.task, device=device, started_utc=utc_now(),
        seed=SEED, batch_size=BATCH, warmup=args.warmup, iterations=args.iterations,
        parameters=sum(int(np.prod(p.shape)) for p in model.parameters()), initial_hash=state_hash(model),
        samples_hash=SOURCE['data_sha256'], data_manifest_sha256=SOURCE['data_manifest_sha256'],
        checkpoint_sha256=SOURCE['weights_sha256'], source_commit=SOURCE['commit'],
        source_sha256=SOURCE['source_sha256'], patched_source_sha256=digest(os.environ['YOLO11_SOURCE']),
        runner_sha256=digest(__file__), batch_order_sha256=digest(args.output / 'batch_indices.npy'),
        input_sha256=hashlib.sha256(images.tobytes()).hexdigest(),
        label_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),
        input_images=len(images), input_classes=len(np.unique(labels)),
        scope='full 1000-class YOLO11-cls-n, fixed 320-train/16-val ImageNet regression subset; not full ImageNet accuracy',
        preprocessing='RGB 224 center crop from archived inputs; FP32 /255 only; no augmentation',
        paddle=paddle.__version__, paddle_commit=paddle.version.commit,
        python=platform.python_version(), numpy=np.__version__,
        bn_forward_blacklist=active_bn_blacklist, prim_forward_blacklist=prim_blacklist,
        math_flags=math_flags, deny_cinn_ops=paddle.get_flags(['FLAGS_deny_cinn_ops'])['FLAGS_deny_cinn_ops'],
        flags={key: os.environ.get(key) for key in (
            'CUDA_VISIBLE_DEVICES', 'NVIDIA_TF32_OVERRIDE', 'MCDNN_TF32_OVERRIDE', 'FLAGS_use_cinn',
            'FLAGS_cudnn_deterministic', 'FLAGS_cinn_compile_thread_num', 'OMP_NUM_THREADS')},
        timing='synchronized full forward/backward/optimizer step for train; forward only for infer; excludes H2D and scalar/log copy',
    )
    write_json(args.output / 'hardware-before.json', hardware())
    if args.task == 'train':
        meta.update(optimizer='AdamW', learning_rate=1e-5, weight_decay=.01, loss='cross_entropy outside to_static model')
        optimizer = paddle.optimizer.AdamW(learning_rate=1e-5, weight_decay=.01, parameters=model.parameters())
    write_json(args.output / 'run.json', meta)
    print('RUN_CONFIG ' + json.dumps(meta), flush=True)
    if args.mode == 'cinn':
        model = paddle.jit.to_static(model, full_graph=True, backend='CINN',
                                    input_spec=[paddle.static.InputSpec([BATCH, 3, 224, 224], 'float32')])
    times, losses = [], []
    with (args.output / 'steps.jsonl').open('w', buffering=1) as stream:
        for step, indices in enumerate(order):
            # Shared input selection is outside the synchronized timed region.
            selected = paddle.to_tensor(indices)
            inputs = paddle.index_select(image_tensor, selected)
            targets = paddle.index_select(label_tensor, selected)
            paddle.device.synchronize(device)
            start = time.perf_counter()
            if args.task == 'train':
                output = model(inputs)
                loss = paddle.nn.functional.cross_entropy(output, targets)
                loss.backward()
                optimizer.step()
                optimizer.clear_grad()
            else:
                with paddle.no_grad():
                    output = model(inputs)
            paddle.device.synchronize(device)
            elapsed = (time.perf_counter() - start) * 1000
            row = dict(step=step, warmup=step < args.warmup, elapsed_ms=elapsed)
            if args.task == 'train':
                scalar = float(loss.item())
                if not np.isfinite(scalar):
                    raise FloatingPointError(f'Non-finite loss at step {step}: {scalar}')
                losses.append(scalar)
                row['loss'] = scalar
                print(f'step={step} loss={scalar:.9g} ms={elapsed:.6f}', flush=True)
            if step >= args.warmup:
                times.append(elapsed)
            stream.write(json.dumps(row, allow_nan=False) + '\n')
    metrics = dict(meta, median_ms=float(np.median(times)), mean_ms=float(np.mean(times)), times_ms=times)
    metrics['samples_per_s'] = BATCH * 1000 / metrics['median_ms']
    if args.task == 'train':
        metrics.update(loss_last=losses[-1], losses=losses, final_state_hash=state_hash(model))
    else:
        with paddle.no_grad():
            logits = paddle.concat([model(image_tensor[i:i+BATCH]) for i in range(0, len(images), BATCH)])
            probabilities = paddle.nn.functional.softmax(logits, axis=-1).numpy()
            logits = logits.numpy()
        if not np.isfinite(logits).all() or not np.isfinite(probabilities).all():
            raise FloatingPointError('Non-finite inference output')
        np.savez_compressed(args.output / 'outputs.npz', logits=logits, probabilities=probabilities, labels=labels)
        metrics.update(max_abs_output=float(np.abs(logits).max()), output_shapes={'logits': list(logits.shape)},
                       top1=float(np.mean(logits.argmax(-1) == labels)))
    metrics['finished_utc'] = utc_now()
    write_json(args.output / 'hardware-after.json', hardware())
    write_json(args.output / 'runtime.json', loaded_runtime())
    write_json(args.output / 'metrics.json', metrics)
    print(f"completed {args.task} {args.mode}, median_ms={metrics['median_ms']:.6f}", flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        if output_created:
            write_json(args.output / 'failure.json', {'finished_utc': utc_now(), 'type': type(exc).__name__,
                                                      'error': str(exc), 'traceback': traceback.format_exc()})
        raise
