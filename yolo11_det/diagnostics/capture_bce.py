"""Isolate BCE arithmetic using the first real YOLO11 training batch (not a benchmark)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

p = argparse.ArgumentParser()
p.add_argument('--model-dir', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--checkpoint', type=Path)
p.add_argument('--inputs', type=Path, help='Replay an archived bce-inputs.npz without running the detector')
p.add_argument('--capture-only', action='store_true')
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
os.environ['FLAGS_cudnn_deterministic'] = 'true'
os.environ['FLAGS_cinn_compile_thread_num'] = '1'
os.environ['FLAGS_use_cinn'] = 'false'
# Reuse the exact benchmark builder without entering its main loop.
sys.path.insert(0, str(a.model_dir))
sys.argv = [str(a.model_dir/'run_model.py'), '--mode', 'dynamic', '--task', 'train',
            '--output', str(a.output/'unused'), '--checkpoint', str(a.checkpoint or Path('unused')), '--warmup', '0', '--iterations', '1']
import run_model as bench
np, paddle = bench.np, bench.paddle
from paddle import nn
from paddle.nn import functional as F
paddle.set_device('metax_gpu:0' if 'metax_gpu' in paddle.device.get_all_custom_device_type() else 'gpu:0')
paddle.seed(bench.SEED)
np.random.seed(bench.SEED)
if a.inputs:
    with np.load(a.inputs, allow_pickle=False) as data:
        captured = {key: data[key] for key in ('logits','labels')}
    model_losses = None
else:
    if a.checkpoint is None:
        p.error('--checkpoint is required to capture detector inputs')
    model, scope = bench.build_model(a.checkpoint, True)
    model.train()
    captured = {}
    def capture(layer, inputs):
        captured['logits'], captured['labels'] = (v.numpy() for v in inputs)
    handle = model.detector.yolo_head.bce.register_forward_pre_hook(capture)
    outputs = model(*bench.make_batches(4, 'train')[0])
    handle.remove()
    model_losses = [float(v.item()) for v in outputs]
    del model, outputs
np.savez_compressed(a.output/'bce-inputs.npz', **captured)
report = {'paddle': paddle.__version__, 'commit': paddle.version.commit,
          'model_losses': model_losses, 'shape': list(captured['logits'].shape),
          'input_sha256': bench.sha256(a.output/'bce-inputs.npz')}
print(json.dumps(report), flush=True)
if a.capture_only:
    (a.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    raise SystemExit(0)
class BCE(nn.Layer):
    def __init__(self, reduced):
        super().__init__()
        self.reduced = reduced
    def forward(self, x, labels):
        value = F.binary_cross_entropy_with_logits(x, labels, reduction='none')
        return value.sum() if self.reduced else value

x64, y64 = captured['logits'].astype('float64'), captured['labels'].astype('float64')
reference64 = np.maximum(x64, 0) - x64*y64 + np.log1p(np.exp(-np.abs(x64)))
results = {}
for reduced in (False, True):
    for mode in ('dynamic', 'cinn'):
        paddle.set_flags({'FLAGS_use_cinn': mode == 'cinn'})
        layer = BCE(reduced)
        x, labels = (paddle.to_tensor(captured[k]) for k in ('logits', 'labels'))
        x.stop_gradient = False
        if mode == 'cinn':
            layer = paddle.jit.to_static(layer, full_graph=True, backend='CINN',
                    input_spec=[paddle.static.InputSpec(x.shape,x.dtype), paddle.static.InputSpec(labels.shape,labels.dtype)])
        out = layer(x, labels)
        out.sum().backward()
        value, grad = out.numpy(), x.grad.numpy()
        name = ('sum' if reduced else 'elementwise')+'_'+mode
        np.savez_compressed(a.output/(name+'.npz'), value=value, gradient=grad)
        reference = reference64.sum() if reduced else reference64
        results[name] = {'sum_float64': float(value.astype('float64').sum()),
                         'max_abs_error_vs_float64': float(np.abs(value-reference).max()),
                         'gradient_sum': float(grad.astype('float64').sum()),
                         'gradient_finite': bool(np.isfinite(grad).all()),
                         'gradient_max_abs_error_vs_float64': float(np.abs(grad-(1/(1+np.exp(-x64))-y64)).max())}
        repeats=[]
        for _ in range(10):
            with paddle.no_grad():
                repeated=layer(x,labels).numpy()
            repeats.append(float(repeated.astype('float64').sum()))
        results[name]['repeated_sums']=repeats
        print(name, json.dumps(results[name]), flush=True)
report['reference_float64_sum'] = float(reference64.sum())
report['results'] = results
(a.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
