"""Reproduce the first patch-convolution precision difference with archived inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
os.environ['NVIDIA_TF32_OVERRIDE']='0'
os.environ['FLAGS_cublas_allow_tf32']='false'
os.environ['FLAGS_cudnn_allow_tf32']='false'
os.environ['FLAGS_cudnn_deterministic']='true'
os.environ['FLAGS_cudnn_exhaustive_search']='false'
os.environ['FLAGS_use_cinn']='false'
import numpy as np
import paddle
from paddle.nn import functional as F
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--input',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--disable-legacy-tf32',action='store_true',help='Set the separate legacy cuDNN switch to false')
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
with np.load(a.input,allow_pickle=False) as data: x,w,b=(data[k] for k in ('input','weight','bias'))
assert x.shape==(1,3,224,224) and w.shape==(384,3,16,16)
patches=x.reshape(1,3,14,16,14,16).transpose(0,2,4,1,3,5).reshape(196,-1)
ref=(patches.astype('float64')@w.reshape(384,-1).T.astype('float64')+b.astype('float64')).reshape(1,14,14,384).transpose(0,3,1,2)
device='metax_gpu:0' if 'metax_gpu' in paddle.device.get_all_custom_device_type() else 'gpu:0'
legacy_before=paddle.base.core.get_cudnn_switch()
if a.disable_legacy_tf32: paddle.base.core.set_cudnn_switch(False)
legacy_after=paddle.base.core.get_cudnn_switch()
paddle.set_device(device)
inputs=[paddle.to_tensor(v) for v in (x,w,b)]
ys=[]
with paddle.no_grad():
    for _ in range(3): ys.append(F.conv2d(*inputs,stride=16).numpy())
np.savez_compressed(a.output/'outputs.npz',output=ys[0],reference_fp64=ref)
r={'input_sha256':hashlib.sha256(a.input.read_bytes()).hexdigest(), 'legacy_cudnn_switch_before':legacy_before, 'legacy_cudnn_switch_after':legacy_after, 'paddle':paddle.__version__,'device':device,'paddle_flags':paddle.get_flags(['FLAGS_cublas_allow_tf32','FLAGS_cudnn_allow_tf32']),
   'MCDNN_TF32_OVERRIDE':os.environ.get('MCDNN_TF32_OVERRIDE'),'max_abs_error_vs_fp64':float(np.max(np.abs(ys[0]-ref))),
   'repeat_max_abs_error':float(max(np.max(np.abs(y-ys[0])) for y in ys)), 'allclose':bool(np.allclose(ys[0],ref,atol=1e-4,rtol=1e-4))}
(a.output/'report.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
