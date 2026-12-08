"""Locate the first CPU/accelerator discrepancy in the unchanged DINOv3 encoder."""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--sample',type=int,default=3)
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(ROOT))
sys.argv=[str(ROOT/'run_model.py'),'--mode','dynamic','--task','infer','--output',str(a.output/'unused'),'--checkpoint',str(a.checkpoint),'--warmup','0','--iterations','1']
import run_model as b
np,paddle=b.np,b.paddle
traces={}
report={'MCDNN_TF32_OVERRIDE':os.environ.get('MCDNN_TF32_OVERRIDE'),'sample':a.sample,'math_flags':paddle.get_flags(['FLAGS_cublas_allow_tf32','FLAGS_cudnn_allow_tf32']), 'paddle':paddle.__version__,'paddle_commit':paddle.version.commit,'source_commit':b.SOURCE['commit'],'checkpoint_sha256':b.sha256(a.checkpoint)}
assert report['checkpoint_sha256']==b.SOURCE['weights_sha256']
assert b.sha256(ROOT/'upstream/dinov3.py')==b.SOURCE['source_sha256']
with tempfile.TemporaryDirectory() as temp:
    source=ROOT.joinpath('upstream/dinov3.py').read_text()
    line='from ....utils.save_load import load_dygraph_pretrain\n'
    assert source.count(line)==1
    patched=Path(temp)/'dinov3.py'; patched.write_text(source.replace(line,''))
    os.environ['DINOV3_SOURCE']=str(patched)
    target='metax_gpu:0' if 'metax_gpu' in paddle.device.get_all_custom_device_type() else 'gpu:0'
    for device in ('cpu',target):
        paddle.set_device(device); paddle.seed(b.SEED); np.random.seed(b.SEED)
        model,_=b.build_model(a.checkpoint,False); model.eval()
        values={}
        def hook(name):
            def capture(layer,inputs,outputs):
                out=outputs if isinstance(outputs,(list,tuple)) else [outputs]
                for idx,v in enumerate(out): values[name+'/'+str(idx)]=v.numpy()
            return capture
        handles=[]
        for name,layer in model.named_sublayers():
            if name in ('backbone.embeddings.patch_embeddings','backbone.embeddings','backbone.rope_embeddings','backbone.norm') or re.fullmatch(r'backbone.layers.\d+',name) or name.startswith('backbone.layers.0.'):
                handles.append(layer.register_forward_post_hook(hook(name)))
        inputs=b.make_batches(1,'infer')[a.sample]
        values['input']=inputs[0].numpy()
        values['inv_freq']=model.backbone.rope_embeddings.inv_freq.numpy()
        with paddle.no_grad(): model(*inputs)
        for handle in handles: handle.remove()
        label='cpu' if device=='cpu' else 'accelerator'
        traces[label]=values
        np.savez_compressed(a.output/(label+'.npz'),**values)
        report[label+'_initial_hash']=b.state_hash(model)
        del model
report['layers']={}
for name,x in traces['cpu'].items():
    y=traces['accelerator'][name]
    diff=x.astype('float64')-y.astype('float64')
    row={'max_abs_error':float(np.abs(diff).max()),'relative_l2_error':float(np.linalg.norm(diff)/max(np.linalg.norm(x),1e-12)), 'allclose':bool(np.allclose(x,y,atol=1e-4,rtol=1e-4))}
    report['layers'][name]=row
    print(name,json.dumps(row),flush=True)
(a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
