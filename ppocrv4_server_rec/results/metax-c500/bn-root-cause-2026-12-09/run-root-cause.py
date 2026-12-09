
from pathlib import Path
import subprocess,sys,time,shutil,os,json,hashlib
import numpy as np
r=Path(__file__).resolve().parent
model=r.parents[1]
fixture=r.parent/'alignment-2026-12-09/bn-fixture.npz'
shim=r/'capability_probe.so'
subprocess.run(['c++','-shared','-fPIC','-O2',str(model/'probe_cinn_capability.cc'),'-o',str(shim)],check=True)
with np.load(fixture) as f: original={k:f[k].copy() for k in f.files}
for height in [20,21]:
 values=original.copy();values['x']=original['x'][:,:,:height,:].copy()
 np.savez(r/f'height{height}.npz',**values)
cases=[('baseline-grid-on',fixture,False,[],True),('capability-false-1',fixture,True,[],True),('capability-false-2',fixture,True,[],False),('capability-false-3',fixture,True,[],False),('below-threshold',r/'height20.npz',False,[],True),('above-threshold',r/'height21.npz',False,[],True),('above-threshold-capability-false',r/'height21.npz',True,[],False),('centered-capability-false',fixture,True,['--implementation','centered'],False)]
for name,f,patched,args,capture in cases:
 env=os.environ.copy();env['FLAGS_cinn_enable_grid_reduce']='1'
 if patched:env['LD_PRELOAD']=str(shim)+((':'+env['LD_PRELOAD'])if env.get('LD_PRELOAD')else '')
 code=r/(name+'-generated')
 if capture:code.mkdir()
 command=[sys.executable,str(model/'confirm_batchnorm.py'),'--fixture',str(f),'--device','metax_gpu:0','--backend','cinn','--output',str(r/name)]+args
 with (r/(name+'.log')).open('w') as log:
  p=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
  while p.poll() is None:
   if capture:
    for src in Path('/tmp').glob(f'cinn_metax_{p.pid}_*.cu'):
     try:
      dst=code/src.name
      if not dst.exists() or src.stat().st_size>dst.stat().st_size:shutil.copyfile(src,dst)
     except FileNotFoundError:pass
   time.sleep(.05)
  (r/(name+'-launch.json')).write_text(json.dumps({'command':command,'pid':p.pid,'exit_code':p.returncode,'flags_cinn_enable_grid_reduce':env['FLAGS_cinn_enable_grid_reduce'],'ld_preload':env.get('LD_PRELOAD'),'shim_sha256':hashlib.sha256(shim.read_bytes()).hexdigest() if patched else None},indent=2)+'\n')
  print(name,p.returncode,flush=True)
  if p.returncode:raise RuntimeError((name,p.returncode))
