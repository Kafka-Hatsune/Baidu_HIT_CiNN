
from pathlib import Path
import subprocess,sys,time,shutil,os
r=Path(__file__).resolve().parent
f=r.parent/'alignment-2026-12-09/bn-fixture.npz'
script=r.parents[1]/'confirm_batchnorm_v2.py'
cases=[('cinn-no-grid-1',['--backend','cinn']),('cinn-no-grid-2',['--backend','cinn']),('cinn-no-grid-3',['--backend','cinn']),('cinn-centered-no-grid',['--backend','cinn','--implementation','centered']),('pir-centered',['--backend','pir','--implementation','centered'])]
for name,args in cases:
 env=os.environ.copy()
 if 'no-grid' in name:env['FLAGS_cinn_enable_grid_reduce']='0'
 capture=r/(name+'-generated')
 if name=='cinn-no-grid-1':capture.mkdir()
 with (r/(name+'.log')).open('w') as log:
  p=subprocess.Popen([sys.executable,str(script),'--fixture',str(f),'--device','metax_gpu:0','--output',str(r/name)]+args,env=env,stdout=log,stderr=subprocess.STDOUT)
  while p.poll() is None:
   if capture.exists():
    for src in Path('/tmp').glob(f'cinn_metax_{p.pid}_*.cu'):
     try:
      dst=capture/src.name
      if not dst.exists() or src.stat().st_size>dst.stat().st_size:shutil.copyfile(src,dst)
     except FileNotFoundError:pass
   time.sleep(.05)
  print(name,p.returncode,flush=True)
  if p.returncode:raise RuntimeError((name,p.returncode))
