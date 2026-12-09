from pathlib import Path
import subprocess,sys,time,shutil,json
r=Path(__file__).resolve().parent
for _ in range(600):
 if (r/'cinn-explicit-forward-only/result.json').exists():break
 time.sleep(1)
assert (r/'cinn-explicit-forward-only/result.json').exists()
for name,spec in [('cinn-code','batch-height'),('cinn-fixed-code','fixed')]:
 code=r/(name+'-generated');code.mkdir()
 with (r/(name+'.log')).open('w') as log:
  p=subprocess.Popen([sys.executable,str(r.parents[1]/'confirm_batchnorm_v2.py'),'--fixture',str(r.parent/'alignment-2026-12-09/bn-fixture.npz'),'--device','metax_gpu:0','--backend','cinn','--spec',spec,'--output',str(r/name),'--dump'],stdout=log,stderr=subprocess.STDOUT)
  while p.poll() is None:
   for src in Path('/tmp').glob(f'cinn_metax_{p.pid}_*.cu'):
    try:
     target=code/src.name
     if not target.exists() or src.stat().st_size>target.stat().st_size:shutil.copyfile(src,target)
    except FileNotFoundError:pass
   time.sleep(.05)
  if p.returncode:raise RuntimeError((name,p.returncode))
 print(name,[p.name for p in code.iterdir()],flush=True)
