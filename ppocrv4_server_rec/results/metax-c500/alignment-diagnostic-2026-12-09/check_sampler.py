from pathlib import Path
import sys,os,random,hashlib,json,re,copy
import numpy as np
import paddle,yaml
sys.path.insert(0,'/data/PaddleX-release-3.7/paddlex/repo_manager/repos/PaddleOCR')
from ppocr.data import build_dataloader
from ppocr.utils.utility import set_seed
from ppocr.utils.logging import get_logger
out=Path(__file__).resolve().parent
config=yaml.safe_load(Path('results/dynamic-train/config.yml').read_text())
config['Train']['loader']['num_workers']=0
result={}
for seed in [0,1024]:
 os.environ['CINN_TRAIN_SEED']=str(seed)
 set_seed(1024)
 loader=build_dataloader(copy.deepcopy(config),'Train',paddle.CPUPlace(),get_logger())
 sizes=[len(batch) for batch in loader.batch_sampler]
 matches={}
 for platform in ['metax-c500','a100']:
  text=(Path('results')/platform/'dynamic-train/train.log').read_text()
  actual=[int(float(x)) for x in re.findall(r'avg_samples: ([\d.]+)',text)]
  matches[platform]={'exact_sequence_equal':sizes==actual,'matching_steps':sum(x==y for x,y in zip(sizes,actual)),'steps':len(actual)}
 result[str(seed)]={'global_model_seed':1024,'dataset_seed_environment':seed,'dataset_size':len(loader.dataset),'sampler_seed_attribute':loader.batch_sampler.seed,'batch_sizes':sizes,'archive_matches':matches}
(out/'sampler-runtime.json').write_text(json.dumps(result,indent=2)+'\n')
for k,v in result.items():print(k,v['archive_matches'])
