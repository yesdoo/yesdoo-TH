"""Use the same larger development sample to shortlist candidates and lock one model."""
from optimize import *
from adapter import apply
from pathlib import Path
import hashlib, math
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def collect(label,rows):
 return min((r for r in rows if r['exp']==label),key=lambda r:r['score']['criterion'])
def select():
 if not Path('search.ok').exists():raise RuntimeError('search incomplete')
 rows=[json.loads(p.read_text()) for p in D.glob('*/step-*.json')]
 by_exp=[collect(name,rows) for name in sorted(set(r['exp'] for r in rows))]
 screen=sorted(by_exp,key=lambda r:r['score']['criterion'])
 if len(screen)!=11:raise ValueError('incomplete experiment matrix')
 output(D/'shortlist.json',screen)
 records=[]
 dev=read_development(json.loads(Path('roster.json').read_text()))
 # All trials receive one full validation check. Offset selection is independent of the test.
 for r in screen:
  m,tok=init()
  file=r['adapter']
  if digest(file)!=r['sha256']:raise ValueError('adapter checksum')
  apply(m,file)
  for strength in ([1.,.5] if r in screen[:4] else [1.]):
   key='full-'+r['exp']+'-'+str(int(100*strength))
   path=D/(key+'.json')
   if path.exists():acc=json.loads(path.read_text())
   else:
    scale(m,strength)
    result=assess(m,tok,dev)
    acc=dict(exp=r['exp'],sha256=r['sha256'],adapter=file,step=r['step'],strength=strength,score=result)
    output(path,acc)
   records.append(acc)
   print('full',acc['exp'],strength,acc['score']['criterion'],acc['score']['cer'],flush=True)
  del m,tok
  gc.collect();torch.cuda.empty_cache()
 chosen=min(records,key=lambda r:r['score']['criterion'])
 lock=dict(candidate=chosen,base=json.loads(Path('base_full.json').read_text()),
           candidates=len(records),rule='minimum full validation score, weights close 0.5, far 0.2, fleurs 0.3',
           source_hashes={p.name:digest(p) for p in Path('.').glob('*.py') if p.name in ['decoding.py','adapter.py','optimize.py','score_util.py','cache.py','index_fit.py','whisper_core.py','references.py','finalists.py','search.py','isolate.py','split_audit.py','evaluate.py','statistics_asr.py']})
 if Path('lock.json').exists():
  if json.loads(Path('lock.json').read_text())!=lock:raise ValueError('different lock already exists')
 else:output(Path('lock.json'),lock)
 print('SELECTION_LOCKED',chosen,flush=True)
if __name__=='__main__':select()
