"""Aggregate CER plus resampling blocks shared across channels and systems."""
from pathlib import Path
import json,numpy as np,hashlib
WEIGHTS=dict(fleurs=.15,isan=.15,tvspeech=.175,gs2=.175,close=.25,far=.10)
EXPECTED={'fleurs':1021,'isan':499,'tvspeech':570,'gs2':8823,'close':16548,'far':11032}
def analyse(d,n=10000):
 rng=np.random.default_rng(2612)
 result={'domains':{},'seed':2612,'replicates':n}
 means=np.zeros(2)
 samps=np.zeros((n,2))
 meet=None
 for g,w in WEIGHTS.items():
  data=json.loads((d/f'{g}.json').read_text())
  if len(data)!=EXPECTED[g] or len({x[0] for x in data})!=EXPECTED[g]:raise ValueError('count mismatch')
  ids=sorted({x[1] for x in data})
  by={c:i for i,c in enumerate(ids)}
  values=np.zeros((len(ids),4))
  for x in data:values[by[x[1]]]+=np.array(x[2:])
  def cer(a):return 100*a[...,::2]/a[...,1::2]
  val=cer(values.sum(0))
  means+=w*val
  if g=='far':
   if ids!=meet[0]:raise ValueError('near and far clusters must match')
   probs=meet[1]
  else:
   probs=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=n)
   if g=='close':meet=(ids,probs)
  boot=cer(probs@values)
  samps+=w*boot
  result['domains'][g]=dict(n=len(data),blocks=len(ids),counts=values.sum(0).astype(int).tolist(),
        base=val[0],adapted=val[1],delta=val[1]-val[0],interval=np.quantile(boot[:,1]-boot[:,0],[.025,.975]).tolist())
 result.update(base=means[0],adapted=means[1],delta=means[1]-means[0],
       interval=np.quantile(samps[:,1]-samps[:,0],[.025,.975]).tolist(),
       adapted_interval=np.quantile(samps[:,1],[.025,.975]).tolist(),proxy=True)
 return result
if __name__=='__main__':
 result=analyse(Path('evaluated'))
 Path('report.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(result))
