"""Summarize matched retrainings while keeping meeting pools separate.
These are additional validation samples, never pooled with the test.
"""
from collections import defaultdict
from pathlib import Path
import sys,json,hashlib,statistics,subprocess
import numpy as np
def read(f):return json.loads(f.read_text())
def validate(data,split):
 assert set(data['counts'])=={'close','far','fleurs'}
 expected={'close':3*split['development_keys_per_panel'],'far':2*split['development_keys_per_panel'],'fleurs':split['read_per_panel']}
 score=0.
 for g,w in [('close',.5),('far',.2),('fleurs',.3)]:
  e,n,count=data['counts'][g]
  assert count==expected[g] and 0<=e and n>0
  assert abs(100*e/n-data['cer'][g])<1e-6
  score+=100*w*e/n
 assert abs(data['criterion']-score)<1e-6
 return np.array([score]+[100*data['counts'][g][0]/data['counts'][g][1] for g in ('close','far','fleurs')])
def analyze(root):
 results=[]
 unpaired=[]
 rng=np.random.default_rng(41700)
 draws=[];pairs=[];wins=0
 seen=set()
 for panel in range(3):
  p=root/f'panel-{panel}'
  if not (p/'base.json').exists():continue
  split=read(p/'partition.json')
  assert split['roster_hash'] not in seen
  seen.add(split['roster_hash'])
  assert split['training_read_pool']==2200 and split['meeting_keys_per_panel']==5200
  assert split['development_keys_per_panel']==766 and split['read_per_panel']==60
  assert split['rows']==21690
  scores=defaultdict(dict)
  base=validate(read(p/'base.json'),split)
  for f in sorted(p.glob('panel*_s*.json')):
   row=read(f)
   seed=row['seed'];b=row['beta']
   assert 41700+panel*100<=seed<41740+panel*100
   assert row['exp']==f.stem==f'panel{panel}_s{seed}_b{int(100*b)}'
   assert b in (0.,.4) and b not in scores[seed]
   assert row['step']==1040 and len(row['sha256'])==64
   scores[seed][b]=validate(row['score'],split)
  match=[]
  for s,arms in sorted(scores.items()):
   if len(arms)!=2:
    unpaired.append([panel,s,list(arms)])
    continue
   match.append([arms[0.],arms[.4]])
   pairs.append(dict(panel=panel,seed=s,control=arms[0.].tolist(),cross=arms[.4].tolist()))
  if not match:continue
  mat=np.array(match)
  delta=mat[:,1,:]-mat[:,0,:]
  wins+=int((delta[:,0]<0).sum())
  n=len(match)
  draws.append(delta[rng.integers(0,n,size=(10000,n))].mean(1))
  results.append(dict(panel=panel,pairs=n,base=base.tolist(),control=mat[:,0,:].mean(0).tolist(),
    cross=mat[:,1,:].mean(0).tolist(),delta=delta.mean(0).tolist(),far_wins=int((delta[:,2]<0).sum()),wins=int((delta[:,0]<0).sum())))
 if not pairs:raise ValueError('No complete pairs')
 mean={k:np.array([r[k] for r in results]).mean(0).tolist() for k in ['base','control','cross','delta']}
 simulated=np.array(draws).mean(0)
 mean['seed_interval']=np.quantile(simulated,[.025,.975],axis=0).T.tolist()
 return dict(columns=['J','close','far','read'],panels=results,pairs=len(pairs),wins=wins,unpaired=unpaired,mean=mean,by_seed=pairs)
def replay(report):
 result=read(report)
 for panel in sorted({p['panel'] for p in result['by_seed']}):
  for sub in [('cache',panel),('trial',panel,-1,0)]:
   subprocess.run([sys.executable,'replication.py',*map(str,sub)],check=True)
  for r in result['by_seed']:
   if r['panel']!=panel:continue
   seed=r['seed']
   for beta in ([0,.4] if (seed%2==0) else [.4,0]):
    subprocess.run([sys.executable,'replication.py','trial',str(panel),str(seed),str(beta)],check=True)
if __name__=='__main__':
 if sys.argv[1]=='replay':replay(Path(sys.argv[2]))
 elif sys.argv[1]=='score':
  result=analyze(Path(sys.argv[2]))
  Path(sys.argv[3]).write_text(json.dumps(result,indent=2))
  print('Completed pairs',result['pairs'],'equal-panel means',result['mean'])
 else:raise ValueError('use score or replay')
