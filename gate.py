"""Secondary development-driven extension. Gate by audio embeddings only.
The frozen 30-second encoder is shared between a backbone and its adapter.
"""
from adapter import *
from decoding import loadchunk,read_development,decode
from score_util import edit,totals,rates
from evaluate import pieces
from finalists import digest
import hashlib
from safetensors.torch import save_file,load_file
THRESHOLD=.90
L2=.01
def features(h):
 x=h.float()
 return torch.cat([x.mean(1),x.std(1,correction=0),x[:,:64].mean(1),x[:,:64].std(1,correction=0)],1)
def probabilities(stats,bank):
 z=((stats-bank['mean'])/bank['std']).clamp(-8,8)
 return (z @ bank['w']+bank['b']).sigmoid()
def route(h,bank):
 return probabilities(features(h),bank)>=THRESHOLD
def gate_weights(path):
 return load_file(str(path),device=DEVICE)
def fit_gate():
 out=Path('gate-study')
 out.mkdir(exist_ok=True)
 lock=json.loads(Path('lock.json').read_text())
 excluded=set(json.loads(Path('excluded.json').read_text()))
 rows=json.loads(Path('roster.json').read_text())
 fx=[];targets=[]
 for k in range(0,len(rows),48):
  keep=[i for i,r in enumerate(rows[k:k+48]) if r['split']=='train' and r['key'] not in excluded]
  if not keep:continue
  states=loadchunk(k)[keep].to(DEVICE)
  fx.append(features(states))
  targets.extend([int(rows[k+i]['group']=='far') for i in keep])
  if k%2400==0:print('summary features',k,flush=True)
 if len(targets)!=19702 or sum(targets)!=11668:raise ValueError('unexpected training composition')
 x=torch.cat(fx)
 y=torch.tensor(targets,device=DEVICE,dtype=torch.float32)
 bank={'mean':x.mean(0),'std':x.std(0).clamp_min(1e-4)}
 z=((x-bank['mean'])/bank['std']).clamp(-8,8)
 w=torch.zeros(z.shape[1],device=DEVICE,requires_grad=True)
 b=torch.zeros(1,device=DEVICE,requires_grad=True)
 opt=torch.optim.LBFGS([w,b],lr=1.,max_iter=140,line_search_fn='strong_wolfe',tolerance_change=1e-8)
 def compute():
  opt.zero_grad()
  f=fn.binary_cross_entropy_with_logits(z@w+b,y)+.5*L2*w.square().sum()
  f.backward()
  return f
 opt.step(compute)
 bank.update(w=w.detach(),b=b.detach())
 if not torch.isfinite(bank['w']).all():raise ValueError('invalid parameters')
 save_file({k:v.detach().cpu().contiguous() for k,v in bank.items()},str(out/'gate.safetensors'))
 spec=dict(primary_lock=digest(Path('lock.json')),code=digest(Path(__file__)),threshold=THRESHOLD,penalty=L2,
     digest=digest(out/'gate.safetensors'),train=len(targets),far=sum(targets),selection='adapter if p >= .90, backbone otherwise')
 (out/'lock.json').write_text(json.dumps(spec,indent=2))
 print('GATE_LOCKED',spec,flush=True)
def load_locked():
 p=Path('gate-study')
 lock=json.loads((p/'lock.json').read_text())
 if lock['primary_lock']!=digest(Path('lock.json')) or lock['code']!=digest(Path(__file__)) or lock['digest']!=digest(p/'gate.safetensors'):raise ValueError('wrong gate')
 return gate_weights(p/'gate.safetensors')
def development():
 from collections import Counter
 bank=load_locked()
 m,tok=init()
 sel=json.loads(Path('lock.json').read_text())['candidate']
 apply(m,sel['adapter'])
 rows,vec=read_development(json.loads(Path('roster.json').read_text()))
 ix=sorted(range(len(rows)),key=lambda j:rows[j]['dur'])
 votes=Counter();pairs=[];fallback=[];always=[]
 for i in range(0,len(ix),48):
  ids=ix[i:i+48]
  h=vec[ids].to(DEVICE,DTYPE)
  use=route(h,bank).tolist()
  scale(m,0.)
  base=decode(m,tok,h)
  scale(m,sel['strength'])
  alt=decode(m,tok,h)
  for j,b,a,u in zip(ids,base,alt,use):
   r=rows[j];g=r['group']
   if u:votes[g]+=1
   first=(g,*edit([r['ref']],b));second=(g,*edit([r['ref']],a))
   fallback.append(first);always.append(second)
   pairs.append(second if u else first)
  if i%480==0:print('gate validation',i+len(ids),flush=True)
 def summary(rows):
  counts=totals(rows)
  s=rates(counts)
  return dict(cer=s,criterion=.5*s['close']+.2*s['far']+.3*s['fleurs'],counts=counts)
 result={'routed':dict(votes),'base':summary(fallback),'always':summary(always),'conditional':summary(pairs)}
 (Path('gate-study')/'dev.json').write_text(json.dumps(result,indent=2))
 print('GATE_DEV',result,flush=True)
def route_test():
 from references import test_rows,EXPECTED
 bank=load_locked()
 model,_=init()
 enc=Encoder(model)
 folder=Path('gate-study/routes')
 folder.mkdir(exist_ok=True)
 storage={}
 def apply_batch(group,items):
  items.sort(key=lambda r:len(r[1]))
  flags={}
  for j in range(0,len(items),48):
   batch=items[j:j+48]
   codes=enc([next(pieces(x)) for k,x in batch])
   decisions=route(codes,bank).tolist()
   flags.update({k:b for (k,x),b in zip(batch,decisions)})
   if j%1920==0:print('routing',group,j+len(batch),flush=True)
  if len(flags)!=EXPECTED[group]:raise ValueError('missing route')
  tmp=folder/(group+'.tmp')
  tmp.write_text(json.dumps(flags))
  tmp.replace(folder/(group+'.json'))
 for g,k,_,_,raw in test_rows():
  if (folder/(g+'.json')).exists():continue
  x=resample(*raw) if isinstance(raw,tuple) else wav(raw)
  storage.setdefault(g,[]).append((k,x))
  if len(storage[g])==EXPECTED[g]:
   apply_batch(g,storage[g])
   del storage[g]
 assert not storage and len(list(folder.glob('*.json')))==6
 print('ROUTING_DONE',flush=True)
if __name__=='__main__':
 import sys
 for task in sys.argv[1:]:
  if task=='fit':fit_gate()
  elif task=='dev':development()
  elif task=='route':route_test()
  else:raise ValueError('unknown stage')
