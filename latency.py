"""Measure real batch-one inference with one route per clip, using the already selected system.
Usage after the two evaluations: python latency.py --rounds N
"""
from pathlib import Path
import json,sys,time,random,hashlib,argparse
from adapter import init,wav,Encoder,apply,scale,resample
from evaluate import pieces,check
from references import EXPECTED,test_rows
from score_util import edit
from gate import load_locked,route
from beam5 import decode5
import torch
import numpy as np
SEED=261205198
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(data):
 tmp=Path('latency.tmp')
 tmp.write_text(json.dumps(data,indent=2))
 tmp.replace('latency.json')
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--until',type=float,default=float('inf'))
 parser.add_argument('--rounds',type=int,default=480,choices=range(1,481),metavar='1..480')
 args=parser.parse_args()
 assert torch.cuda.is_available()
 lock=json.loads(Path('lock.json').read_text())
 check(lock)
 sel=lock['candidate']
 spec=json.loads(Path('beam-study/protocol.json').read_text())
 assert spec['code']==sha(Path('beam5.py')) and spec['primary_lock']==sha(Path('lock.json'))
 assert spec['route_lock']==sha(Path('gate-study/lock.json'))
 seed=random.Random(SEED)
 ref={};subset={};clips={}
 for g,n in EXPECTED.items():
  flags=json.loads((Path('gate-study/routes')/(g+'.json')).read_text())
  rows=json.loads((Path('beam-study/evaluated')/(g+'.json')).read_text())
  assert len(flags)==len(rows)==n
  for k,c,e1,l1,e2,l2 in rows:
   ref[g,k]=(flags[k],(e2,l2) if flags[k] else (e1,l1))
  subset[g]=seed.sample(sorted(flags),480)[:args.rounds]
 selected={(g,k) for g in EXPECTED for k in subset[g]}
 for g,k,_,refs,raw in test_rows():
  if (g,k) in selected:
   x=resample(*raw) if isinstance(raw,tuple) else wav(raw)
   clips[g,k]=(refs,x)
 assert set(clips)==selected
 print('Clips ready',len(clips),flush=True)
 m,tok=init()
 bank=load_locked()
 enc=Encoder(m)
 apply(m,sel['adapter'])
 def infer(x):
  part=pieces(x)
  h=enc([next(part)])
  active=bool(route(h,bank).item())
  scale(m,sel['strength'] if active else 0.)
  text=decode5(m,tok,h)[0]
  for seg in part:text+=decode5(m,tok,enc([seg]))[0]
  return active,text
 for g in EXPECTED:infer(clips[g,subset[g][0]][1])
 torch.cuda.synchronize()
 torch.cuda.reset_peak_memory_stats()
 stat={g:dict(n=0,gate_changes=0,count_changes=0,edits_single=0,edits_batch=0) for g in EXPECTED}
 results=[];audio=0.
 metadata=dict(seed=SEED,code=sha(Path(__file__)),gpu=torch.cuda.get_device_name(0),protocol=spec)
 for i in range(args.rounds):
  if time.time()>args.until-15:break
  for g in EXPECTED:
   k=subset[g][i]
   refs,x=clips[g,k]
   torch.cuda.synchronize()
   t=time.perf_counter()
   active,txt=infer(x)
   torch.cuda.synchronize()
   dt=time.perf_counter()-t
   results.append(dt)
   audio+=len(x)/16000
   decision,counts=ref[g,k]
   measured=tuple(edit(refs,txt))
   r=stat[g]
   r['n']+=1
   r['gate_changes']+=int(active!=decision)
   r['count_changes']+=int(counts!=measured)
   r['edits_single']+=int(measured[0])
   r['edits_batch']+=int(counts[0])
  if (i+1)%5==0 or i==0 or i==args.rounds-1 or time.time()>args.until-15:
   data=dict(metadata,domains=stat,rounds=i+1,n=len(results),audio_seconds=audio,seconds=sum(results),median=float(np.median(results)),p95=float(np.quantile(results,.95)),speed=audio/sum(results),peak_mib=torch.cuda.max_memory_allocated()/1048576)
   save(data)
   print('LATENCY',len(results),round(data['speed'],2),flush=True)
 print('TIMING_COMPLETE',flush=True)
if __name__=='__main__':main()
