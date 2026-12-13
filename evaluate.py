"""Paired, offline test pass. Only run after the development lock has been saved."""
from adapter import *
from references import test_rows,EXPECTED,WEIGHTS,audit
from decoding import decode
from score_util import edit,totals,rates,norm
from finalists import digest
from collections import defaultdict
import gc
def pieces(x):
 # Only the few recordings longer than 30 s require segmentation. Choose a quiet cut near 25 s.
 while len(x)>480000:
  a=x[22*16000:28*16000].reshape(-1,800)
  cut=22*16000+int(np.argmin((a*a).mean(1)))*800+400
  yield x[:cut]
  x=x[cut:]
 yield x
def check(lock):
 r=lock['candidate']
 if r['sha256']!=digest(r['adapter']):raise ValueError('candidate mismatch')
 if any(digest(Path(k))!=v for k,v in lock['source_hashes'].items()):raise ValueError('code mismatch')
def decode_batch(m,tok,enc,waves,strength):
 h=enc(waves)
 scale(m,0)
 first=decode(m,tok,h)
 scale(m,strength)
 second=decode(m,tok,h)
 if len(first)!=len(second) or len(first)!=len(waves):raise ValueError('batch size')
 return first,second
def test():
 start=time.time()
 lockpath=Path('lock.json')
 lock=json.loads(lockpath.read_text())
 check(lock)
 fingerprint=digest(lockpath)
 entry=lock['candidate']
 root=Path('evaluated')
 root.mkdir(exist_ok=True)
 stamp=root/'fingerprint.txt'
 identity=fingerprint+' '+digest(Path(__file__))
 if stamp.exists() and stamp.read_text()!=identity:raise ValueError('different run')
 stamp.write_text(identity)
 audit()
 m,tok=init()
 apply(m,entry['adapter'])
 enc=Encoder(m)
 def process(g,items):
  trace=[]
  print('begin',g,len(items),flush=True)
  if len(items)!=EXPECTED[g]:raise ValueError('incomplete group')
  rootg=root/g
  rootg.mkdir(exist_ok=True)
  items.sort(key=lambda r:len(r[3]))
  for i in range(0,len(items),48):
   chunk=items[i:i+48]
   p=rootg/f'{i:06d}.json'
   if not p.exists():
    waves=[];ix=[]
    for j,(key,c,refs,x) in enumerate(chunk):
     for w in pieces(x):waves.append(w);ix.append(j)
    pred=[['',''] for r in chunk]
    for b in range(0,len(waves),48):
     hyps=decode_batch(m,tok,enc,waves[b:b+48],entry['strength'])
     for j,a,z in zip(ix[b:b+48],*hyps):
      pred[j][0]+=a
      pred[j][1]+=z
    details=[]
    for (key,c,refs,x),pair in zip(chunk,pred):
     vals=[edit(refs,h) for h in pair]
     details.append([key,c,vals[0][0],vals[0][1],vals[1][0],vals[1][1]])
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(details))
    tmp.replace(p)
   scored=json.loads(p.read_text())
   if [row[0] for row in scored]!=[r[0] for r in chunk]:raise ValueError('bad checkpoint')
   trace.extend(scored)
   if i%480==0:print('evaluated',g,len(trace),'/',len(items),'elapsed seconds',round(time.time()-start),flush=True)
  if len(set(row[0] for row in trace))!=len(trace):raise ValueError('duplicate')
  (root/(g+'.json')).write_text(json.dumps(trace))
  print('complete',g,len(trace),flush=True)
 collected=defaultdict(list)
 for g,k,c,r,raw in test_rows():
  x=resample(*raw) if isinstance(raw,tuple) else wav(raw)
  collected[g].append((k,c,r,x))
  if len(collected[g])==EXPECTED[g]:
   process(g,collected[g])
   del collected[g]
   gc.collect()
 if collected: raise ValueError('missing clips')
 print('TEST_COMPLETE',fingerprint,flush=True)
if __name__=='__main__':test()
