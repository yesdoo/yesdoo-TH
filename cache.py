from whisper_core import *
from index_fit import index_fit
import pyarrow.parquet as pq,random
from collections import defaultdict
def collect():
 index_fit()
 data=json.loads(Path('fit.json').read_text())
 rows=[]
 for part,n,f in [('validation',320,240),('train',6000,2200)]:
  ls=data[part]['lotus']
  for j,g in enumerate(ls[:n]):
   near=['con123','lav123','jbl']
   for m in (near if part=='validation' else [near[j%3]])+['bt3m','bt10m']:
    rows.append(dict(g[m],split=part))
  rows.extend(dict(r,split=part) for r in [v for v in data[part]['fleurs'] if v['dur']<=30][:f])
 if len({r['id'] for r in rows})!=len(rows):raise ValueError('duplicate ID')
 return rows
def audio(rows):
 split=defaultdict(list)
 for r in rows:
  f,j,i=r['ix']
  split[f,j].append((r['id'],i))
 out={}
 for (f,j),sel in split.items():
  col=pq.ParquetFile(f).read_row_group(j,columns=['audio'])['audio']
  for k,i in sel:
   out[k]=col[i].as_py()['bytes']
 return out
def main():
 start=time.time()
 rows=collect()
 print('recordings',len(rows),flush=True)
 model,tok=init()
 enc=Encoder(model)
 out=Path('encoded')
 out.mkdir(exist_ok=True)
 Path('roster.json').write_text(json.dumps(rows,ensure_ascii=False))
 bank=audio(rows)
 print('audio ready',len(bank),time.time()-start,flush=True)
 for k in range(0,len(rows),48):
  file=out/f'{k:06d}.pt'
  if file.exists(): continue
  xs=[wav(bank[r['id']]) for r in rows[k:k+48]]
  embs=enc(xs).cpu()
  if not torch.isfinite(embs).all():raise ValueError('NaN')
  torch.save(embs,file.with_suffix('.tmp'))
  file.with_suffix('.tmp').rename(file)
  if k%480==0:print('encoded',k+len(xs),'of',len(rows),round(time.time()-start,1),flush=True)
 Path('encoded.ok').touch()
 print('ENCODED',len(rows),flush=True)
if __name__=='__main__':main()
