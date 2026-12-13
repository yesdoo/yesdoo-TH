"""Public test material for one locked comparison. No test data in model selection."""
from index_fit import folder
from download import V,G,L,I,F
import io,json,tarfile,re
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from collections import Counter
from score_util import norm
EXPECTED={'fleurs':1021,'isan':499,'tvspeech':570,'gs2':8823,'close':16548,'far':11032}
WEIGHTS=dict(zip(EXPECTED,[.15,.15,.175,.175,.25,.10]))
def parquet(repo):
 for f in sorted(folder(repo).glob('test-*.parquet')):
  if '.part.' in str(f):continue
  pf=pq.ParquetFile(f)
  for i in range(pf.num_row_groups):
   table=pf.read_row_group(i)
   for j in range(len(table)):
    if repo==I:
     record={k:table[k][j].as_py() for k in ['id','duration','thai_spelling','isan_spelling']}
     a=table['audio'][j]
     record['audio']=(a['array'].values.to_numpy(),a['sampling_rate'].as_py())
     yield record
    else:yield table.slice(j,1).to_pylist()[0]
def allowed(name):return set(Path(name+'.ids').read_text().splitlines())
def test_rows():
 for r in parquet(F):
  a=r['audio'];k=Path(a['path']).name
  yield 'fleurs',k,k,[r['raw_transcription']],a['bytes']
 incl=allowed('isan')
 for r in parquet(I):
  k=r['id']+'.wav'
  refs=[s for s in [r['thai_spelling'],r['isan_spelling']] if s and norm(s)]
  if k not in incl:
   if refs:raise ValueError('unexplained missing Isan clip')
   continue
  if not refs:raise ValueError('no Isan reference')
  yield 'isan',k,k,refs,r['audio']
 for i,r in enumerate(parquet(V)):
  k=r['audio_id']
  yield 'tvspeech',str(i)+'.wav',k.rsplit('_',2)[0],[r['sentence']],r['audio']['bytes']
 root=folder(G)
 refs=dict(line.split('\t',1) for line in (root/'test.tsv').read_text().splitlines() if line.strip())
 with tarfile.open(root/'test.tar.gz','r|gz') as f:
  for ent in f:
   if ent.isfile() and ent.name.endswith('.wav'):
    k=Path(ent.name).name
    yield 'gs2',k,k.split('-')[0],[refs[Path(k).stem]],f.extractfile(ent).read()
 for r in parquet(L):
  k=Path(r['audio']['path']).name
  g='far' if r['mic'] in ['bt3m','bt10m'] else 'close'
  yield g,k,k.split('_')[1],[r['sentence']],r['audio']['bytes']
def audit():
 ids={k:set() for k in EXPECTED}
 support={k:set() for k in EXPECTED}
 no_ref=Counter()
 for g,k,c,r,a in test_rows():
  if k in ids[g]:raise ValueError(f'duplicate audio id in {g}')
  ids[g].add(k);support[g].add(c)
  if not any(norm(s) for s in r):no_ref[g]+=1
 counts={k:len(v) for k,v in ids.items()}
 print('coverage',counts,'empty',dict(no_ref),'clusters',{k:len(v) for k,v in support.items()},flush=True)
 if counts!=EXPECTED:raise ValueError('missing test material')
 for k,p in [('isan','isan'),('fleurs','fleurs'),('gs2','gs2'),('tvspeech','tv')]:
  if ids[k]!=allowed(p):raise ValueError('missing IDs '+k)
 if ids['far'] & allowed('lotus_bt10m')!=allowed('lotus_bt10m'):raise ValueError('far channel mismatch')
 print('MANIFEST_OK',flush=True)
if __name__=='__main__':audit()
