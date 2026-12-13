import json, pyarrow.parquet as pq, re, collections, random, sys
from pathlib import Path
from download import L,F
def folder(repo): return Path('inputs')/repo.split('/')[-1]
def rows(file,cols):
 reader=pq.ParquetFile(file)
 for j in range(reader.num_row_groups):
  for i,r in enumerate(reader.read_row_group(j,columns=cols).to_pylist()):
   yield (str(file),j,i),r
def index_fit():
 result={}
 seen=set()
 for part in ['validation','train']:
  groups=collections.defaultdict(dict)
  speakers=set()
  for f in sorted(folder(L).glob(f'{part}*.parquet')):
   if '.part.' in str(f):continue
   for ix,r in rows(f,['audio.path','speaker_id','mic','duration','sentence']):
    path=r['audio']['path']
    match=re.fullmatch(r'Hijack_S(\d+)_T(\d+)_(\w+)_chunk(\d+)\.wav',path)
    if not match:raise ValueError(path)
    s,t,m,c=match.groups()
    assert m.lower()==r['mic']
    k=f'{s}/{t}/{c}'
    if part=='train' and seen.intersection(r['speaker_id'].split('&')):continue
    if m.lower() in groups[k]: raise ValueError('duplicate')
    groups[k][m.lower()]=dict(ix=ix,ref=r['sentence'],dur=r['duration'],id=path,mic=r['mic'],key=k,group='far' if m.lower() in ('bt3m','bt10m') else 'close')
    speakers.update(r['speaker_id'].split('&'))
  print(part,len(groups),len(speakers),collections.Counter(len(g) for g in groups.values()),flush=True)
  if part=='train':print('overlap speakers',len(seen & speakers),sorted(seen&speakers)[:5],flush=True)
  if seen & speakers: raise ValueError('shared speaker')
  seen.update(speakers)
  if (part=='validation' and len(groups)!=2618) or len(groups)<2000: raise ValueError('missing samples')
  if not all(len(g)==5 for g in groups.values()): raise ValueError('unmatched')
  for k,group in groups.items():
   if len({r['ref'] for r in group.values()})!=1:raise ValueError('transcript mismatch')
  fl=[]
  for f in sorted(folder(F).glob(f'{part}*.parquet')):
   if '.part.' in str(f):continue
   for ix,r in rows(f,['audio.path','raw_transcription','transcription','num_samples']):
    fl.append(dict(ix=ix,ref=r['raw_transcription'],dur=r['num_samples']/16000,id=r['audio']['path'],mic='read',group='fleurs',key=r['audio']['path']))
  random.Random(20261212).shuffle(fl)
  print('fleurs',part,len(fl),flush=True)
  keys=sorted(groups)
  random.Random(20261212).shuffle(keys)
  result[part]=dict(lotus=[groups[k] for k in keys],fleurs=fl)
 Path('fit.json').write_text(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':index_fit()
