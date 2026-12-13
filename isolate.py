"""Identify adaptation rows that share a LOTUSDIS speaker label with the evaluation partitions."""
from index_fit import *
from collections import defaultdict
def isolate():
 meta=defaultdict(set)
 forbidden=set()
 keys={r['id']:r['key'] for r in json.loads(Path('roster.json').read_text()) if r['split']=='train' and r['group']!='fleurs'}
 for split in ('test','validation','train'):
  for f in sorted(folder(L).glob(split+'-*.parquet')):
   for ix,r in rows(f,['audio.path','speaker_id']):
    path=r['audio']['path']
    if split!='train':forbidden.update(r['speaker_id'].split('&'))
    elif path in keys:meta[keys[path]].update(r['speaker_id'].split('&'))
 assert len(meta)==6000
 block={k for k,v in meta.items() if v&forbidden}
 sessions={k.split('/')[0] for k in block}
 # Exclude all training meetings with an overlapping speaker label, including other channels and participants.
 remove={k for k in meta if k.split('/')[0] in sessions}
 keep=set(meta)-remove
 assert not set().union(*(meta[k] for k in keep)) & forbidden
 Path('excluded.json').write_text(json.dumps(sorted(remove)))
 print('excluded',len(remove),'sessions',len(sessions),'retained',len(keep),flush=True)
if __name__=='__main__':isolate()
