"""Post hoc accounting of partitions. No ASR hypotheses or test metrics used."""
from index_fit import *
import hashlib
def audit():
 excluded=set(json.loads(Path('excluded.json').read_text()))
 used={r['id']:r['split'] for r in json.loads(Path('roster.json').read_text()) if r['group']!='fleurs' and r['key'] not in excluded}
 by=collections.defaultdict(set)
 keys=collections.defaultdict(set)
 for part in ['train','validation','test']:
  for f in folder(L).glob(part+'-*.parquet'):
   for ix,r in rows(f,['audio.path','speaker_id']):
    k=r['audio']['path']
    if part!='test' and k not in used:continue
    by[part].update(r['speaker_id'].split('&'))
    keys[part].add(k)
 data=json.loads(Path('roster.json').read_text())
 out={}
 for part in ['train','validation','test']:
  rr=[r for r in data if r['split']==part and r['key'] not in excluded]
  out[part]=dict(matched_lotus_files=len(keys[part]),lotus_speakers=len(by[part]))
  if rr:
   out[part].update(total=len(rr),channel_seconds=round(sum(r['dur'] for r in rr),3),by_group=dict(collections.Counter(r['group'] for r in rr)))
 for l,r in [('train','validation'),('train','test'),('validation','test')]:
  out[l+'_'+r]=dict(shared_lotus_speaker_labels=len(by[l]&by[r]),shared_lotus_files=len(keys[l]&keys[r]))
 if any(out[k]['shared_lotus_speaker_labels'] or out[k]['shared_lotus_files'] for k in ['train_validation','train_test','validation_test']):raise ValueError('overlap')
 Path('split_audit.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':audit()
