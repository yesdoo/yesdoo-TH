"""Recompute paired contrasts from per-utterance edit counts only. No model weights or transcripts."""
from pathlib import Path
import hashlib,json,argparse,sys,tempfile
from statistics_asr import analyse,EXPECTED,WEIGHTS
def run(refdir,submitted):
 detail=json.loads((refdir/'details.json').read_text())
 if detail['scorer']!=hashlib.sha256(Path('score_util.py').read_bytes()).hexdigest():raise ValueError('Paxa scorer mismatch')
 lock=json.loads((submitted/'lock.json').read_text())
 if lock['source_hashes']['score_util.py']!=detail['scorer']:raise ValueError('cross-model scorer mismatch')
 lookup={}
 for line in (refdir/'counts.jsonl').read_text().splitlines():
  g,k,c,e,n,s,long=json.loads(line)
  if (g,k) in lookup: raise ValueError('duplicate reference')
  lookup[g,k]=(c,e,n,long)
 if len(lookup)!=sum(EXPECTED.values()):raise ValueError('incomplete reference')
 results={'reference':detail}
 for tag,offset in [('paxa_vs_base',2),('paxa_vs_adapter',4)]:
  with tempfile.TemporaryDirectory() as tmp:
   d=Path(tmp)
   alt=0.
   for g,w in WEIGHTS.items():
    model=json.loads((submitted/'evaluated'/(g+'.json')).read_text())
    pairs=[];e_total=0;n_total=0
    for row in model:
     k,c=row[:2]
     cohort,e,n,long=lookup[g,k]
     if cohort!=c or (n!=row[offset+1] and g!='isan'):raise ValueError('unpaired '+k)
     pairs.append([k,c,e,n,row[offset],row[offset+1]])
     e_total+=long[0] if long else e
     n_total+=long[1] if long else n
    alt+=w*100*e_total/n_total
    (d/(g+'.json')).write_text(json.dumps(pairs))
   results[tag]=analyse(d)
   results['paxa_without_splitting_long_clips']=alt
   print(tag,results[tag]['base'],results[tag]['adapted'],results[tag]['delta'],results[tag]['interval'])
 (refdir/'comparison.json').write_text(json.dumps(results,indent=2))
 return results
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
