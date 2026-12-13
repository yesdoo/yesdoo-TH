"""Verify the published counts, model selection, masks and paired intervals offline.

The checks reproduce the arithmetic from edit counts. To validate the actual
decodes separately, follow the full inference instructions and fetch models.
"""
from pathlib import Path
import json,tempfile,shutil,hashlib
import numpy as np
from statistics_asr import analyse
from route_results import run as routing,sha
from compare_models import run as compare

def read(p):return json.loads(p.read_text())
def ensure(ok,label):
 if not ok:raise ValueError(label)
def equal(x,y,path='report'):
 if type(x)==dict:
  ensure(type(y)==dict and set(x)==set(y),path+'/fields')
  for k in x:equal(x[k],y[k],path+'/'+str(k))
 elif type(x)==list:
  ensure(type(y)==list and len(x)==len(y),path+'/length')
  for i,(a,b) in enumerate(zip(x,y)):equal(a,b,path+'/'+str(i))
 elif type(x)==float:
  ensure(np.isclose(x,y,rtol=0,atol=1e-9),path)
 else:ensure(x==y,path)
def main():
 root=Path('evidence')
 lock=read(root/'lock.json')
 for name,value in lock['source_hashes'].items():ensure(sha(Path(name))==value,name)
 ensure(lock['candidate']==read(Path('selection.json')),'selection')
 ensure(lock['candidate']['sha256']==sha(Path('adapter.safetensors')),'adapter')
 equal(read(root/'report.json'),analyse(root/'evaluated'))
 rows=[read(p) for p in (root/'experiments').glob('full-*.json')]
 ensure(len(rows)==15 and min(r['score']['criterion'] for r in rows)==lock['candidate']['score']['criterion'],'development')
 print('Validated selection, primary weights, scorer and paired main results.')
 with tempfile.TemporaryDirectory() as d:
  work=Path(d)
  gate=work/'conditional'
  equal(read(root/'gate-study/report.json'),routing(root,gate))
  for precision in ['FP32','INT8']:
   p=work/precision
   p.mkdir()
   shutil.copy(root/('paxa-'+precision+'-counts.jsonl'),p/'counts.jsonl')
   shutil.copy(root/('paxa-'+precision+'-inference.json'),p/'details.json')
   ensure(sha(Path('reference_paxa.py'))==read(p/'details.json')['reference_script'],'reference code')
   for source,folder in [(root,root),(gate,root/'gate-study')]:
    equal(read(folder/('paxa-'+precision+'.json')),compare(p,source))
  print('Validated audio decisions and local Paxa comparisons.')
  if (root/'beam-study').is_dir():
   from beam_results import measure
   actual=root/'beam-study'
   proxy=work/'five'
   proxy.mkdir()
   for name in ['protocol.json','report.json']:shutil.copy(actual/name,proxy)
   shutil.copytree(actual/'evaluated',proxy/'evaluated')
   shutil.copytree(root/'gate-study',proxy/'gate-study')
   shutil.copy(root/'lock.json',proxy/'lock.json')
   details=measure(root,proxy,work/'calc')
   equal(read(actual/'beam-results.json'),details)
   reference=read(actual/'paxa-comparisons.json')
   for label,arm in [('always',proxy),('conditional',work/'calc'/'route5')]:
    equal(reference[label],compare(work/'FP32',arm)['paxa_vs_adapter'])
   print('Validated five-beam results and contrasts.')
  if (root/'replications/summary.json').is_file():
   from repeat_analysis import analyze
   equal(read(root/'replications/summary.json'),analyze(root/'replications'))
   print('Validated all matched replication summaries.')
 print('All arithmetic checks passed. Raw audio and recognition were not rerun.')
if __name__=='__main__':main()
