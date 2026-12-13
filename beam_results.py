"""Verify the five-beam study and contrast its edit counts with greedy decoding."""
from pathlib import Path
import sys,json,tempfile
from route_results import run,sha
from statistics_asr import analyse,EXPECTED
from compare_models import run as compare
def contrast(greedy,beam,offset):
 with tempfile.TemporaryDirectory() as tmp:
  for name,count in EXPECTED.items():
   leaf=name+'.json'
   a=json.loads((greedy/'evaluated'/leaf).read_text())
   b=json.loads((beam/'evaluated'/leaf).read_text())
   if len(a)!=count or len(b)!=count:raise ValueError('coverage')
   out=[]
   for x,y in zip(a,b):
    if x[:2]!=y[:2]:raise ValueError('unpaired')
    out.append(x[:2]+x[offset:offset+2]+y[offset:offset+2])
   (Path(tmp)/leaf).write_text(json.dumps(out))
  return analyse(Path(tmp))
def measure(root,study,output):
 output.mkdir(exist_ok=True,parents=True)
 lock=json.loads((study/'protocol.json').read_text())
 assert lock==dict(beams=5,repeat_ngram=16,primary_lock=sha(root/'lock.json'),code=sha(Path('beam5.py')),route_lock=sha(root/'gate-study'/'lock.json'))
 assert analyse(study/'evaluated')==json.loads((study/'report.json').read_text())
 if not (study/'lock.json').exists():(study/'lock.json').symlink_to((root/'lock.json').resolve())
 if not (study/'gate-study').exists():(study/'gate-study').symlink_to((root/'gate-study').resolve())
 assert sha(study/'lock.json')==lock['primary_lock'] and sha(study/'gate-study'/'lock.json')==lock['route_lock']
 d1=output/'route1'
 d5=output/'route5'
 run(root,d1)
 routed=run(study,d5)
 delta=dict(base=contrast(root,study,2),always=contrast(root,study,4),conditional=contrast(d1,d5,4))
 res=dict(gate=routed,beam_minus_greedy=delta)
 (output/'beam-results.json').write_text(json.dumps(res,indent=2))
 return res
if __name__=='__main__':measure(*map(Path,sys.argv[1:]))
