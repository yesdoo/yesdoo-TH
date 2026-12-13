"""Measure the fixed secondary system from paired decoder counts and frozen audio-only decisions."""
from pathlib import Path
import json,hashlib,sys,tempfile
from statistics_asr import analyse,EXPECTED
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def run(root,dest):
 gate=root/'gate-study'
 lock=json.loads((gate/'lock.json').read_text())
 if lock['primary_lock']!=sha(root/'lock.json') or lock['code']!=sha(Path('gate.py')) or lock['digest']!=sha(gate/'gate.safetensors'):
  raise ValueError('invalid route provenance')
 (dest/'evaluated').mkdir(exist_ok=True,parents=True)
 (dest/'lock.json').write_bytes((root/'lock.json').read_bytes())
 masks={}
 with tempfile.TemporaryDirectory() as scratch:
  folder=Path(scratch)
  for k,n in EXPECTED.items():
   rows=json.loads((root/'evaluated'/(k+'.json')).read_text())
   flags=json.loads((gate/'routes'/(k+'.json')).read_text())
   if len(flags)!=n or set(flags)!={r[0] for r in rows}:raise ValueError('ID mismatch')
   if any(type(x)!=bool for x in flags.values()):raise ValueError('bad flag')
   compare=[];change=[]
   for row in rows:
    # Each system has both outcomes stored for this exact clip. The gate chooses without reading them.
    choice=row[4:] if flags[row[0]] else row[2:4]
    compare.append(row[:4]+choice)
    change.append(row[:2]+row[4:]+choice)
   (dest/'evaluated'/(k+'.json')).write_text(json.dumps(compare))
   (folder/(k+'.json')).write_text(json.dumps(change))
   masks[k]=sum(flags.values())
  a=analyse(dest/'evaluated');b=analyse(folder)
 values={'routed':masks,'vs_base':a,'vs_always':b,'gate_lock':sha(gate/'lock.json')}
 (dest/'report.json').write_text(json.dumps(values,indent=2))
 return values
if __name__=='__main__':print(run(Path(sys.argv[1]),Path(sys.argv[2])))
