"""Launch final validation and paired test only after all screening trials finish."""
import os,sys,subprocess,time,json,traceback
from pathlib import Path
def run(name,filename):
 print('running',name,time.strftime('%FT%TZ',time.gmtime()),flush=True)
 with open(name+'.log','w') as f:
  p=subprocess.Popen([sys.executable,'-u',filename],stdout=f,stderr=subprocess.STDOUT)
  Path(name+'.pid').write_text(str(p.pid))
  if p.wait()!=0:raise RuntimeError(name+' failed. Check '+name+'.log')
 print('completed',name,time.strftime('%FT%TZ',time.gmtime()),flush=True)
def main():
 while not Path('search.ok').exists():
  time.sleep(45)
 if not Path('lock.json').exists():run('finalists','finalists.py')
 if not Path('report.json').exists():
  run('score','evaluate.py')
  run('stats','statistics_asr.py')
 print('PRIMARY_DONE',flush=True)
if __name__=='__main__':main()
