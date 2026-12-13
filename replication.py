"""Prospective paired replication. No test scores, test transcripts or selected adapter enter this study."""
import os,time,subprocess,sys,json,math,statistics,random,hashlib
from pathlib import Path
from collections import defaultdict
ROOT=Path.cwd()
DATA=ROOT/'replications'
WORK=ROOT/'extra-fit'
def tracking(data,file):
 tmp=file.with_suffix('.tmp')
 tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False))
 tmp.replace(file)
def design():
 from index_fit import folder,rows
 from download import L
 source=json.loads((ROOT/'fit.json').read_text())
 avoid=set()
 active=defaultdict(set)
 for part in ['test','validation','train']:
  for path in sorted(folder(L).glob(part+'-*.parquet')):
   for ix,row in rows(path,['audio.path','speaker_id']):
    labels=row['speaker_id'].split('&')
    if part!='train':avoid.update(labels)
    else:active[row['audio']['path'].split('_')[1][1:]].update(labels)
 affected={k for k,v in active.items() if v & avoid}
 items=[g for g in source['train']['lotus'][6000:] if g['bt3m']['key'].split('/')[0] not in affected]
 valid=source['validation']['lotus'][320:]
 tr=[x for x in source['train']['fleurs'] if x['dur']<=30][:2200]
 va=[x for x in source['validation']['fleurs'] if x['dur']<=30][240:]
 pool=5*min(1040,len(items)//15)
 nread=min(60,len(va)//3)
 assert pool>4000 and nread>0 and len(valid)==2298
 spec=dict(meeting_keys_per_panel=pool,read_per_panel=nread,training_read_pool=len(tr),development_keys_per_panel=766,panels=3,excluded_meeting_count=len(affected),seed_start=41700)
 if len({g['bt3m']['key'] for g in items})!=len(items):raise ValueError('duplicate keys')
 if len({g['bt3m']['key'] for g in valid})!=len(valid):raise ValueError('duplicate dev keys')
 return items,valid,tr,va,spec
def setup_panel(panel):
 import torch
 from cache import audio,init,Encoder,wav
 items,valid,tr,va,spec=design()
 q=spec['meeting_keys_per_panel'];r=spec['read_per_panel']
 entries=[]
 for split,selected,read_data in [
    ('validation',valid[766*panel:766*(panel+1)],va[r*panel:r*(panel+1)]),
    ('train',items[q*panel:q*(panel+1)],tr)]:
  for j,g in enumerate(selected):
   near=['con123','lav123','jbl']
   for mic in (near if split=='validation' else [near[j%3]])+['bt3m','bt10m']:
    entries.append(dict(g[mic],split=split))
  entries.extend(dict(e,split=split) for e in read_data)
 if {r['key'] for r in entries} & {r['key'] for r in json.loads((ROOT/'roster.json').read_text()) if r['group']!='fleurs'}:
  raise ValueError('meeting overlap with primary')
 if len({r['id'] for r in entries})!=len(entries):raise ValueError('duplicate recording')
 # Work subdirectory contains only generated secondary features and adapters. Base inputs stay read-only.
 WORK.mkdir(exist_ok=True)
 if not (WORK/'inputs').exists():(WORK/'inputs').symlink_to(ROOT/'inputs',target_is_directory=True)
 os.chdir(WORK)
 if not Path('excluded.json').exists():Path('excluded.json').write_text('[]')
 tracking(entries,Path('roster.json'))
 marker=Path('panel.txt')
 enc=Path('encoded')
 enc.mkdir(exist_ok=True)
 if marker.exists() and marker.read_text()!=str(panel):
  for f in enc.glob('*.pt'):f.unlink()
  for f in enc.glob('*.tmp'):f.unlink()
 marker.write_text(str(panel))
 ms=DATA/f'panel-{panel}'
 ms.mkdir(exist_ok=True,parents=True)
 tracking(dict(spec,rows=len(entries),roster_hash=hashlib.sha256(Path('roster.json').read_bytes()).hexdigest()),ms/'partition.json')
 todo=[i for i in range(0,len(entries),48) if not (enc/f'{i:06d}.pt').exists()]
 if not todo:return
 model,tok=init();extractor=Encoder(model)
 bank=audio(entries)
 start=time.time()
 for k in todo:
  dest=enc/f'{k:06d}.pt'
  vectors=extractor([wav(bank[row['id']]) for row in entries[k:k+48]]).cpu()
  if not torch.isfinite(vectors).all():raise ValueError('nonfinite encoder output')
  torch.save(vectors,dest.with_suffix('.tmp'))
  dest.with_suffix('.tmp').rename(dest)
  if k%960==0:print('replication cache',panel,k,len(entries),round(time.time()-start),flush=True)
def trial(panel,seed,beta):
 from optimize import run,read_development,assess,init
 dest=DATA/f'panel-{panel}'
 spec=json.loads((dest/'partition.json').read_text())
 os.chdir(WORK)
 Path('experiments').mkdir(exist_ok=True)
 if Path('panel.txt').read_text()!=str(panel):raise ValueError('wrong panel cache')
 if hashlib.sha256(Path('roster.json').read_bytes()).hexdigest()!=spec['roster_hash']:raise ValueError('wrong panel roster')
 if seed<0:
  if not (dest/'base.json').exists():
   model,tok=init()
   dev=read_development(json.loads(Path('roster.json').read_text()))
   tracking(assess(model,tok,dev,0),dest/'base.json')
  return
 ident=f'panel{panel}_s{seed}_b{int(beta*100)}'
 target=dest/f'{ident}.json'
 if target.exists():return
 n=spec['meeting_keys_per_panel']
 start=time.time()
 run(ident,seed,n//5,.00006,beta,.45,rank=16,n=5,read=2,mini=0,subset=n)
 record=json.loads((Path('experiments')/ident/f'step-{n//5}.json').read_text())
 tracking(dict(record,seed=seed,beta=beta,seconds=round(time.time()-start,2)),target)
def execute(*args):
 subprocess.run([sys.executable,'-u',str(ROOT/'replication.py'),*map(str,args)],check=True)
def run_panels(end,first):
 DATA.mkdir(exist_ok=True)
 for panel in range(first,3):
  start=time.time()
  stop=start+(end-start)/(3-panel)
  if stop-start<1650:break
  print('panel',panel,'budget_s',round(stop-start),flush=True)
  execute('cache',panel)
  execute('trial',panel,-1,0.)
  durations=[]
  for i in range(40):
   seed=41700+100*panel+i
   dest=DATA/f'panel-{panel}'
   existing=list(dest.glob(f'panel{panel}_s{seed}_*.json'))
   if len(existing)==2:continue
   expected=statistics.median(durations[-4:]) if durations else 1150
   if time.time()+max(450,expected*.94)>stop:break
   t=time.time()
   for b in ([0.,.4] if i%2==0 else [.4,0.]):
    if time.time()>end-120:return
    execute('trial',panel,seed,b)
   durations.append(time.time()-t)
   print('PAIR_DONE',panel,seed,round(durations[-1]),flush=True)
 print('REPLICATIONS_FINISHED',flush=True)
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='design':print(design()[-1],flush=True)
 if mode=='cache':setup_panel(int(sys.argv[2]))
 if mode=='trial':trial(int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]))
 if mode=='panels':run_panels(float(sys.argv[2]),int(sys.argv[3]))
