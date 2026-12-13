"""Select LoRA weights on validation data only. Input is a single, frozen encoder cache."""
from adapter import *
from decoding import assess,loadchunk,read_development
import random,sys,gc,hashlib
from functools import lru_cache
from collections import Counter
D=Path('experiments')
D.mkdir(exist_ok=True)
def output(p,obj):
 tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1))
 tmp.replace(p)
def save_log(row):
 with (D/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 print('DEV',row['exp'],row['step'],row['score']['cer'],row['score']['criterion'],flush=True)
class Pool:
 def __init__(self,roster,tok):
  self.rows=roster
  self.tokens=[BOS+tok.encode(r['ref'].strip(),add_special_tokens=False)+[EOS] for r in roster]
  excluded=set(json.loads(Path('excluded.json').read_text()))
  self.excluded=excluded
  self.meeting=[];self.read=[]
  for i,r in enumerate(roster):
   if r['split']!='train' or r['key'] in excluded:continue
   if r['group']=='close':
    if not all(roster[j]['key']==r['key'] and self.tokens[j]==self.tokens[i] for j in [i+1,i+2]): raise ValueError('alignment')
    if 5<len(self.tokens[i])<420:self.meeting.append(i)
   elif r['group']=='fleurs' and 5<len(self.tokens[i])<420:self.read.append(i)
  print('paired train keys',len(self.meeting),'read',len(self.read),flush=True)
 @lru_cache(maxsize=510)
 def chunk(self,start):
  path=Path(f'encoded/{start:06d}.pt')
  if not path.exists():raise RuntimeError(f'cache not yet ready {start}')
  return torch.load(path,mmap=True,weights_only=True,map_location='cpu')
 def batch(self,ix):
  if any(self.rows[i]['split']!='train' or self.rows[i]['key'] in self.excluded for i in ix):raise ValueError('training leakage')
  x=torch.stack([self.chunk(i//48*48)[i%48] for i in ix]).to(DEVICE,dtype=DTYPE)
  ids=nn.utils.rnn.pad_sequence([torch.tensor(self.tokens[i]) for i in ix],batch_first=True,padding_value=-100).to(DEVICE)
  return x,ids
def logits(m,x,ids):
 inp=ids[:,:-1].masked_fill(ids[:,:-1]<0,EOS)
 h=m.model.decoder(input_ids=inp,encoder_hidden_states=x,use_cache=False,return_dict=True).last_hidden_state
 return m.proj_out(h[:,3:,:])
def loss(m,x,ids,npairs,beta,anchor):
 # The near and two far views of each spoken span have the same targets and decoder positions.
 n=npairs
 labels=ids[:,4:]
 mask=labels.ne(-100)
 if beta or anchor:
  scale(m,0)
  with torch.no_grad():
   ref=logits(m,x,ids).float()
   teacher=torch.softmax(ref,dim=-1)
   del ref
  scale(m,1.)
 z=logits(m,x,ids).float()
 hard=fn.cross_entropy(z.flatten(0,1),labels.flatten(),reduction='none').view_as(labels)
 if beta or anchor:
  logp=fn.log_softmax(z,dim=-1)
  own=-(teacher*logp).sum(-1)
  hard=(1.-anchor)*hard+anchor*own
  if beta:
   paired=-(teacher[:n].repeat(2,1,1)*logp[n:3*n]).sum(-1)
   hard=torch.cat([hard[:n],hard[n:3*n]*(1.-beta)+paired*beta,hard[3*n:]],dim=0)
 return ((hard*mask).sum(1)/mask.sum(1)).mean()
def run(exp,seed,steps,lr,beta,anchor,rank=16,n=6,read=2,mini=80,checkpoints=None,subset=6000):
 start=time.time()
 rng=random.Random(seed)
 torch.manual_seed(seed)
 m,tok=init();attach(m,rank)
 roster=json.loads(Path('roster.json').read_text())
 dev=read_development(roster)
 pool=Pool(roster,tok)
 opt=torch.optim.AdamW(list(params(m).values()),lr=lr,weight_decay=.01,fused=DEVICE=='cuda')
 out=D/exp
 out.mkdir(exist_ok=True)
 if (out/'done').exists():return
 settings={k:v for k,v in locals().items() if k in 'exp seed steps lr beta anchor rank n read mini checkpoints subset'.split()}
 output(out/'config.json',settings)
 print('start',settings,'parameters',sum(p.numel() for p in params(m).values()),flush=True)
 def shuffled(ix):
  while True:
   y=ix[:]
   rng.shuffle(y)
   yield from y
 meet=shuffled(pool.meeting[:subset]);readids=shuffled(pool.read)
 for step in range(1,steps+1):
  idx=[next(meet) for _ in range(n)]
  order=idx+[j+1 for j in idx]+[j+2 for j in idx]+[next(readids) for _ in range(read)]
  x,ids=pool.batch(order)
  opt.param_groups[0]['lr']=lr*min(1.,step/20)*(.2+.8*math.cos(.5*math.pi*(step-1)/steps)**2)
  l=loss(m,x,ids,n,beta,anchor)
  if not torch.isfinite(l):raise ValueError('nonfinite')
  opt.zero_grad(set_to_none=True)
  l.backward()
  gn=nn.utils.clip_grad_norm_(list(params(m).values()),1.,error_if_nonfinite=True)
  opt.step()
  del x,ids
  if step==1 or step%50==0:print('step',exp,step,'loss',round(float(l.detach()),4),'grad',round(float(gn),4),'seconds',round(time.time()-start,1),flush=True)
  if step in (checkpoints or [steps]):
   p=out/f'head-{step}.safetensors'
   export(m,p,rank)
   result=assess(m,tok,dev,mini)
   row=dict(exp=exp,step=step,score=result,adapter=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
   output(out/f'step-{step}.json',row)
   save_log(row)
 (out/'done').touch()
if __name__=='__main__':
 if sys.argv[1]=='pilot':
  while not Path('encoded/004800.pt').exists():time.sleep(5)
  run('pilot',2612,120,0.00012,.3,.2,n=4,read=0,subset=900,checkpoints=[60,120])
 else:run(**json.loads(sys.argv[1]))
