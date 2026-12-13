from whisper_core import *
from score_util import edit,totals,rates
from copy import deepcopy
from transformers.generation.utils import GenerationMixin
@torch.no_grad()
def decode(model,tok,x):
 config=deepcopy(model.generation_config)
 config.num_beams=1
 config.no_repeat_ngram_size=16
 config.do_sample=False
 config.forced_decoder_ids=None
 config.max_length=448
 tokens=GenerationMixin.generate(model,encoder_outputs=BaseModelOutput(last_hidden_state=x),decoder_input_ids=torch.tensor([BOS]*len(x),device=x.device),generation_config=config, use_model_defaults=False, num_beams=1, decoder_attention_mask=torch.ones((len(x),4),device=x.device,dtype=torch.long),use_cache=True)
 return tok.batch_decode(tokens,skip_special_tokens=True)
def loadchunk(i):
 path=Path(f'encoded/{i:06d}.pt')
 while not path.exists():
  time.sleep(4.)
 return torch.load(path,weights_only=True,map_location='cpu')
def read_development(rows):
 n=sum(r['split']=='validation' for r in rows)
 assert all(r['split']=='validation' for r in rows[:n])
 return rows[:n],torch.cat([loadchunk(i) for i in range(0,n,48)])[:n]
def assess(m,tok,dev,limit=0):
 rows,vec=dev
 assert all(r['split']=='validation' for r in rows)
 ix=list(range(len(rows)))
 if limit:ix=ix[:limit*5]+[i for i in ix if rows[i]['group']=='fleurs'][:limit]
 ix.sort(key=lambda i:rows[i]['dur'])
 pairs=[]
 start=time.time()
 for i in range(0,len(ix),48):
  ids=ix[i:i+48]
  y=decode(m,tok,vec[ids].to(DEVICE,DTYPE))
  for j,hyp in zip(ids,y):
   r=rows[j]
   pairs.append((r['group'],*edit([r['ref']],hyp)))
  if i%480==0:print('decode',i+len(ids),'/',len(ix),round(time.time()-start,1),'s',flush=True)
 counts=totals(pairs)
 scores=rates(counts)
 obj=(.25*scores['close']+.1*scores['far']+.15*scores['fleurs'])/.50
 return dict(criterion=obj,cer=scores,counts=counts)
if __name__=='__main__':
 model,tok=init()
 roster=json.loads(Path('roster.json').read_text())
 dev=read_development(roster)
 a=assess(model,tok,dev,80)
 print('baseline_mini',a,flush=True)
 Path('base_mini.json').write_text(json.dumps(a))
 b=assess(model,tok,dev)
 print('baseline_full',b,flush=True)
 Path('base_full.json').write_text(json.dumps(b))
