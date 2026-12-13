from whisper_core import *
class Shift(nn.Module):
 def __init__(self,base,rank):
  super().__init__()
  self.linear=base
  self.down=nn.Parameter(torch.randn(rank,base.in_features,device=DEVICE)*base.in_features**-.5)
  self.up=nn.Parameter(torch.zeros(base.out_features,rank,device=DEVICE))
  self.strength=1.
 def forward(self,x):
  h=self.linear(x)
  if self.strength==0.:return h
  delta=fn.linear(fn.linear(x,self.down.to(x.dtype)),self.up.to(x.dtype))
  return h+delta*(2*self.strength)
def attach(m,rank=16):
 for layer in m.model.decoder.layers:
  for block in (layer.self_attn,layer.encoder_attn):
   for name in ['q_proj','v_proj']:
    setattr(block,name,Shift(getattr(block,name),rank))
def scale(m,s):
 for layer in m.modules():
  if isinstance(layer,Shift):layer.strength=float(s)
def params(m):return {k:p for k,p in m.named_parameters() if p.requires_grad}
def export(m,path,rank):
 save_file({k:p.detach().cpu().contiguous() for k,p in params(m).items()},str(path),metadata={'rank':str(rank),'base':M,'alpha':str(rank*2),'license':'OpenThai Community License 1.1'})
def apply(m,path):
 s=load_file(str(path))
 if not params(m):
  rank=next(t.shape[0] for k,t in s.items() if k.endswith('.down'))
  attach(m,rank)
 if set(s)!=set(params(m)):raise ValueError('unexpected adapter keys')
 with torch.no_grad():
  for k,p in params(m).items():p.copy_(s[k])
 return m
