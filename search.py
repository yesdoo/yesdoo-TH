"""Predeclared paired ablation matrix. No held-out test scores are read."""
from optimize import *
CONFIGS=[
 ('balanced',502,16,0.00006,0.00,0.45,2),
 ('cross',502,16,0.00006,0.40,0.45,2),
 ('slow',708,16,0.000025,0.00,0.65,3),
 ('cross_slow',708,16,0.000025,0.55,0.40,3),
 ('compact',926,8,0.00008,0.00,0.25,4),
 ('cross_compact',926,8,0.00008,0.20,0.25,4),
 ('wide',2612,32,0.00003,0.00,0.55,2),
 ('cross_wide',2612,32,0.00003,0.55,0.30,2)]
def main():
 while not Path('encoded.ok').exists() or not (D/'paired_s/done').exists():
  print('waiting for reusable features and paired pilot',flush=True)
  time.sleep(45)
 for name,seed,rank,lr,beta,anchor,read in CONFIGS:
  run(name,seed,1200,lr,beta,anchor,rank=rank,n=5,read=read,checkpoints=[200,600,1200],mini=80)
  gc.collect()
  torch.cuda.empty_cache()
 Path('search.ok').touch()
 print('SEARCH_COMPLETE',flush=True)
if __name__=='__main__':main()
