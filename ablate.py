from optimize import *
def cycle():
 while not Path('experiments/pilot/done').exists():
  time.sleep(3)
 for title,bd in [('control_s',0.),('paired_s',.40)]:
  run(title,1429,320,.00008,bd,.3,n=5,read=0,subset=1600,checkpoints=[160,320])
  gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':cycle()
