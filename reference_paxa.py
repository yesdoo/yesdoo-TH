"""Local-only PoopeyASR reference. Do not upload the restricted checkpoint."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
 os.environ[key]='1'
from pathlib import Path
import json,hashlib,time,sys,io,importlib.util
import multiprocessing as mp
import numpy as np
import soundfile as sf
import soxr
from references import test_rows,EXPECTED
from score_util import edit
from collections import Counter
from argparse import ArgumentParser
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def init(model,src,precision):
 import torch
 global paxa
 torch.set_num_threads(1)
 torch.set_num_interop_threads(1)
 if sha(src)!='44ee9b118e41c2df7b8118d5500d24af3b0a4688d5e7ce9a36e8896915be6c5f':raise ValueError('Use the reviewed implementation')
 spec=importlib.util.spec_from_file_location('paxa_local_infer',src)
 lib=importlib.util.module_from_spec(spec)
 spec.loader.exec_module(lib)
 paxa=lib.Model.load(str(model),device='cpu',weights=precision)
def pieces(x):
 while len(x)>480000:
  a=x[22*16000:28*16000].reshape(-1,800)
  cut=22*16000+int(np.argmin((a*a).mean(1)))*800+400
  yield x[:cut]
  x=x[cut:]
 yield x
def infer(record):
 g,k,cluster,refs,raw=record
 if isinstance(raw,tuple):
  arr,sr=raw
 else:arr,sr=sf.read(io.BytesIO(raw),dtype='float32')
 x=np.array(arr,dtype='float32')
 if x.ndim==2:x=x.mean(1)
 if sr!=16000:x=soxr.resample(x,sr,16000)
 if not len(x) or not np.isfinite(x).all():raise ValueError('invalid audio')
 pred=''.join(paxa.transcribe(w,stream=False)['text'] for w in pieces(x))
 e,n=edit(refs,pred)
 if len(x)>480000:long=edit(refs,paxa.transcribe(x,stream=False)['text'])
 else:long=None
 return g,k,cluster,e,n,len(x),long
def main():
 parser=ArgumentParser()
 parser.add_argument('--model',required=True,type=Path)
 parser.add_argument('--infer',required=True,type=Path)
 parser.add_argument('--out',type=Path,default=Path('paxa-evidence'))
 parser.add_argument('--precision',choices=['int8','fp32'],default='int8')
 parser.add_argument('--workers',type=int,default=3)
 a=parser.parse_args()
 checkpoint=a.model/('model.safetensors' if a.precision=='fp32' else 'model.int8.safetensors')
 if a.precision=='int8' and sha(checkpoint)!='7eab7579fcf01491119c088eccef7d009095bb6ff877d77f99d11ffaafef001a':raise ValueError('model hash')
 if sha(a.model/'config.json')!='78358f5c3641330c906baa889367943c5d7d145d3c88a234f4112a7b24c4ca4b':raise ValueError('config hash')
 if sha(a.infer)!='44ee9b118e41c2df7b8118d5500d24af3b0a4688d5e7ce9a36e8896915be6c5f':raise ValueError('code hash')
 if a.precision=='fp32':
  from safetensors import safe_open
  if sha(checkpoint)!='a972f734bbb1177f7cd87cc9d72352d0f4b62bf7a6112edb23f46e0057d62786' or checkpoint.stat().st_size!=202151076:raise ValueError('unexpected full model size')
  with safe_open(checkpoint,framework='pt',device='cpu') as obj:
   if not obj.keys():raise ValueError('empty fp32')
   if not any(obj.get_slice(k).get_dtype()=='F32' for k in obj.keys()):raise ValueError('not a FP32 checkpoint')
 a.out.mkdir(exist_ok=True)
 identity=a.out/'identity'
 tag=sha(checkpoint)+' '+sha(Path('score_util.py'))+' '+sha(Path(__file__))
 if identity.exists() and identity.read_text()!=tag:raise ValueError('different checkpoint or scorer')
 identity.write_text(tag)
 log=a.out/'counts.jsonl'
 completed=set()
 if log.exists():
  for line in log.read_text().splitlines():
   r=json.loads(line)
   completed.add(tuple(r[:2]))
 def remaining():
  for row in test_rows():
   if row[:2] not in completed:yield row
 start=time.time()
 with mp.get_context('spawn').Pool(a.workers,initializer=init,initargs=(a.model,a.infer,a.precision)) as pool, log.open('a') as output:
  for i,row in enumerate(pool.imap(infer,remaining(),chunksize=8),1):
   output.write(json.dumps(row)+'\n')
   if i%400==0 or i==1:
    output.flush()
    print('local '+a.precision.upper(),row[0],i+len(completed),'elapsed',round(time.time()-start,1),flush=True)
 records=[json.loads(s) for s in log.read_text().splitlines()]
 assert Counter(x[0] for x in records)==EXPECTED
 assert len(set((x[0],x[1]) for x in records))==len(records)
 meta=dict(revision='8663a4bceb31ca0c7993a786dd1ea7fbb418c220',format=a.precision.upper(),arithmetic='cpu float32',checkpoint=sha(checkpoint),inference=sha(a.infer),reference_script=sha(Path(__file__)),scorer=sha(Path('score_util.py')),counts=EXPECTED,long_segments=sum(x[-1]!=None for x in records))
 (a.out/'details.json').write_text(json.dumps(meta,indent=2))
 print('PAXA_REFERENCE_COMPLETE',len(records),flush=True)
if __name__=='__main__':main()
