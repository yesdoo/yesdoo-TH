"""Shared inference and training frontend. Frozen 30 s Whisper encoder."""
import os
os.environ['USE_TF']='0'
os.environ['USE_FLAX']='0'
os.environ['TOKENIZERS_PARALLELISM']='false'
import io,time,json,math
from pathlib import Path
import numpy as np
import torch, torch.nn.functional as fn
from torch import nn
import soundfile as sf
import soxr
from index_fit import folder
from download import M
from transformers import WhisperForConditionalGeneration,WhisperTokenizerFast,WhisperFeatureExtractor
from transformers.modeling_outputs import BaseModelOutput
from safetensors.torch import save_file,load_file
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
DTYPE=torch.bfloat16 if DEVICE=='cuda' and torch.cuda.is_bf16_supported() else torch.float32
BOS=[50258,50289,50360,50364]
EOS=50257
def init():
 d=folder(M)
 model=WhisperForConditionalGeneration.from_pretrained(d,local_files_only=True,dtype=DTYPE,attn_implementation='sdpa').to(DEVICE).eval().requires_grad_(False)
 tok=WhisperTokenizerFast.from_pretrained(d,local_files_only=True)
 print('base',DEVICE,DTYPE,sum(p.numel() for p in model.parameters()),flush=True)
 return model,tok
def wav(raw):
 arr,sr=sf.read(io.BytesIO(raw),dtype='float32')
 return resample(arr,sr)
def resample(arr,sr):
 x=np.array(arr,dtype='float32')
 if x.ndim==2:x=x.mean(1)
 if sr!=16000:x=soxr.resample(x,sr,16000)
 if not len(x) or not np.isfinite(x).all():raise ValueError('invalid audio')
 return x
class Encoder:
 def __init__(self,m):
  self.enc=m.model.encoder
  self.fb=torch.tensor(WhisperFeatureExtractor.from_pretrained(folder(M)).mel_filters.T.copy(),device=DEVICE,dtype=torch.float32)
  self.window=torch.hann_window(400,device=DEVICE)
 @torch.no_grad()
 def __call__(self,waves):
  assert all(len(w)<=480000 for w in waves)
  x=nn.utils.rnn.pad_sequence([torch.from_numpy(w) for w in waves],batch_first=True).to(DEVICE)
  x=fn.pad(x,(0,480000-x.shape[-1]))
  power=torch.stft(x,400,160,window=self.window,return_complex=True)[:,:,:-1].abs().square()
  log=(self.fb @ power).clamp_min_(1e-10).log10_()
  feat=(torch.maximum(log,log.amax(dim=(1,2),keepdim=True)-8.)+4.)/4.
  return self.enc(feat.to(DTYPE),return_dict=True).last_hidden_state
