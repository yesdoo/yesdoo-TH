"""Secondary analysis with the backbone's documented five-beam setting.
The primary evaluation module stays frozen. A clean work directory keeps
these outputs separate. Only the decode function changes.
"""
from pathlib import Path
import json,hashlib,os,sys,time
from copy import deepcopy
import torch
from whisper_core import BOS,BaseModelOutput
from transformers.generation.utils import GenerationMixin

@torch.no_grad()
def decode5(model,tok,x):
 config=deepcopy(model.generation_config)
 config.num_beams=5
 config.no_repeat_ngram_size=16
 config.do_sample=False
 config.forced_decoder_ids=None
 config.max_length=448
 tokens=GenerationMixin.generate(model,encoder_outputs=BaseModelOutput(last_hidden_state=x),
     decoder_input_ids=torch.tensor([BOS]*len(x),device=x.device),generation_config=config,
     use_model_defaults=False,num_beams=5,
     decoder_attention_mask=torch.ones((len(x),4),device=x.device,dtype=torch.long),use_cache=True)
 return tok.batch_decode(tokens,skip_special_tokens=True)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 import evaluate
 from statistics_asr import analyse
 root=Path.cwd()
 study=root/'beam-study'
 study.mkdir(exist_ok=True)
 lock=json.loads(Path('lock.json').read_text())
 evaluate.check(lock)
 assert Path('report.json').exists()
 gate=Path('gate-study')
 assert len(list((gate/'routes').glob('*.json')))==6
 for name in ['inputs','lock.json','experiments','gate-study',*lock['source_hashes'],*(p.name for p in root.glob('*.ids'))]:
  link=study/name
  if not link.exists():link.symlink_to(root/name)
  if link.resolve()!=(root/name).resolve():raise ValueError(name)
 stamp=dict(beams=5,repeat_ngram=16,primary_lock=sha(Path('lock.json')),code=sha(Path(__file__)),route_lock=sha(gate/'lock.json'))
 os.chdir(study)
 record=Path('protocol.json')
 if record.exists():
  if json.loads(record.read_text())!=stamp:raise ValueError('beam protocol changed')
 else:record.write_text(json.dumps(stamp,indent=2))
 print('BEAM_STUDY',stamp,flush=True)
 evaluate.decode=decode5
 evaluate.test()
 result=analyse(Path('evaluated'))
 Path('report.tmp').write_text(json.dumps(result,indent=2))
 Path('report.tmp').replace('report.json')
 print('BEAM_COMPLETE',flush=True)

if __name__=='__main__':main()
