"""Audit a fixed proxy against a third party's *published* decoding of the same public clips."""
import json,requests
from references import *
from score_util import edit,totals,rates
from concurrent.futures import ThreadPoolExecutor
repo='https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205/resolve/3791e157165e9f72d1c7010858de5228203be860/benchmark/hyps/'
names={'fleurs':'fleurs','isan':'isan','gs2':'gs2','tv':'tvspeech','lotus_bt3m':'far','lotus_bt10m':'far','lotus_con123':'close','lotus_lav123':'close','lotus_jbl':'close'}
def read(f):
 resp=requests.get(repo+f+'.jsonl',timeout=60)
 resp.raise_for_status()
 return [((names[f],row['id']),row['pred_text']) for row in map(json.loads,resp.text.splitlines())]
def main():
 with ThreadPoolExecutor(3) as ex:
  hypotheses=dict(key for block in ex.map(read,names) for key in block)
 if len(hypotheses)!=38493:raise ValueError('unexpected number of predictions')
 counts=totals((g,*edit(refs,hypotheses[g,k])) for g,k,c,refs,raw in test_rows())
 variants={'published_by_iapp':dict(zip(WEIGHTS,[7.21,5.58,8.06,12.60,21.17,56.19])),'our_proxy':rates(counts)}
 for kind,score in variants.items():
  score['weighted']=sum(w*score[k] for k,w in WEIGHTS.items())
 result=dict(counts=counts,**variants)
 Path('calibration.json').write_text(json.dumps(result,indent=1))
 print(variants)
if __name__=='__main__':main()
