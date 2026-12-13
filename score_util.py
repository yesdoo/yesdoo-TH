"""Proxy Thai CER. Not the unpublished board normalizer."""
import unicodedata, re
from functools import lru_cache
from rapidfuzz.distance.Levenshtein import distance
from collections import defaultdict
@lru_cache(16384)
def wordnum(n):
 from pythainlp.util import num_to_thaiword
 if n.startswith('0') and len(n)>1 or len(n)>9:
  return ''.join(num_to_thaiword(int(k)) for k in n)
 return num_to_thaiword(int(n))
@lru_cache(250000)
def norm(text):
 s=unicodedata.normalize("NFC",text).lower().replace('ํา','ำ')
 s=s.translate(str.maketrans('๐๑๒๓๔๕๖๗๘๙','0123456789'))
 s=re.sub(r'(?<=[0-9]),(?=[0-9]{3}(?![0-9]))','',s)
 s=re.sub(r'[0-9]+',lambda m:wordnum(m[0]),s)
 if 'ๆ' in s:
  from pythainlp.tokenize import word_tokenize
  tokens=word_tokenize(s,keep_whitespace=False)
  out=[]
  for t in tokens:
   if t=='ๆ' and out:out.append(out[-1])
   else:out.append(t)
  s=''.join(out)
 return ''.join(k for k in s if not k.isspace() and unicodedata.category(k)[0] not in 'PSCZ')
def edit(refs,hyp):
 h=norm(hyp)
 return min(((distance(r,h),len(r)) for r in map(norm,refs) if r),key=lambda a:a[0]/a[1])
def totals(records):
 d=defaultdict(lambda:[0,0,0])
 for k,e,n in records:
  d[k][0]+=e
  d[k][1]+=n
  d[k][2]+=1
 return dict(d)
def rates(d):
 return {k:round(100*v[0]/v[1],6) for k,v in d.items()}
