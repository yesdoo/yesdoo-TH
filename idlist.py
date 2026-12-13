import requests, json
from pathlib import Path
repo='https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205/resolve/3791e157165e9f72d1c7010858de5228203be860/benchmark/hyps/'
for group in ('isan','fleurs','tv','gs2','lotus_bt10m'):
 r=requests.get(repo+group+'.jsonl',timeout=20)
 if not r.ok: print(group,r.status_code);continue
 ids=[json.loads(row)['id'] for row in r.text.splitlines() if row]
 print(group,len(ids),len(set(ids)),ids[:2])
 Path(group+'.ids').write_text('\n'.join(ids)+'\n')
