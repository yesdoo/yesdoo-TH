"""Reproduce the descriptive meeting analysis in Section 7 from public numeric evidence."""
from collections import defaultdict
from pathlib import Path
import json

def read(path):
    return json.loads(path.read_text())

def summarize(evidence):
    routed = read(evidence / 'gate-study/routes/far.json')
    result = {}
    for label, folder in [('greedy',evidence),('beam5',evidence/'beam-study')]:
        rows = read(folder / 'evaluated/far.json')
        if len(rows)!=11032 or set(routed)!={row[0] for row in rows}:
            raise ValueError('inconsistent corpus')
        sums = defaultdict(lambda:[0,0])
        for key, meeting, err, length, changed, n in rows:
            if n!=length or key.split('_')[1]!=meeting:
                raise ValueError('invalid pairing')
            for block in (meeting,key.split('_')[3].lower(),'all'):
                sums[block][0] += changed-err if routed[key] else 0
                sums[block][1] += length
        groups = sorted(k for k in sums if k.startswith('S'))
        assert len(groups)==11
        delta = {k:100*e/n for k,(e,n) in sorted(sums.items())}
        e,n = sums['all']
        without = {k:100*(e-sums[k][0])/(n-sums[k][1]) for k in groups}
        result[label] = dict(delta_pp=delta,without_session_pp=without,
                             improved_sessions=sum(delta[g]<0 for g in groups))
    return result

if __name__=='__main__':
    print(json.dumps(summarize(Path('evidence')),indent=2))
