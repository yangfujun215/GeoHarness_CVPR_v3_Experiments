"""Post hoc budget sweep. Each query starts at base and can add k distinct packs at once."""
from candidates import *
import itertools
def build(d):
    subsets={}
    for n in [2,3]:
        for ix in itertools.combinations(range(4),n):
            subsets[''.join(map(str,ix))]=certify(d,[TOOLS[j] for j in ix])
    return dict(id=d['id'],subsets=subsets)
if __name__=='__main__':
    ids={r['id'] for r in map(json.loads,open('results/arms-test.jsonl')) if r['actions']}
    with mp.Pool(16) as pool,open('results/subsets.jsonl','w') as w:
        for x in pool.imap(build,[d for d in dataset() if d['id'] in ids],chunksize=3):print(json.dumps(x),file=w)
