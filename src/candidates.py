from context import *
from search import indexed
from linear import replay
import multiprocessing as mp
def certify(d,tools):
    p=ground(d,tools)
    ans=solve(p,'closure');q,u,a=p
    return dict(answer=ans['answer'],status=ans['status'],n=len(a),proof=ans['proof'],time_us=ans['us'])
def heuristic(d):
    s=' '.join(d['C']+d['T']+d.get('I',[]))
    if 'Cocircular' in s:return 0
    if any(k in s for k in ['Parallel','Parallelogram','Mirror','Rectangle','Rhombus']):return 3
    if 'Collinear' in s:return 1
    return 2
def compute(d):
    base=certify(d,())
    return {'id':d['id'],'base':base,'heuristic':heuristic(d),'actions':[certify(d,[k]) for k in TOOLS]+[certify(d,TOOLS)] if base['answer']==None else []}
if __name__=='__main__':
    import sys
    split=sys.argv[1]
    with mp.Pool(16) as pool,open(f'results/arms-{split}.jsonl','w') as f:
        for r in pool.imap(compute,[d for d in dataset() if d['split']==split],chunksize=5):print(json.dumps(r),file=f)
