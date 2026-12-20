"""Post-hoc offline diagnostic. Exact sparse reconstruction in a consistent row space."""
import time,json,multiprocessing as mp
from geometry import ground
from search import solve,shortlist
from linear import *
def minimum(problem,cap=4):
    q,u,a=problem
    check=solve(problem,'closure')
    if check['answer'] is None:return None,check['status'],0
    top=min(cap,sum(i>=0 for i in check['proof']))
    b=Basis(q)
    for j,(_,r) in enumerate(u):b.insert(r,-1-j)
    def vector(row):return {k:v for k,v in row.items() if k!=K}
    g=vector(b.residual())
    rows={i:vector(b.reduce(r)[0]) for i,(_,r) in enumerate(a)}
    nodes=0
    def rec(g,rows,k):
        nonlocal nodes
        nodes+=1
        if not g:return []
        if k==0:return None
        one,two=shortlist(g,rows)
        if one:return one[:1]
        if k==1:return None
        if two:return list(two[0])
        if k==2:return None
        # Every support must contain at least one row incident to pivot p.
        p=min(g,key=lambda x:(sum(x in r for r in rows.values()),x))
        blocked=set()
        for i,r in rows.items():
            if p not in r:continue
            blocked.add(i)
            # Assign each support to its first pivot-covering row.
            def project(s):return add(s,r,-s[p]/r[p]) if p in s else s
            sub={j:project(s) for j,s in rows.items() if j not in blocked}
            ans=rec(project(g),sub,k-1)
            if ans is not None:return [i]+ans
        return None
    for depth in ([0] if not g else [k for k in (2,3,4) if k<=top] if top>=2 else [top]):
        seq=rec(g,rows,depth)
        if seq is not None:
            result=solve(problem,'model',prior=seq,budget=cap)
            assert result['answer']==check['answer'] and len(seq)==result['steps']
            return result,'proved',nodes
    return None,'over_budget',nodes
def each(d):
    p=ground(d);t=time.process_time_ns()
    ans,status,n=minimum(p)
    return json.dumps(dict(id=d['id'],answer=None if ans is None else ans['answer'],trace=ans,status=status,nodes=n,us=(time.process_time_ns()-t)//1000))
if __name__=='__main__':
    with mp.Pool(12) as pool,open('results/sparse.jsonl','w') as f:
        for s in pool.imap(each,[d for d in map(json.loads,open('data/instances.jsonl')) if d['split']=='test'],chunksize=4):print(s,file=f)
