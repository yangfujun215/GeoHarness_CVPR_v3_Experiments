import time,random
from linear import *
def canon(v):
    if not v:return ()
    z=v[min(v)]
    return tuple(sorted((x,c/z) for x,c in v.items()))

def shortlist(res,rows):
    """Hash lines in the quotient by the remaining goal. Constants never enter."""
    g={x:c for x,c in res.items() if x!=K}
    if not g:return [],[]
    k=min(g);hit=[];pair=[];bucket={}
    for i,a in rows.items():
        v={x:c for x,c in a.items() if x!=K}
        if not v:continue
        h=add(v,g,-v.get(k,0)/g[k])
        if not h:hit.append(i);continue
        key=canon(h)
        slope=v.get(k,0)/h[min(h)]
        if key in bucket:
            j,s=bucket[key]
            if s!=slope:pair.append((j,i))
        else:bucket[key]=i,slope
    return hit,pair

def indexed(init,acts):
    return {**{-j-1:r for j,(_,r) in enumerate(init)},**{i:r for i,(_,r) in enumerate(acts)}}

def solve(problem,mode='pair',seed=11,budget=16,prior=(),feedback=()):
    start=time.process_time_ns()
    q,init,acts=problem
    b=Basis(q)
    for j,(_,a) in enumerate(init):b.insert(a,-j-1)
    left={i:a for i,(_,a) in enumerate(acts)}
    used=[];checks=0;residuals=[];reason='budget'
    order=list(left);random.Random(seed).shuffle(order)
    base={j:i for i,j in enumerate(order)}
    ranks={i:k for k,i in reversed(list(enumerate(prior)))}
    def rank(i):return ranks.get(i,1000+base[i])
    static=None
    while True:
        value,proof=b.answer()
        if b.conflict:reason='conflict';break
        if mode!='closure' and value is not None:reason='answer';break
        if not left:reason='exhausted';break
        if mode!='closure' and len(used)>=budget:break
        g=b.residual();G=variables(g)
        if mode=='closure':chosen=min(left)
        elif mode=='random':chosen=min(left,key=base.get)
        elif mode in ('model','replan'):
            seq=prior if mode=='model' or len(used)<2 else feedback
            chosen=next((i for i in seq if i in left),None)
            if chosen is None:reason='no_proposal';break
        elif mode in ('static','frozen'):
            if static is None:
                projection={i:b.reduce(a)[0] for i,a in left.items()};checks+=len(left)
                def key(i):
                    s=variables(projection[i])
                    return (not bool(s&G),len(s-G),-len(s&G),base[i])
                static=sorted(left,key=key)
                if mode=='frozen':
                    one,two=shortlist(g,projection)
                    static=(one or (list(two[0]) if two else []))+static
            chosen=next(i for i in static if i in left)
        else:
            checks+=len(left)
            proj={i:b.reduce(a)[0] for i,a in left.items()}
            live=[i for i,r in proj.items() if variables(r)]
            if not live:reason='span_exhausted';break
            one,two=shortlist(g,proj) if mode in ('pair','hybrid','no_backward') else ([],[])
            def score(i):
                s=variables(proj[i])
                return (not bool(s&G),len(s-G),-len(s&G),rank(i))
            if one:chosen=min(one,key=rank)
            elif two:
                chosen=min((i for pair in two for i in pair),key=lambda i:(rank(i),i))
            elif mode=='forward':chosen=min(live,key=lambda i:(len(variables(proj[i])),base[i]))
            elif mode=='no_backward':chosen=min(live,key=lambda i:(len(variables(proj[i])),base[i]))
            elif mode=='hybrid' and any(i in ranks for i in live):
                chosen=min(live,key=rank)
            else:chosen=min(live,key=score)
        residuals.append(expr(g));used.append(chosen);b.insert(left.pop(chosen),chosen)
    if mode=='closure' and value is not None:reason='answer'
    if value is not None and not (0<value<180):value=None;reason='range'
    if value is not None:
        assert replay(indexed(init,acts),q,value,proof)
        assert all(i<0 or i in used for i in proof)
    return dict(answer=str(value) if value is not None else None,steps=len(used),used=used,checks=checks,
      proof={i:str(c) for i,c in proof.items()} if value is not None else {},residuals=residuals,
      status=reason,us=(time.process_time_ns()-start)//1000)
