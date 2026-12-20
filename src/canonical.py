"""Canonicalize point names before model-facing symbolic elimination."""
from context import *
import string
def canonical(d):
    names={}
    def change(s):
        def code(m):
            return ''.join(names.setdefault(c,string.ascii_uppercase[len(names)] if len(names)<26 else c) for c in m[1])
        return re.sub(r'(?<![a-zA-Z])([A-Z]+)(?![a-zA-Z])',code,s)
    a={k:[change(x) for x in d.get(k,[])] for k in ['C','T','I']}
    return {**d,**a,'q':change(d['q'])}
if __name__=='__main__':
    from rename import rename
    import torch,numpy as np
    ds=dataset()
    assert all(canonical(d)==canonical(rename(d)) for d in ds)
    m,tk=loader()
    pairs=sorted([(request(canonical(d)),d['id']) for d in ds if solve(ground(d),'closure')['answer'] is None],key=lambda z:len(z[0]))
    hs=[]
    for j in range(0,len(pairs),16):
        h,_=encode(m,tk,[p for p,i in pairs[j:j+16]])
        assert torch.isfinite(h).all()
        hs.append(h)
    np.savez_compressed('results/canonical.npz',ids=[z[1] for z in pairs],h=torch.cat(hs).numpy())
