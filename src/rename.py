"""Intervention on the policy input only. The environment retains original arms."""
from context import *
import numpy as np
import random,string
def rename(d):
    letters=string.ascii_uppercase
    v=list(letters);random.Random(20261215+d['id']).shuffle(v)
    conv=str.maketrans(letters,''.join(v))
    def change(s):return re.sub(r'(?<![a-zA-Z])([A-Z]+)(?![a-zA-Z])',lambda m:m[1].translate(conv),s)
    return {**d,'q':change(d['q']),**{k:[change(x) for x in d[k]] for k in ['C','T','I']}}
if __name__=='__main__':
    import torch
    m,tk=loader()
    ordered=sorted([(request(rename(d)),d['id']) for d in dataset() if d['split']=='test' and solve(ground(d),'closure')['answer'] is None],key=lambda z:len(z[0]))
    hs=[]
    for j in range(0,len(ordered),16):
        h,_=encode(m,tk,[p for p,i in ordered[j:j+16]])
        assert torch.isfinite(h).all()
        hs.append(h)
    np.savez_compressed('results/renamed.npz',ids=[z[1] for z in ordered],h=torch.cat(hs).numpy())
