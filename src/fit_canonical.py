from train import fit
from qwen import *
import numpy as np,torch
d={x['id']:x for x in dataset() if x['split']=='dev'}
a={x['id']:[int(r['answer']!=None) for r in x['actions'][:4]] for x in map(json.loads,open('results/arms-dev.jsonl'))}
ids=sorted(i for i,y in a.items() if sum(y)>0);assert set(ids)<=set(d)
y=torch.tensor([a[i] for i in ids],device='cuda',dtype=torch.float32)
y=y/y.sum(1,keepdim=True)
f=np.load('results/canonical.npz')
x=torch.tensor(f['h'][[f['ids'].tolist().index(i) for i in ids]],device='cuda')
out={}
for seed in [11,23,37]:
    w,loss=fit(x,y,seed)
    np.savez(f'weights/canonical-{seed}.npz',**w);out[str(seed)]=loss
Path('results/canonical_training.json').write_text(json.dumps(dict(ids=ids,losses=out)))
