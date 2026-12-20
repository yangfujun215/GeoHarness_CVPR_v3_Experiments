"""A label-invariant count baseline. Apply the original head model to tokens, not predicate names."""
import sys,re,numpy as np,json,os
sys.path.insert(0,'src')
from pathlib import Path
from head import basic,project
from qwen import dataset
from rename import rename
def vec(d):
    fields=d['C']+list(dict.fromkeys(d['T']+d['I']))
    atom=[set(''.join(re.findall(r'(?<![A-Za-z])([A-Z]+)(?![A-Za-z])',s))) for s in fields]
    return basic(d)[:18]+[sum(x in s for s in atom) for x in d['q']]+[sum(d['q'][1] in t for s,t in zip(fields,atom) if s.startswith('Collinear('))]
def arms(s):
    return {r['id']:r for r in map(json.loads,open('results/arms-'+s+'.jsonl'))}
here=Path('cvpr/experiments')
def fit_baseline(ds):
    import torch
    from train import fit
    y={i:[int(a['answer']!=None) for a in x['actions'][:4]] for i,x in arms('dev').items()}
    ids=sorted(i for i,z in y.items() if sum(z))
    assert len(ids)==179 and all(ds[i]['split']=='dev' for i in ids)
    x=torch.tensor([vec(ds[i]) for i in ids],dtype=torch.float32,device='cuda')
    y=torch.tensor([y[i] for i in ids],dtype=torch.float32,device='cuda')
    for seed in [11,23,37]:
        w,loss=fit(x,y/y.sum(1,keepdim=True),seed)
        np.savez(here/f'atom-{seed}.npz',**w,losses=loss,ids=ids)
def score(ds):
    from score import ok
    import csv
    t=arms('test');ids=[i for i in t if t[i]['actions']]
    x=np.array([vec(ds[i]) for i in ids]);assert all(vec(d)==vec(rename(d)) for d in ds.values())
    z=[];out={}
    for seed in [11,23,37]:
        with np.load(here/f'atom-{seed}.npz') as w:
            assert all(ds[i]['split']=='dev' for i in w['ids'])
            z.append(project(x,w))
    pred=list(map(json.loads,open('results/predictions.jsonl')))
    lookup={d['id']:d for d in pred}
    def get(i,pick):return t[i]['actions'][pick[i]]['answer'] if i in pick else t[i]['base']['answer']
    for k,s in zip(['11','23','37','avg'],z+[np.mean(z,axis=0)]):
        c=dict(zip(ids,s.argmax(1)))
        out[k]=sum(ok(i,get(i,c)) for i in t)
    with (here/'atom.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['id','tool','answer','hit'])
        for i in t:w.writerow([i,c.get(i,''),get(i,c),int(ok(i,get(i,c)))])
    out['random']=sum(np.mean([int(ok(i,a['answer'])) for a in (r['actions'][:4] or [r['base']])]) for i,r in t.items())
    out['all+short']=sum(ok(i,get(i,c) or lookup[i]['prediction']['direct']) for i in t)
    out['coverage']=sum(get(i,c)!=None for i in t)
    out['hits_by_source']={s:sum(ok(i,get(i,c)) for i in t if ds[i]['source']==s) for s in ['Geometry3k','GeoQA']}
    print(out);(here/'atom.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    ds={d['id']:d for d in dataset()}
    if '--train' in sys.argv:fit_baseline(ds)
    score(ds)
